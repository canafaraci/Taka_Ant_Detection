"""Copy everything needed for the analysis from finished runs into results/ and commit + push it to git.

Usage (from the repository root):
  python FINAL/pipeline.py publish-results -- --run FINAL/runs/<run> [--run ...] [--repo <other repository folder>] [--no-push]

What goes up (to results/<video>/<run>/): every file of the run folder (and its sub-folders, e.g. a survey's
analysis/) except videos. Tables bigger than 1 MB are gzip-compressed (tracks.csv -> tracks.csv.gz, about 10x
smaller); a compressed table still bigger than 90 MB is split into parts (tracks.part001.csv.gz, ...), because
GitHub refuses files over 100 MB. Videos (overlay, trace) stay on the computer.

Reading them on another computer: pandas reads .csv.gz directly (pd.read_csv("tracks.csv.gz")); for split
tables, or to not care which form a table has, use read_table() from this module:
  from roi_ant_tracker.publish_results import read_table
  tracks = read_table("results/<video>/<run>/tracks")

This step never stops a job: if git is missing, nobody is signed in to GitHub, or the push is refused, it
prints what went wrong and ends normally. The files stay committed locally and go up with the next push.
Before the first unattended run, push once by hand on this computer so the GitHub sign-in is remembered.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}
GZIP_ABOVE = 1 * 1024 * 1024          # tables bigger than this are compressed
PART_MAX = 90 * 1024 * 1024           # GitHub refuses files over 100 MB
WARN_TOTAL = 300 * 1024 * 1024


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def git(args: list[str], cwd: Path, timeout: int = 600) -> tuple[int, str]:
    exe = shutil.which("git")
    if not exe:
        return 127, "git is not installed or not on PATH"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")   # never wait for a sign-in window
    try:
        p = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return 124, f"git {' '.join(args)} took longer than {timeout} s"
    return p.returncode, (p.stdout + p.stderr).strip()


def short(out: str) -> str:
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return next((ln for ln in lines if ln.lower().startswith(("fatal:", "error:", "remote:"))), lines[-1] if lines else "")


def video_name(run: Path) -> str:
    for man in ("track_manifest.json", "survey_manifest.json", "experiment_summary.json", "schedule_manifest.json"):
        f = run / man
        if f.exists():
            try:
                v = json.loads(f.read_text()).get("video") or ""
                if v:
                    return Path(str(v).replace("\\", "/")).stem.replace(" ", "_")
            except (OSError, ValueError):
                pass
    return "other"


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=6, mtime=0)      # mtime=0: the same table gives the same bytes (no new commit)


def write_table(src: Path, dest_base: Path) -> list[Path]:
    """src.csv -> dest.csv (small) | dest.csv.gz | dest.partNNN.csv.gz (header repeated in every part)."""
    for old in dest_base.parent.glob(dest_base.name + ".*"):  # drop forms from an earlier publish
        if old.name in (dest_base.name + ".csv", dest_base.name + ".csv.gz") or ".part" in old.name:
            old.unlink()
    size = src.stat().st_size
    if size <= GZIP_ABOVE:
        t = dest_base.with_name(dest_base.name + ".csv")
        shutil.copy2(src, t)
        return [t]
    data = src.read_bytes()
    packed = _gz(data)
    if len(packed) <= PART_MAX:
        t = dest_base.with_name(dest_base.name + ".csv.gz")
        t.write_bytes(packed)
        return [t]
    # split by rows: aim for parts of ~PART_MAX/2 compressed
    nl = data.find(b"\n") + 1
    header, body = data[:nl], data[nl:]
    n_parts = int(len(packed) // (PART_MAX // 2)) + 1
    step = len(body) // n_parts + 1
    out, start, k = [], 0, 1
    while start < len(body):
        end = min(len(body), start + step)
        end = body.find(b"\n", end - 1) + 1 if end < len(body) else end
        if end <= start:
            end = len(body)
        t = dest_base.with_name(f"{dest_base.name}.part{k:03d}.csv.gz")
        t.write_bytes(_gz(header + body[start:end]))
        out.append(t)
        start, k = end, k + 1
    return out


def copy_run(run: Path, root: Path) -> list[Path]:
    dest = root / "results" / video_name(run) / run.name
    copied = []
    for f in sorted(run.rglob("*")):
        if not f.is_file() or f.suffix.lower() in VIDEO_EXT or any(p in SKIP_DIRS for p in f.parts):
            continue
        rel = f.relative_to(run)
        t = dest / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() == ".csv":
            copied += write_table(f, t.with_suffix(""))
        elif f.stat().st_size <= PART_MAX:
            shutil.copy2(f, t)
            copied.append(t)
        else:
            print(f"[publish] skipped {rel} ({f.stat().st_size / 2**20:.0f} MB, too big for GitHub)", flush=True)
    return copied


def read_table(base: str | Path):
    """Read a published table whatever its form: base.csv, base.csv.gz or base.partNNN.csv.gz (needs pandas)."""
    import pandas as pd
    base = Path(base)
    if base.suffix == ".csv":
        base = base.with_suffix("")
    for cand in (base.with_name(base.name + ".csv"), base.with_name(base.name + ".csv.gz")):
        if cand.exists():
            return pd.read_csv(cand)
    parts = sorted(base.parent.glob(base.name + ".part*.csv.gz"))
    if parts:
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    raise FileNotFoundError(f"No table {base}.csv / .csv.gz / .partNNN.csv.gz")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="Run folder (can be given several times).")
    p.add_argument("--repo", help="Git repository folder to publish into (default: this repository).")
    p.add_argument("--message", help="Commit message (default: names the runs).")
    p.add_argument("--no-push", action="store_true", help="Commit only.")
    a = p.parse_args()
    here = repo_root()
    root = Path(a.repo).resolve() if a.repo else here
    runs = [Path(r) if Path(r).is_absolute() else here / r for r in a.run]
    runs = [r for r in runs if r.is_dir()]
    if not runs:
        print("[publish] nothing to publish (run folder not found)", flush=True)
        return
    files = []
    for r in runs:
        files += copy_run(r, root)
    total = sum(f.stat().st_size for f in files)
    print(f"[publish] {len(files)} files, {total / 2**20:.1f} MB, copied to {root.name}/results/ ({', '.join(r.name for r in runs)})",
          flush=True)
    if total > WARN_TOTAL:
        print("[publish] note: this is a lot for a git repository; with a big colony consider a separate results repository", flush=True)
    if not files:
        return
    code, out = git(["rev-parse", "--is-inside-work-tree"], root)
    if code != 0:
        print(f"[publish] not committed ({root} is not a git repository): {short(out)}", flush=True)
        return
    for key, val in (("user.name", "Ant tracker (lab PC)"), ("user.email", "ant-tracker@lab-pc.local")):
        if git(["config", key], root)[0] != 0:            # only if this computer has no git identity yet
            git(["config", key, val], root)
    dests = sorted({str(f.parent.relative_to(root)) for f in files} |
                   {str((root / "results" / video_name(r) / r.name).relative_to(root)) for r in runs})
    code, out = git(["add", "-A", "--", *dests], root)       # -A: also records forms removed since the last publish
    if code != 0:
        print(f"[publish] git add failed: {short(out)}", flush=True)
        return
    if git(["diff", "--cached", "--quiet"], root)[0] == 0:
        print("[publish] no changes since the last commit", flush=True)
    else:
        msg = a.message or "Results: " + ", ".join(r.name for r in runs)
        code, out = git(["commit", "-m", msg], root)
        if code != 0:
            print(f"[publish] git commit failed: {short(out)}", flush=True)
            return
        print(f"[publish] committed: {msg}", flush=True)
    if a.no_push:
        return
    code, out = git(["pull", "--rebase", "--autostash"], root)
    if code != 0:
        print(f"[publish] could not update from GitHub first, pushing anyway: {short(out) or code}", flush=True)
        git(["rebase", "--abort"], root)
    code, out = git(["push"], root, timeout=1800)
    if code != 0:
        print(f"[publish] NOT pushed ({short(out) or code}). The results are committed on this computer and go up with the "
              "next push. If GitHub asks for a sign-in, run 'git push' once by hand in the repository folder.", flush=True)
        return
    print("[publish] pushed to GitHub", flush=True)


if __name__ == "__main__":
    sys.exit(main())
