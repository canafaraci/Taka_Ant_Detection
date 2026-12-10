"""Copy the small result files of finished runs into results/ and commit + push them to the git repository.

Usage (from the repository root):
  python FINAL/pipeline.py publish-results -- --run FINAL/runs/<run> [--run ...] [--no-push]

What is copied (to results/<video>/<run>/): the summary tables, events, feeder visits, counts, manifests,
reports and graphs. Big files stay on the computer: tracks.csv (one row per ant per frame),
ignored_detections.csv, videos, and survey detection files.

This step never stops a job: if git is missing, nobody is signed in to GitHub, or the push is refused,
it prints what went wrong and ends normally. The files stay committed locally and go up with the next push.
Before the first unattended run, push once by hand on this computer (git push in the repository folder),
so the GitHub sign-in is remembered; unattended runs never wait for a sign-in window.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

KEEP_EXT = {".csv", ".json", ".txt", ".png"}
SKIP_NAMES = {"tracks.csv", "ignored_detections.csv", "detections_labeled.csv"}
MAX_BYTES = 20 * 1024 * 1024


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def git(args: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str]:
    exe = shutil.which("git")
    if not exe:
        return 127, "git is not installed or not on PATH"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")   # never wait for a sign-in window
    try:
        p = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return 124, f"git {' '.join(args)} took longer than {timeout} s"
    return p.returncode, (p.stdout + p.stderr).strip()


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


def copy_run(run: Path, root: Path) -> list[Path]:
    dest = root / "results" / video_name(run) / run.name
    copied = []
    for f in sorted(run.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in KEEP_EXT or f.name in SKIP_NAMES or f.stat().st_size > MAX_BYTES:
            continue
        if f.parent != run and f.parent.name != "analysis":   # survey: only its analysis folder, not the hour_*.csv
            continue
        if run.name.startswith("survey") and f.parent == run and f.name.startswith("hour_"):
            continue
        t = dest / f.relative_to(run)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        copied.append(t)
    return copied


def short(out: str) -> str:
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return next((ln for ln in lines if ln.lower().startswith(("fatal:", "error:", "remote:"))), lines[-1] if lines else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="Run folder (can be given several times).")
    p.add_argument("--message", help="Commit message (default: names the runs).")
    p.add_argument("--no-push", action="store_true", help="Commit only.")
    a = p.parse_args()
    root = repo_root()
    runs = [Path(r) if Path(r).is_absolute() else root / r for r in a.run]
    runs = [r for r in runs if r.is_dir()]
    if not runs:
        print("[publish] nothing to publish (run folder not found)", flush=True)
        return
    files = []
    for r in runs:
        files += copy_run(r, root)
    print(f"[publish] {len(files)} result files copied to results/ ({', '.join(r.name for r in runs)})", flush=True)
    if not files:
        return
    code, out = git(["rev-parse", "--is-inside-work-tree"], root)
    if code != 0:
        print(f"[publish] not committed: {out}", flush=True)
        return
    for key, val in (("user.name", "Ant tracker (lab PC)"), ("user.email", "ant-tracker@lab-pc.local")):
        if git(["config", key], root)[0] != 0:            # only if this computer has no git identity yet
            git(["config", key, val], root)
    code, out = git(["add", "--", *[str(f.relative_to(root)) for f in files]], root)
    if code != 0:
        print(f"[publish] git add failed: {out}", flush=True)
        return
    if git(["diff", "--cached", "--quiet"], root)[0] == 0:
        print("[publish] no changes since the last commit", flush=True)
    else:
        msg = a.message or "Results: " + ", ".join(r.name for r in runs)
        code, out = git(["commit", "-m", msg], root)
        if code != 0:
            print(f"[publish] git commit failed: {out}", flush=True)
            return
        print(f"[publish] committed: {msg}", flush=True)
    if a.no_push:
        return
    code, out = git(["pull", "--rebase", "--autostash"], root)
    if code != 0:
        print(f"[publish] could not update from GitHub first, pushing anyway: {short(out) or code}", flush=True)
        git(["rebase", "--abort"], root)
    code, out = git(["push"], root)
    if code != 0:
        last = short(out) or str(code)
        print(f"[publish] NOT pushed ({last}). The results are committed on this computer and go up with the next push. "
              "If GitHub asks for a sign-in, run 'git push' once by hand in the repository folder.", flush=True)
        return
    print("[publish] pushed to GitHub", flush=True)


if __name__ == "__main__":
    sys.exit(main())
