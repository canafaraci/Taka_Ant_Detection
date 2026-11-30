"""Find when each feeder opened and closed, from the video alone (the cup's lid/lever moving).

When a feeder opens or closes, the mechanism inside the cup turns, so the picture inside that cup changes
at once, much more than anything else does (ants, light). This scans the keyframes of the whole video
(fast: no full decoding), finds those jumps per cup, refines each to about half a second, and pairs them
into open -> close periods. Expected design: every --period-min minutes one feeder opens for --open-min
minutes (e.g. tap 29, open 30, close 40, tap 59, open 60, close 70, ...). Periods where no lid movement was
found are listed as 'not found' so they can be checked by eye (or decided from ant visits later).

Usage (from the repository root):
  python FINAL/pipeline.py detect-feeders -- --video M:\\2026-11-13_21-31-04.mp4 \\
      --tracking-zones FINAL/runs/zones/tracking_zones.json [--output FINAL/runs/schedule_<video>]

Outputs (in --output):
  feeder_schedule.csv   trial, open_s, close_s, feeder, strength of the lid movement, source, note
  feeder_signal.csv     per keyframe: change inside each cup (for checking)
  feeder_schedule.png   the change signal with the detected openings and closings
  trials.json           the same trials in the format used by the Experiment tab
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


def passthrough_flag(ffmpeg: str) -> list[str]:
    help_text = subprocess.run([ffmpeg, "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
    return ["-fps_mode", "passthrough"] if "-fps_mode" in help_text else ["-vsync", "0"]


def probe(video: str) -> tuple[float, int, int, float]:
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, w, h, n / fps


def cup_masks(cups: list[dict], size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    return np.stack([((xx - c) ** 2 + (yy - c) ** 2) <= (min(cf["cup_radius"], size / 2) * 0.92) ** 2 for cf in cups])


def crops(im: np.ndarray, cups: list[dict], size: int) -> np.ndarray:
    out = []
    h, w = im.shape
    for cf in cups:
        x0 = int(min(max(cf["cx"] - size // 2, 0), w - size))
        y0 = int(min(max(cf["cy"] - size // 2, 0), h - size))
        out.append(im[y0:y0 + size, x0:x0 + size])
    return np.stack(out).astype(np.float32)


def read_frames(cmd: list[str], w: int, h: int):
    """Yield (pts_time, gray frame) from an ffmpeg command that writes raw gray frames and runs showinfo."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    times: list[float] = []

    def pump():
        for line in p.stderr:
            m = re.search(rb"pts_time:\s*([0-9.]+)", line)
            if m:
                times.append(float(m.group(1)))
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    i = 0
    try:
        while True:
            b = p.stdout.read(w * h)
            if len(b) < w * h:
                break
            th.join(0.01)
            yield (times[i] if i < len(times) else None), np.frombuffer(b, np.uint8).reshape(h, w)
            i += 1
    finally:
        p.stdout.close()
        p.wait()


def ffmpeg_cmd(ffmpeg, video, extra_in, vf, w, h):
    hw = ["-hwaccel", "auto"] if sys.platform == "win32" else (["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else [])
    return [ffmpeg, "-hide_banner", "-nostdin", "-v", "info", *hw, *extra_in, "-i", video, "-map", "0:v:0",
            "-vf", vf, *passthrough_flag(ffmpeg), "-pix_fmt", "gray", "-f", "rawvideo", "-"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--tracking-zones", default="FINAL/runs/zones/tracking_zones.json", help="Cup centres and radii.")
    p.add_argument("--output")
    p.add_argument("--period-min", type=float, default=30.0, help="Minutes from one opening to the next.")
    p.add_argument("--open-min", type=float, default=10.0, help="Minutes a feeder stays open.")
    p.add_argument("--tap-before-s", type=float, default=60.0, help="The tap comes this many seconds before the opening.")
    p.add_argument("--threshold", type=float, default=4.0, help="A jump must be this many times the typical change.")
    p.add_argument("--progress-every", type=int, default=50)
    return p


def main() -> None:
    a = build_parser().parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg is needed.")
    zc = json.loads(Path(a.tracking_zones).read_text())
    cups = zc["feeders"]
    names = [c["id"] for c in cups]
    fps, W, H, length = probe(a.video)
    size = int(max(c["cup_radius"] for c in cups) * 2 + 20) // 2 * 2
    masks = cup_masks(cups, size)
    out = Path(a.output) if a.output else Path("FINAL/runs") / f"schedule_{Path(a.video).stem[:30].replace(' ', '_')}"
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. keyframes of the whole video: change inside each cup from one keyframe to the next
    print(f"[feeders] scanning keyframes of {Path(a.video).name} ({length / 3600:.1f} h) for lid movements in {', '.join(names)}",
          flush=True)
    cmd = ffmpeg_cmd(ffmpeg, a.video, ["-skip_frame", "nokey"], "showinfo", W, H)
    times, sig, prev = [], [], None
    n_expected = None
    for k, (t, im) in enumerate(read_frames(cmd, W, H)):
        c = crops(im, cups, size)
        if prev is not None:
            sig.append([float(np.abs(c[i] - prev[i])[masks[i]].mean()) for i in range(len(cups))])
            times.append(t if t is not None else np.nan)
        prev = c
        if k and k % a.progress_every == 0:
            if n_expected is None and t:
                n_expected = int(length / (t / k)) if t > 0 else None
            print(f"[feeders] {k}/{n_expected or '?'} frames (keyframes, {t or 0:.0f} s of video)", flush=True)
    sig = np.array(sig)
    times = np.array(times, dtype=float)
    if len(sig) < 10:
        sys.exit("Too few keyframes read - is the video readable by ffmpeg?")
    step = float(np.nanmedian(np.diff(times)))
    print(f"[feeders] {len(sig) + 1} keyframes, one every {step:.1f} s", flush=True)
    with (out / "feeder_signal.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t_sec", *[f"change_{n}" for n in names]])
        for t, row in zip(times, sig):
            wr.writerow([round(t, 2), *[round(v, 3) for v in row]])

    # ---- 2. jumps per cup
    events = []                                    # (time, cup index, strength, keyframe index)
    for i in range(len(cups)):
        s = sig[:, i]
        base = float(np.median(s))
        thr = a.threshold * max(base, 0.3)
        hot = np.where(s > thr)[0]
        groups: list[list[int]] = []
        for j in hot:
            if groups and j - groups[-1][-1] <= 2:
                groups[-1].append(j)
            else:
                groups.append([j])
        for g in groups:
            j = max(g, key=lambda q: s[q])
            events.append([times[j], i, s[j] / max(base, 1e-6), j])
    events.sort()

    # ---- 3. refine each jump to ~0.5 s: decode the stretch between the two keyframes at 2 frames/s
    for ev in events:
        t1, i = ev[0], ev[1]
        t0 = max(t1 - step - 1, 0)
        cf = cups[i]
        x0 = int(min(max(cf["cx"] - size // 2, 0), W - size))
        y0 = int(min(max(cf["cy"] - size // 2, 0), H - size))
        cmd = ffmpeg_cmd(ffmpeg, a.video, ["-ss", f"{t0:.2f}", "-t", f"{t1 - t0 + 1:.2f}"],
                         f"fps=2,crop={size}:{size}:{x0}:{y0},showinfo", size, size)
        fr = [(t, im.astype(np.float32)) for t, im in read_frames(cmd, size, size)]
        if len(fr) >= 3:
            d = [np.abs(fr[k + 1][1] - fr[k][1])[masks[i]].mean() for k in range(len(fr) - 1)]
            k = int(np.argmax(d))
            ev[0] = t0 + (k + 1) * 0.5
    events.sort()

    # ---- 4. pair: each cup alternates closed -> open -> closed; an open period lasts about --open-min
    open_s = a.open_min * 60
    periods = []
    used = set()
    for e_idx, (t, i, st, _) in enumerate(events):
        if e_idx in used:
            continue
        close = next((k for k, (t2, i2, _, _) in enumerate(events)
                      if k > e_idx and k not in used and i2 == i and 0.5 * open_s <= t2 - t <= 1.5 * open_s), None)
        if close is None:
            continue
        used.update({e_idx, close})
        periods.append(dict(open_s=round(t, 1), close_s=round(events[close][0], 1), feeder=names[i],
                            open_strength=round(st, 1), close_strength=round(events[close][2], 1)))
    unpaired = []
    for k, (t, i, st, _) in enumerate(events):
        if k in used:
            continue
        mine = [e for e in events if e[1] == i]
        if t < 1.5 * open_s and mine[0][0] == t:          # first movement of this cup is a closing: it was open at the start
            periods.append(dict(open_s=round(max(t - open_s, 0.0), 1), close_s=round(t, 1), feeder=names[i], open_strength="",
                                close_strength=round(st, 1), clipped="already open when the video started"))
        elif t > length - 1.5 * open_s and mine[-1][0] == t:  # last movement is an opening: the video ends while open
            periods.append(dict(open_s=round(t, 1), close_s=round(min(t + open_s, length), 1), feeder=names[i],
                                open_strength=round(st, 1), close_strength="", clipped="video ends while open"))
        else:
            unpaired.append((t, i, st, _))
    periods.sort(key=lambda p: p["open_s"])

    # ---- 5. compare with the design: openings every --period-min; list periods with no lid movement
    period = a.period_min * 60
    notes = []
    if periods:
        phase = float(np.median([p["open_s"] % period for p in periods if not p.get("clipped")] or
                                [p["open_s"] % period for p in periods]))
        first = phase - period * np.floor(phase / period)
        expected = np.arange(first - period, length - 60, period)
        rows = []
        n = 0
        for te in expected:
            p = min(periods, key=lambda p: abs(p["open_s"] - te) if not p.get("clipped", "").startswith("already")
                    else abs(p["close_s"] - open_s - te))
            off = (p["close_s"] - open_s - te) if p.get("clipped", "").startswith("already") else p["open_s"] - te
            if abs(off) <= 120:
                n += 1
                note = p.get("clipped") or ("" if abs(off) <= 30 else f"opened {off:+.0f} s off the rhythm")
                rows.append(dict(trial=n, **{k: v for k, v in p.items() if k != "clipped"}, source="lid movement", note=note))
            elif te < 0:
                continue
            else:
                n += 1
                rows.append(dict(trial=n, open_s=round(te, 1), close_s=round(min(te + open_s, length), 1), feeder="", open_strength="",
                                 close_strength="", source="not found", note="no lid movement found: check the video "
                                 "(or let the Experiment tab decide from ant visits)"))
        extra = [p for p in periods if all(abs(p["open_s"] - r["open_s"]) > 1 for r in rows if r["source"] != "not found")]
        for p in extra:
            notes.append(f"extra opening at {p['open_s']:.0f} s ({p['feeder']}) outside the rhythm")
    else:
        rows = []
        notes.append("no open/close pairs found")
    for t, i, st, _ in unpaired:
        notes.append(f"unpaired lid movement at {t:.0f} s in {names[i]} (strength {st:.1f})")

    with (out / "feeder_schedule.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["trial", "open_s", "close_s", "feeder", "open_strength", "close_strength", "source", "note"])
        wr.writeheader()
        wr.writerows(rows)
    trials = [dict(trial=r["trial"], tap=None, open=None, close=None, feeder=r["feeder"],
                   tap_s=round(float(r["open_s"]) - a.tap_before_s, 1), open_s=float(r["open_s"]), close_s=float(r["close_s"]),
                   chance_left=None, chance_logged=None, notes=r["note"]) for r in rows]
    (out / "trials.json").write_text(json.dumps(trials, indent=1))
    (out / "schedule_manifest.json").write_text(json.dumps(dict(video=str(a.video), tracking_zones=str(a.tracking_zones),
                                                                period_min=a.period_min, open_min=a.open_min,
                                                                keyframe_step_s=step, notes=notes), indent=2))
    plot(out, times, sig, names, rows)
    found = sum(r["source"] == "lid movement" for r in rows)
    print(f"[feeders] {len(rows)} feeding periods expected, lid movement found for {found}:", flush=True)
    for r in rows:
        print(f"  trial {r['trial']:>3}: open {fmt(r['open_s'])} - close {fmt(r['close_s'])}  {r['feeder'] or '?':<13} {r['note']}",
              flush=True)
    for n_ in notes:
        print(f"  note: {n_}", flush=True)
    print(f"[feeders] done -> {out}", flush=True)


def fmt(sec) -> str:
    sec = int(round(float(sec)))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def plot(out: Path, times, sig, names, rows) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.4 * len(names)), sharex=True)
    axes = np.atleast_1d(axes)
    for i, (ax, n) in enumerate(zip(axes, names)):
        ax.plot(times / 60, sig[:, i], lw=0.8, color="#555")
        for r in rows:
            if r["feeder"] == n:
                ax.axvspan(float(r["open_s"]) / 60, float(r["close_s"]) / 60, color="#f4a261", alpha=0.35)
        ax.set_ylabel(f"change\n{n.replace('feeder_', '')} cup")
    for r in rows:
        if r["source"] == "not found":
            for ax in axes:
                ax.axvspan(float(r["open_s"]) / 60, float(r["close_s"]) / 60, color="#e63946", alpha=0.12)
    axes[-1].set_xlabel("minutes into the video   (orange: feeder open, from lid movement; red: expected opening not found)")
    fig.tight_layout()
    fig.savefig(out / "feeder_schedule.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
