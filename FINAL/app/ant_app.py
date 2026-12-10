"""Ant tracking app: one window to set zones, run tracking or the whole-video survey, and look at results.

Start it from the repository root (the folder that contains FINAL):
    python FINAL/pipeline.py app
"""
from __future__ import annotations

import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

APP_DIR = Path(__file__).resolve().parent
FINAL = APP_DIR.parent
REPO = FINAL.parent
RUNS = FINAL / "runs"
sys.path.insert(0, str(APP_DIR))
from zones_io import DEFAULTS, load_zones, save_zones, zones_complete  # noqa: E402

SETTINGS = Path.home() / ".taka_ant_app.json"
DEFAULT_CKPT = FINAL / "checkpoints" / "ours_v2_best.pt"
DEFAULT_ZONES = RUNS / "zones"
DEVICE_SETTINGS = FINAL / "device_settings.json"   # written by check_speed.py for this computer


def measured_device() -> dict:
    try:
        return json.loads(DEVICE_SETTINGS.read_text())
    except Exception:
        return {}


BATCH_DEFAULT = str(measured_device().get("batch", 8))
DEVICE_CHOICES = ["auto", "cuda", "cpu", "mps"]


# ------------------------------------------------------------------ helpers

def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except Exception:
        return {}


def save_settings(d: dict) -> None:
    try:
        SETTINGS.write_text(json.dumps(d, indent=2))
    except Exception:
        pass


def parse_time(text: str) -> float:
    """'10:00:00', '10:00', '36000', '36000s', '10h', '90m' -> seconds."""
    t = text.strip().lower()
    if not t:
        return 0.0
    if ":" in t:
        parts = [float(p) for p in t.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    m = re.fullmatch(r"([\d.]+)\s*([hms]?)", t)
    if not m:
        raise ValueError(f"Cannot read time '{text}'")
    v = float(m.group(1))
    return v * {"h": 3600, "m": 60, "s": 1, "": 1}[m.group(2)]


def video_details(path: str) -> dict | None:
    """fps, frame count, size and length of a video (None if it cannot be opened)."""
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    except Exception:
        return None
    if fps <= 0:
        return None
    return dict(fps=fps, frames=n, width=w, height=h, seconds=n / fps)


def default_track_fps(fps: float) -> str:
    """Track every 2nd frame: 15 fps -> 7.5, 10 fps -> 5 (lab PC speed setting)."""
    return f"{fps / 2:g}" if fps >= 9 else "0"


def fmt_time(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def open_path(p: Path) -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    elif os.name == "nt":
        os.startfile(str(p))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(p)])


def video_info(path: str) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def grab_frame(path: str, sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def rel(p: str | Path) -> str:
    """Path relative to the repository root when possible (commands run from there)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ run-time estimates

# Lab PC (GTX 1050) measurements; replaced by what this computer measured once a job of that kind has run.
SPEED_DEFAULTS = dict(sweep_s=1.76,      # s per full-tray search (tracking)
                      frame_s=0.20,      # s per tracked frame for the checks around each ant + decoding
                      overlay_s=0.06,    # extra s per tracked frame when the quick check video is written
                      survey_s=1.85,     # s per sampled survey frame
                      trace_fps_1080p=12.0, trace_fps_4k=4.0)   # trace video frames per second
_VINFO: dict = {}


def vinfo(path: str) -> dict | None:
    """video_details(), cached."""
    try:
        p = Path(path) if Path(path).is_absolute() else REPO / path
        key = (str(p), p.stat().st_mtime)
    except OSError:
        return None
    if key not in _VINFO:
        _VINFO[key] = video_details(str(p))
    return _VINFO[key]


def speed_model(app: "App") -> tuple[dict, bool]:
    """(speeds, learned): learned = at least one tracking run has been timed on this computer."""
    m = dict(SPEED_DEFAULTS)
    learned = app.settings.get("speed", {})
    if not learned.get("sweep_s"):                       # nothing timed yet: scale the lab PC numbers by the speed test
        md = measured_device()
        try:
            k = md["measured"][md["device"]]["sec_per_tile"] / 0.0384
            for key in ("sweep_s", "frame_s", "survey_s"):
                m[key] *= k
        except Exception:
            pass
    m.update({k: v for k, v in learned.items() if isinstance(v, (int, float)) and v > 0})
    return m, bool(learned.get("sweep_s"))


def _arg(args: list[str], name: str, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def est_track(app, seconds: float, video_fps: float, track_fps: float, sweep_s: float, overlay: bool, search: str = "full") -> float:
    m, _ = speed_model(app)
    step = max(1, round(video_fps / track_fps)) if track_fps > 0 else 1
    sweep = m.get("sweep_s_motion", 0.35 * m["sweep_s"]) if search == "motion" else m["sweep_s"]
    return seconds * (sweep / max(sweep_s, 0.1) + (m["frame_s"] + (m["overlay_s"] if overlay else 0)) * video_fps / step)


def est_trace(app, seconds: float, tracked_fps: float, scale: float) -> float:
    m, _ = speed_model(app)
    return seconds * tracked_fps / m["trace_fps_4k" if scale >= 0.99 else "trace_fps_1080p"]


def est_survey(app, seconds: float, step_s: float) -> float:
    m, _ = speed_model(app)
    return seconds / max(step_s, 0.1) * m["survey_s"] + 60


def estimate_step(app, args: list[str]) -> float | None:
    """Seconds one pipeline step should take on this computer (None if unknown)."""
    kind = args[0]
    try:
        if kind == "track-ants":
            info = vinfo(_arg(args, "--video", ""))
            if not info:
                return None
            start = float(_arg(args, "--start-seconds", 0))
            dur = min(float(_arg(args, "--duration-seconds", 60)), max(info["seconds"] - start, 0))
            return est_track(app, dur, info["fps"], float(_arg(args, "--track-fps", 0)), float(_arg(args, "--sweep-seconds", 2)),
                             "--overlay" in args, _arg(args, "--search", "full"))
        if kind == "trace-video":
            run = Path(_arg(args, "--run", ""))
            run = run if run.is_absolute() else REPO / run
            man = run / "track_manifest.json"
            if man.exists():
                mj = json.loads(man.read_text())
                tf = float(mj.get("tracked_fps") or mj.get("fps") or 10)
                return est_trace(app, float(mj.get("duration_seconds", 60)), tf, float(_arg(args, "--scale", 1.0)))
            return None
        if kind == "survey-video":
            info = vinfo(_arg(args, "--video", ""))
            if not info:
                return None
            h0 = float(_arg(args, "--start-hour", 0))
            h1 = _arg(args, "--end-hour")
            end = min(info["seconds"], float(h1) * 3600) if h1 is not None else info["seconds"]
            return est_survey(app, max(end - h0 * 3600, 0), float(_arg(args, "--step-seconds", 5)))
        if kind == "detect-feeders":
            info = vinfo(_arg(args, "--video", ""))
            return 30 + 60 * info["seconds"] / 3600 if info else None
        if kind == "experiment-results":
            return 5 if "--check" in args else 60
        if kind == "analyze-survey":
            return 90
    except Exception:
        return None
    return None


def fmt_dur(sec: float | None) -> str:
    if sec is None:
        return "unknown"
    sec = max(0, int(round(sec)))
    if sec < 60:
        return "under a minute"
    if sec < 3600:
        return f"~{round(sec / 60)} min"
    h, mi = divmod(round(sec / 60), 60)
    return f"~{h} h {mi:02d} min" if h < 48 else f"~{sec / 86400:.1f} days"


def estimate_note(app) -> str:
    _, learned = speed_model(app)
    return "(timed on this computer)" if learned else "(rough estimate - gets accurate after the first tracking run on this computer)"


# ------------------------------------------------------------------ keep the computer awake while jobs run

_AWAKE: set = set()
_CAFFEINATE = None


def keep_awake(reason: str, on: bool) -> None:
    """Stop the computer from going to sleep by itself while any job or the queue runs (the screen may still turn off).
    Windows: SetThreadExecutionState; macOS: caffeinate. It cannot stop a shutdown by a person, a power cut or a forced
    Windows Update restart."""
    global _CAFFEINATE
    before = bool(_AWAKE)
    (_AWAKE.add if on else _AWAKE.discard)(reason)
    now = bool(_AWAKE)
    if now == before:
        return
    try:
        if sys.platform == "win32":
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040
            flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if now else 0)
            if not ctypes.windll.kernel32.SetThreadExecutionState(flags) and now:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        elif sys.platform == "darwin":
            if now and _CAFFEINATE is None:
                _CAFFEINATE = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            elif not now and _CAFFEINATE is not None:
                _CAFFEINATE.terminate()
                _CAFFEINATE = None
    except Exception:
        pass


# ------------------------------------------------------------------ job runner (one job at a time)

class Runner:
    """Runs pipeline steps one after another. Tracking steps can run side by side (parallel > 1): any other step
    waits until nothing else runs, and nothing starts next to it."""

    def __init__(self, app: "App"):
        self.app = app
        self.q: queue.Queue = queue.Queue()
        self.steps: list[list[str]] = []
        self.on_done = None
        self.procs: dict[int, dict] = {}
        self.parallel, self.n_steps, self.step_no, self.done_steps = 1, 0, 0, 0
        self._polling = False

    def remaining_estimate(self) -> float:
        rest = sum(estimate_step(self.app, st) or 0 for st in self.steps)
        return rest / self.speedup() if self.parallel > 1 else rest

    def speedup(self) -> float:
        """Rough gain from running tracking side by side (the GPU and video decoding are shared)."""
        return 1.0 + 0.6 * (min(self.parallel, 3) - 1)

    @property
    def busy(self) -> bool:
        return bool(self.procs) or bool(self.steps)

    def run(self, steps: list[list[str]], title: str, on_done=None, parallel: int = 1, on_fail=None) -> None:
        if self.busy:
            messagebox.showwarning("Busy", "A job is already running. Stop it first or wait for it to finish.")
            return
        self.steps, self.on_done, self.on_fail = list(steps), on_done, on_fail
        n_track = sum(st[0] == "track-ants" for st in steps)
        self.parallel = max(1, min(int(parallel), n_track)) if n_track > 1 else 1
        self.n_steps, self.step_no, self.done_steps = len(steps), 0, 0
        self.failed = False
        self.title, self.bufs = title, {}
        self.app.log_clear()
        self.app.log(f"=== {title} ===\n")
        total = [estimate_step(self.app, st) for st in steps]
        if any(t is not None for t in total):
            tot = sum(t or 0 for t in total)
            if self.parallel > 1:
                trk = sum(t or 0 for t, st in zip(total, steps) if st[0] == "track-ants")
                tot = tot - trk + trk / self.speedup()
                self.app.log(f"Estimated time: {fmt_dur(tot)} with {self.parallel} tracking runs at once {estimate_note(self.app)}\n")
            else:
                self.app.log(f"Estimated time: {fmt_dur(tot)} {estimate_note(self.app)}\n")
        self.app.set_status(title, running=True)
        keep_awake("job", True)
        self._fill()
        if not self._polling:
            self._polling = True
            self.app.after(200, self._poll)

    LIGHT = ("publish-results",)          # quick steps that may run next to tracking (one at a time)

    def _fill(self) -> None:
        i = 0
        while i < len(self.steps):
            nxt = self.steps[i]
            kinds = [p["args"][0] for p in self.procs.values()]
            heavy = [k for k in kinds if k not in self.LIGHT]
            if nxt[0] in self.LIGHT:
                if any(k in self.LIGHT for k in kinds) or any(k != "track-ants" for k in heavy):
                    i += 1                                 # wait for the other publish / a non-tracking step
                    continue
                self._start(self.steps.pop(i))
                continue
            if nxt[0] == "track-ants":
                if any(k != "track-ants" for k in heavy) or len(heavy) >= self.parallel:
                    break
                self._start(self.steps.pop(i))
                continue
            if self.procs:                                 # any other step runs alone
                break
            self._start(self.steps.pop(i))
            break
        if not self.procs and not self.steps:
            keep_awake("job", False)
            self.regroup_log()
            if getattr(self, "failed", False):
                self.app.set_status("Stopped / failed - see log", running=False)
                if getattr(self, "on_fail", None):
                    self.app.after(100, self.on_fail)
                return
            self.app.set_status("Finished", running=False)
            if self.on_done:
                self.app.after(100, self.on_done)

    def _start(self, args: list[str]) -> None:
        wid = next(i for i in range(1, 100) if i not in self.procs)
        self.step_no += 1
        light = args[0] in self.LIGHT
        if not light:
            for p in self.procs.values():                  # timings of runs sharing the computer are not learned
                p["solo"] = False
        cmd = [sys.executable, str(FINAL / "pipeline.py"), *args]
        pre = f"[{wid}] " if self.parallel > 1 else ""
        self.app.log(pre + "$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd[1:]) + "\n")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        self.procs[wid] = dict(proc=proc, args=args, t0=time.time(), obs=dict(done_before=0, hour=None), solo=not light and not any(q["args"][0] not in self.LIGHT for q in self.procs.values()),
                               frac=0.0, left=None, idx=self.step_no)
        self.bufs[self.step_no] = ["$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd[1:]) + "\n"]
        threading.Thread(target=self._pump, args=(wid, proc), daemon=True).start()

    def _pump(self, wid: int, proc) -> None:
        for line in proc.stdout:
            self.q.put((wid, line))
        proc.wait()
        self.q.put((wid, ("__exit__", proc.returncode)))

    def _poll(self) -> None:
        try:
            while True:
                wid, item = self.q.get_nowait()
                p = self.procs.get(wid)
                if p is None:
                    continue
                if isinstance(item, tuple):
                    code = item[1]
                    self.procs.pop(wid)
                    if code != 0:
                        self.bufs.setdefault(p["idx"], []).append(f"[stopped with exit code {code}]\n")
                    if code == 0:
                        self.done_steps += 1
                        if p["solo"]:
                            self.learn(p)
                        self.publish_after(p["args"])
                        self._fill()
                    else:
                        self.app.log(f"\n{'[' + str(wid) + '] ' if self.parallel > 1 else ''}[stopped with exit code {code}]\n")
                        self.steps, self.failed = [], True
                        for o in self.procs.values():
                            o["proc"].terminate()
                        if not self.procs:
                            self._fill()
                    continue
                self.app.log((f"[{wid}] " if self.parallel > 1 else "") + item)
                self.bufs.setdefault(p["idx"], []).append(item)
                self.observe(wid, p, item)
        except queue.Empty:
            pass
        if self.procs or self.steps:
            self.app.after(200, self._poll)
        else:
            self._polling = False

    def publish_after(self, args: list[str]) -> None:
        """Results to git: as soon as a tracking run, experiment results or a survey analysis is finished."""
        if not self.app.settings.get("auto_publish", True):
            return
        kind = args[0]
        out = _arg(args, "--output") if kind in ("track-ants", "experiment-results", "detect-feeders") else \
            _arg(args, "--survey") if kind == "analyze-survey" else None
        if out:
            repo = (self.app.settings.get("results_repo") or "").strip()
            self.steps.insert(0, ["publish-results", "--", "--run", out, *(["--repo", repo] if repo else [])])
            self.n_steps += 1

    def regroup_log(self) -> None:
        """After runs side by side, rewrite the log step by step in time order (1st feeding period, 2nd, ...)."""
        if self.parallel <= 1 or not self.bufs:
            return
        self.app.log_clear()
        self.app.log(f"=== {self.title} === (log regrouped step by step)\n")
        for idx in sorted(self.bufs):
            lines = self.bufs[idx]
            first = lines[0] if lines else ""
            win = ""
            if "track-ants" in first:
                try:
                    toks = first.split()
                    s0 = float(toks[toks.index("--start-seconds") + 1]); d0 = float(toks[toks.index("--duration-seconds") + 1])
                    win = f"  (video {fmt_time(s0)} - {fmt_time(s0 + d0)})"
                except (ValueError, IndexError):
                    pass
            mt = re.search(r"_trial(\d+)", first)
            name = f"feeding period {int(mt.group(1))}" if mt else ("results" if "experiment-results" in first else
                                                                    "feeder openings" if "detect-feeders" in first else
                                                                    "to GitHub" if "publish-results" in first else f"step {idx}")
            self.app.log(f"\n----- {name}{win} -----\n")
            for ln in lines:
                self.app.log(ln)

    def observe(self, wid: int, P: dict, line: str) -> None:
        """Pick timing figures out of a log line, show progress and the time left."""
        o, args = P["obs"], P["args"]
        kind = args[0]
        m = re.search(r"full sweep every (\d+) tracked frames", line)
        if m:
            o["sweep_every"] = int(m.group(1))
        m = re.search(r"(\d+)/(\d+) frames\s+([\d.]+) fps \(([\d.]+)x real time\).*sweep (\d+) ms\s+local (\d+) ms", line)
        if m:
            o.update(n=int(m.group(1)), fps=float(m.group(3)), rt=m.group(4), sweep_ms=int(m.group(5)))
        m = re.search(r"\[survey\] (\S+): (\d+)/(\d+) frames, ([\d.]+) s/frame", line)
        if m:
            if o.get("hour") not in (None, m.group(1)):
                o["done_before"] += o.get("hour_total", 0)
            o.update(hour=m.group(1), hour_n=int(m.group(2)), hour_total=int(m.group(3)), s_per_frame=float(m.group(4)))
        m = re.search(r"\[trace\] done: (\d+) frames", line)
        if m:
            o["trace_frames"] = int(m.group(1))
        el = time.time() - P["t0"]
        pr = re.search(r"(\d+)/(\d+) frames", line)
        left = None
        if kind == "survey-video" and o.get("s_per_frame"):
            info = vinfo(_arg(args, "--video", ""))
            est = estimate_step(self.app, args)
            if info and est:
                total_frames = (est - 60) / max(speed_model(self.app)[0]["survey_s"], 1e-6)
                left = max(total_frames - o["done_before"] - o["hour_n"], 0) * o["s_per_frame"] + 60
                P["frac"] = min(1.0, (o["done_before"] + o["hour_n"]) / max(total_frames, 1))
        elif pr and int(pr.group(1)) > 0:
            n, tot = int(pr.group(1)), int(pr.group(2))
            left = el * (tot - n) / n
            P["frac"] = n / max(tot, 1)
        if left is None:
            return
        P["left"] = left
        if self.parallel > 1:
            self.app.set_progress(int(1000 * (self.done_steps + sum(q["frac"] for q in self.procs.values()))),
                                  1000 * self.n_steps)
            left = max(q["left"] or 0 for q in self.procs.values())
        elif pr:
            self.app.set_progress(int(pr.group(1)), int(pr.group(2)))
        left += self.remaining_estimate()
        if self.n_steps > 1:
            step = (f"{self.done_steps}/{self.n_steps} done, {len(self.procs)} running  " if self.parallel > 1
                    else f"step {self.step_no}/{self.n_steps}  ")
        else:
            step = ""
        rt = f"({o['rt']}x real time) " if kind == "track-ants" and o.get("rt") and self.parallel == 1 else ""
        d = fmt_dur(left)
        self.app.set_status(f"Running {step}{rt}" + (f"about {d.lstrip('~')} left" if d.startswith("~") else f"{d} left"), running=True)

    def learn(self, P: dict) -> None:
        """Remember how fast this computer was, for the next estimates."""
        o, args, sp = P["obs"], P["args"], self.app.settings.setdefault("speed", {})
        try:
            kind = args[0]
            if kind == "track-ants" and o.get("n", 0) >= 200 and o.get("fps") and o.get("sweep_every"):
                sweep = o["sweep_ms"] / 1000
                per_frame = max(1 / o["fps"] - sweep / o["sweep_every"], 0.01)
                sp["sweep_s_motion" if _arg(args, "--search") == "motion" else "sweep_s"] = round(sweep, 3)
                if "--overlay" in args:
                    sp["overlay_s"] = round(max(per_frame - sp.get("frame_s", SPEED_DEFAULTS["frame_s"]), 0.0), 3)
                else:
                    sp["frame_s"] = round(per_frame, 3)
            elif kind == "survey-video" and o.get("s_per_frame"):
                sp["survey_s"] = round(o["s_per_frame"], 3)
            elif kind == "trace-video" and o.get("trace_frames"):
                fps = o["trace_frames"] / max(time.time() - P["t0"], 1e-6)
                sp["trace_fps_4k" if float(_arg(args, "--scale", 1.0)) >= 0.99 else "trace_fps_1080p"] = round(fps, 2)
            else:
                return
            save_settings(self.app.settings)
        except Exception:
            pass

    def stop(self) -> None:
        if self.procs:
            self.steps = []
            keep_awake("job", False)
            for p in self.procs.values():
                p["proc"].terminate()
            self.app.log("\n[stop requested]\n")


# ------------------------------------------------------------------ shared field widgets

class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _e=None):
        if self.tip or not self.text:
            return
        x, y = self.widget.winfo_rootx() + 10, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", background="#ffffe0", relief="solid", borderwidth=1,
                 wraplength=360).pack(ipadx=4, ipady=2)

    def hide(self, _e=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None

class PathField(ttk.Frame):
    def __init__(self, master, label, var, kind="file", filetypes=None, width=60):
        super().__init__(master)
        ttk.Label(self, text=label, width=14).pack(side="left")
        ttk.Entry(self, textvariable=var, width=width).pack(side="left", fill="x", expand=True)
        ttk.Button(self, text="Browse...", command=lambda: self.browse(var, kind, filetypes)).pack(side="left", padx=4)

    @staticmethod
    def browse(var, kind, filetypes):
        start = str(Path(var.get()).parent) if var.get() else str(REPO)
        if kind == "dir":
            p = filedialog.askdirectory(initialdir=start)
        else:
            p = filedialog.askopenfilename(initialdir=start, filetypes=filetypes or [("All files", "*.*")])
        if p:
            var.set(p)


# ------------------------------------------------------------------ Zones tab

class ZonesTab(ttk.Frame):
    TOOLS = [("Tray outline", "tray"), ("Nest slide (excluded)", "slide"), ("Nest opening", "nest"),
             ("Left feeder cup", "feeder_left"), ("Right feeder cup", "feeder_right")]
    HELP = {
        "tray": "Click around the edge of the tray floor, point by point. Press 'Close outline' when done.",
        "slide": "Click two opposite corners of the nest slide. Ants are not detected on it.",
        "nest": "Click the centre of the nest opening (where ants go in and out).",
        "feeder_left": "Click the centre of the left cup, then a point on its rim.",
        "feeder_right": "Click the centre of the right cup, then a point on its rim.",
    }

    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        self.img: np.ndarray | None = None
        self.scale = 1.0
        self.z: dict = {"feeders": {}}
        self.pending: list = []
        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=6)
        PathField(top, "Video", app.video, filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")]).pack(fill="x")
        PathField(top, "Zones folder", app.zones_dir, kind="dir").pack(fill="x", pady=2)
        row = ttk.Frame(top)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Frame at", width=14).pack(side="left")
        self.t_var = tk.StringVar(value="10:00:00")
        ttk.Entry(row, textvariable=self.t_var, width=10).pack(side="left")
        ttk.Button(row, text="Load frame", command=self.load_frame).pack(side="left", padx=4)
        ttk.Button(row, text="Load zones from folder", command=self.load_existing).pack(side="left", padx=4)
        ttk.Button(row, text="Save zones", command=self.save).pack(side="left", padx=12)
        self.info = ttk.Label(row, text="")
        self.info.pack(side="left", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        side = ttk.Frame(body)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Tool", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.tool = tk.StringVar(value="nest")
        for label, key in self.TOOLS:
            ttk.Radiobutton(side, text=label, value=key, variable=self.tool, command=self.tool_changed).pack(anchor="w")
        ttk.Button(side, text="Close outline", command=self.close_outline).pack(fill="x", pady=(8, 2))
        ttk.Button(side, text="Clear this zone", command=self.clear_zone).pack(fill="x", pady=2)
        self.help = ttk.Label(side, text="", wraplength=200, foreground="#444")
        self.help.pack(anchor="w", pady=8)
        ttk.Separator(side).pack(fill="x", pady=6)
        ttk.Label(side, text="Sizes (px, full frame)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.size_vars = {}
        for key, label in [("nest_clearance", "Ignore circle at opening"), ("nest_enter", "Counts as going in"),
                           ("nest_birth", "New ants may appear"), ("hide_margin", "Cup: hidden margin"),
                           ("exit_margin", "Cup: coming-out margin")]:
            f = ttk.Frame(side)
            f.pack(fill="x")
            ttk.Label(f, text=label, width=22).pack(side="left")
            v = tk.StringVar(value=str(DEFAULTS[key]))
            ttk.Entry(f, textvariable=v, width=6).pack(side="left")
            v.trace_add("write", lambda *_: self.redraw())
            self.size_vars[key] = v
        self.canvas = tk.Canvas(body, bg="#222", width=1100, height=620, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.tool_changed()

    # -- data
    def sizes(self) -> dict:
        out = {}
        for k, v in self.size_vars.items():
            try:
                out[k] = int(float(v.get()))
            except ValueError:
                out[k] = DEFAULTS[k]
        return out

    def load_frame(self):
        v = self.app.video.get()
        if not v or not Path(v).exists():
            messagebox.showerror("Video", "Choose a video file first.")
            return
        try:
            t = parse_time(self.t_var.get())
        except ValueError as e:
            messagebox.showerror("Time", str(e))
            return
        fps, n, w, h = video_info(v)
        if n and t * fps >= n:                         # past the end: use the middle of the video
            t = n / fps / 2
            self.t_var.set(fmt_time(t))
        img = grab_frame(v, t)
        if img is None:
            messagebox.showerror("Video", "Could not read a frame at that time.")
            return
        self.img = img
        self.z["frame_h"], self.z["frame_w"] = img.shape[:2]
        self.info.config(text=f"{w}x{h}, {fps:.0f} fps, {fmt_time(n / fps)} long")
        self.redraw()

    def load_existing(self):
        d = Path(self.app.zones_dir.get() or DEFAULT_ZONES)
        if not d.exists():
            messagebox.showinfo("Zones", f"No folder {d}")
            return
        z = load_zones(d)
        if not z.get("nest") and not z.get("feeders") and not z.get("tray"):
            messagebox.showinfo("Zones", "No zone files found in that folder.")
            return
        self.z.update({k: v for k, v in z.items() if v})
        for k in self.size_vars:
            if k in z:
                self.size_vars[k].set(str(z[k]))
        if self.img is None:
            self.load_frame()
        self.redraw()

    def save(self):
        if not self.z.get("frame_w"):
            messagebox.showerror("Zones", "Load a frame first.")
            return
        missing = [n for n, ok in [("tray outline", self.z.get("tray")), ("nest opening", self.z.get("nest")),
                                   ("left feeder", self.z["feeders"].get("feeder_left")),
                                   ("right feeder", self.z["feeders"].get("feeder_right"))] if not ok]
        d = Path(self.app.zones_dir.get() or DEFAULT_ZONES)
        if missing and not messagebox.askyesno("Zones", "Not set yet: " + ", ".join(missing) + ".\nSave anyway?"):
            return
        if d.resolve() == DEFAULT_ZONES.resolve() and not messagebox.askyesno(
                "Zones", f"This overwrites the zones used for the main video:\n{d}\nContinue?"):
            return
        written = save_zones(d, dict(self.z, **self.sizes()), Path(self.app.video.get()).name)
        self.app.save()
        messagebox.showinfo("Zones", "Saved in " + str(d) + ":\n" + "\n".join(written))

    # -- interaction
    def tool_changed(self):
        self.pending = []
        self.help.config(text=self.HELP[self.tool.get()])
        self.redraw()

    def clear_zone(self):
        k = self.tool.get()
        if k == "tray":
            self.z.pop("tray", None)
        elif k == "slide":
            self.z.pop("nest_slide", None)
        elif k == "nest":
            self.z.pop("nest", None)
        else:
            self.z["feeders"].pop(k, None)
        self.pending = []
        self.redraw()

    def close_outline(self):
        if self.tool.get() == "tray" and len(self.pending) >= 3:
            self.z["tray"] = [[int(x), int(y)] for x, y in self.pending]
            self.pending = []
            self.redraw()

    def click(self, e):
        if self.img is None:
            return
        x, y = (e.x - self.ox) / self.scale, (e.y - self.oy) / self.scale
        if not (0 <= x < self.img.shape[1] and 0 <= y < self.img.shape[0]):
            return
        k = self.tool.get()
        self.pending.append((x, y))
        if k == "nest":
            self.z["nest"] = dict(cx=int(x), cy=int(y))
            self.pending = []
        elif k == "slide" and len(self.pending) == 2:
            (x1, y1), (x2, y2) = self.pending
            self.z["nest_slide"] = [int(min(x1, x2)), int(min(y1, y2)), int(abs(x2 - x1)), int(abs(y2 - y1))]
            self.pending = []
        elif k.startswith("feeder") and len(self.pending) == 2:
            (cx, cy), (ex, ey) = self.pending
            self.z["feeders"][k] = dict(cx=int(cx), cy=int(cy), r=int(np.hypot(ex - cx, ey - cy)))
            self.pending = []
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.img is None:
            c.create_text(20, 20, anchor="nw", fill="#ddd",
                          text="Choose a video and press 'Load frame'. Then pick a tool on the left and click on the picture.")
            return
        cw, ch = max(c.winfo_width(), 200), max(c.winfo_height(), 200)
        H, W = self.img.shape[:2]
        self.scale = min(cw / W, ch / H)
        self.ox, self.oy = (cw - W * self.scale) / 2, (ch - H * self.scale) / 2
        small = cv2.resize(self.img, (int(W * self.scale), int(H * self.scale)), interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        c.create_image(self.ox, self.oy, anchor="nw", image=self._photo)
        S = lambda x, y: (self.ox + x * self.scale, self.oy + y * self.scale)  # noqa: E731
        circ = lambda x, y, r, **kw: c.create_oval(*S(x - r, y - r), *S(x + r, y + r), **kw)  # noqa: E731
        sz = self.sizes()
        if self.z.get("tray"):
            pts = [v for p in self.z["tray"] for v in S(*p)]
            c.create_polygon(*pts, outline="#33ff66", fill="", width=2)
        if self.z.get("nest_slide"):
            x, y, w, h = self.z["nest_slide"]
            c.create_rectangle(*S(x, y), *S(x + w, y + h), outline="#ff4444", width=2, dash=(4, 2))
            c.create_text(*S(x, y - 12), anchor="sw", text="nest slide (excluded)", fill="#ff6666")
        if self.z.get("nest"):
            n = self.z["nest"]
            circ(n["cx"], n["cy"], sz["nest_birth"], outline="#ff66ff", dash=(3, 3))
            circ(n["cx"], n["cy"], sz["nest_enter"], outline="#ff66ff", width=2)
            circ(n["cx"], n["cy"], sz["nest_clearance"], outline="#aa00aa", fill="", width=1)
            c.create_text(*S(n["cx"], n["cy"] + sz["nest_birth"] + 10), anchor="n", text="nest opening", fill="#ff88ff")
        for k, f in self.z.get("feeders", {}).items():
            circ(f["cx"], f["cy"], f["r"], outline="#ff9900", width=2)
            circ(f["cx"], f["cy"], f["r"] + sz["hide_margin"], outline="#ff9900", dash=(2, 2))
            circ(f["cx"], f["cy"], f["r"] + sz["exit_margin"], outline="#ffcc66", dash=(4, 4))
            c.create_text(*S(f["cx"], f["cy"] + f["r"] + sz["exit_margin"] + 10), anchor="n", text=k.replace("_", " "), fill="#ffbb55")
        for p in self.pending:
            x, y = S(*p)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#00ffff", outline="")
        if self.tool.get() == "tray" and len(self.pending) > 1:
            c.create_line(*[v for p in self.pending for v in S(*p)], fill="#00ffff", width=2)


# ------------------------------------------------------------------ Track tab

def device_picker(parent, app: "App") -> ttk.Frame:
    """'Run on' choice shared by the Track and Survey tabs."""
    fr = ttk.Frame(parent)
    m = measured_device()
    lab = ttk.Label(fr, text="Run on:")
    lab.pack(side="left")
    ttk.Combobox(fr, textvariable=app.device, values=DEVICE_CHOICES, width=6, state="readonly").pack(side="left", padx=4)
    hint = f"(auto = {m['device'].upper()}, measured)" if m.get("device") else "(auto = GPU if available)"
    ttk.Label(fr, text=hint, foreground="#555").pack(side="left")
    Tooltip(lab, "auto: what the speed test chose for this computer (or the GPU if no test was run). "
                 "cuda = NVIDIA GPU, cpu = processor only, mps = Apple GPU. Re-run the speed test with "
                 ".venv\\Scripts\\python.exe FINAL\\check_speed.py after changing hardware.")
    return fr


# (argument, label, default, help). Defaults must match track_ants.build_parser().
TRACK_SETTINGS = [
    ("Detection", None, None, None),
    ("sweep-seconds", "Full-tray search every (s)", "2.0", "How often the whole tray is searched for ants. Between searches only the areas around known ants are checked. Shorter = new ants found sooner, but slower."),
    ("crop", "Check area around each ant (px)", "128", "Size of the square checked around each known ant between full searches."),
    ("score-threshold", "Keep detections with score >=", "0.3", "Weakest detection that can continue an ant that is already tracked."),
    ("birth-threshold", "New ant needs score >=", "0.5", "Weakest detection that can start a new ID (at the nest or at a cup)."),
    ("full-search-seconds", "Whole-tray search every (s)", "30", "With 'Tray search: motion', the in-between searches only cover the parts of the tray where something moved (and around lost ants); the whole tray is searched this often."),
    ("track-fps", "Track at (frames/s, 0 = all)", "0", "Speed setting. 0 tracks every frame. A lower number skips frames: 7.5 on 15 fps video uses every 2nd frame (about 2x faster), 5 every 3rd. All other settings are in seconds, so they keep working. Below ~5 fast ants are lost more often."),
    ("batch", "Areas per detector call", BATCH_DEFAULT, "Speed setting. How many image pieces the model checks at once. Default = what the speed test (check_speed.py) found best on this computer. Lower it if you get 'out of memory'."),
    ("Movement", None, None, None),
    ("max-speed", "Fastest ant speed (px/s)", "250", "How far a visible ant may move between frames (divided by the frame rate)."),
    ("merge-radius", "Touching distance (px)", "25", "An ant that vanishes this close to another ant is treated as touching it (both IDs kept)."),
    ("Lost ants", None, None, None),
    ("lost-after-seconds", "Unseen before 'lost' (s)", "0.3", "An ant not detected for this long is lost (or, at a cup / the nest, has gone in)."),
    ("lost-speed", "Lost search grows by (px/s)", "40", "The area in which a lost ant can be found again grows this fast while it is lost."),
    ("lost-max-radius", "Largest lost search (px)", "600", "Upper limit of that search area."),
    ("orphan-seconds", "Unexplained ant: follow for (s)", "1.5", "A detection no ID explains must be followed this long (and move) before it becomes an ID."),
    ("orphan-move", "Unexplained ant: must move (px)", "20", "...and must move at least this far (still specks never qualify)."),
    ("Still and dead", None, None, None),
    ("pin-seconds", "Still before pinned (s)", "3", "An ant that has not moved for this long is held to its spot, so a passing ant cannot take its ID."),
    ("still-radius", "Counts as not moving within (px)", "8", "Movement smaller than this does not count as moving."),
    ("still-check-seconds", "Still ants: check every (s)", "1", "Speed setting for big colonies. Ants that have been still for 'Still before pinned' are checked only this often instead of every frame. A resting ant that starts walking is picked up at the next check. 0 = every frame."),
    ("dead-minutes", "Dead after not moving for (min)", "5", "Then the ID is dead for good: never moves, never counted as an ant again."),
    ("static-minutes", "Fixed mark after (min)", "5", "A spot found in nearly every full search for this long is a fixed mark (debris, a mark on a cup rim, a dead ant) and is ignored from then on."),
    ("static-fraction", "...found in this share of searches", "0.8", "How often the spot must be found (0-1) to count as a fixed mark."),
    ("Feeders", None, None, None),
    ("feeder-min-seconds", "Out of sight in cup at least (s)", "3", "An ant must stay hidden in a cup this long to count as going in. Shorter disappearances at the rim are the detector missing an ant on the sleeve or rim."),
    ("exit-move", "Out of cup: must move (px)", "20", "An ant coming out of a cup counts as leaving only after it has moved this far. If it vanishes at the rim first, it never left: stops a mark or a sleeve flicker at the rim from making fake visits."),
    ("Nest", None, None, None),
    ("nest-grace", "Back out of nest within (s)", "10", "An ant that just went into the nest and comes straight out keeps its ID."),
]

class TrackTab(ttk.Frame):
    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        f = ttk.Frame(self)
        f.pack(fill="x", padx=10, pady=10)
        PathField(f, "Video", app.video, filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")]).pack(fill="x", pady=2)
        PathField(f, "Model", app.ckpt, filetypes=[("Checkpoints", "*.pt"), ("All", "*.*")]).pack(fill="x", pady=2)
        PathField(f, "Zones folder", app.zones_dir, kind="dir").pack(fill="x", pady=2)
        g = ttk.Frame(f)
        g.pack(fill="x", pady=8)
        self.start = tk.StringVar(value="10:00:00")
        self.dur = tk.StringVar(value="10")
        self.name = tk.StringVar(value="")
        self.overlay = tk.BooleanVar(value=True)
        self.trace = tk.StringVar(value="1080p")
        for i, (lab, w) in enumerate([("Start (h:mm:ss)", ttk.Entry(g, textvariable=self.start, width=10)),
                                      ("Length (minutes)", ttk.Entry(g, textvariable=self.dur, width=8)),
                                      ("Run name (optional)", ttk.Entry(g, textvariable=self.name, width=28))]):
            ttk.Label(g, text=lab).grid(row=0, column=2 * i, sticky="w", padx=(0, 4))
            w.grid(row=0, column=2 * i + 1, sticky="w", padx=(0, 16))
        o = ttk.Frame(f)
        o.pack(fill="x")
        self.info = ttk.Label(f, text="", foreground="#0a5")
        self.info.pack(anchor="w", pady=(0, 4))
        self.video_fps: float | None = None
        ttk.Checkbutton(o, text="Quick check video while running (overlay.mp4, 1080p; costs some speed)", variable=self.overlay).pack(side="left")
        ttk.Label(o, text="   Trace video afterwards:").pack(side="left")
        ttk.Combobox(o, textvariable=self.trace, values=["none", "1080p", "4K"], width=7, state="readonly").pack(side="left")
        device_picker(o, app).pack(side="left", padx=(16, 0))
        self.search = tk.StringVar(value=app.settings.get("search", "motion"))
        l_ = ttk.Label(o, text="   Tray search:")
        l_.pack(side="left")
        ttk.Combobox(o, textvariable=self.search, values=["motion", "full"], width=7, state="readonly").pack(side="left")
        Tooltip(l_, "motion: between whole-tray searches, only search where something moved (much faster when most of the tray is "
                    "still). full: search the whole tray every time (the old way, for comparison).")
        self.auto_publish = tk.BooleanVar(value=app.settings.get("auto_publish", True))

        def _ap(*_):
            app.settings["auto_publish"] = bool(self.auto_publish.get())
            save_settings(app.settings)
        self.auto_publish.trace_add("write", _ap)
        cb = ttk.Checkbutton(o, text="Results to GitHub after each run", variable=self.auto_publish)
        cb.pack(side="left", padx=(16, 0))
        Tooltip(cb, "After every tracking run, feeder-opening search, experiment result and survey analysis, everything needed "
                    "for the analysis (all tables incl. tracks.csv, graphs, reports, settings; not the videos) is copied to "
                    "results/<video>/<run>/ and committed and pushed. Big tables are gzip-compressed (.csv.gz, ~10x smaller) "
                    "and split into parts if needed. Before the first unattended run, push once by hand on this computer so "
                    "the GitHub sign-in is remembered.")
        self.results_repo = tk.StringVar(value=app.settings.get("results_repo", ""))

        def _rr(*_):
            app.settings["results_repo"] = self.results_repo.get().strip()
            save_settings(app.settings)
        self.results_repo.trace_add("write", _rr)
        rr = PathField(f, "Results repo", self.results_repo, kind="dir")
        rr.pack(fill="x", pady=2)
        Tooltip(rr, "Leave empty to push results into this repository (results/ folder). For a big colony, results grow by "
                    "hundreds of MB per day: then clone a separate results repository on this computer and choose its folder here.")
        self.settings_vars: dict[str, tk.StringVar] = {}
        saved = app.settings.get("track_settings", {})
        sf = ttk.LabelFrame(f, text="Tracking settings (hover a name for an explanation; times in seconds, distances in full-frame pixels)")
        sf.pack(fill="x", pady=(10, 0))
        col, row = 0, 0
        for arg, label, default, helptext in TRACK_SETTINGS:
            if label is None:
                if row:
                    col, row = col + 1, 0
                ttk.Label(sf, text=arg, font=("TkDefaultFont", 10, "bold")).grid(row=0, column=2 * col, columnspan=2, sticky="w", padx=8, pady=(4, 2))
                row = 1
                continue
            v = tk.StringVar(value=str(saved.get(arg, default)))
            self.settings_vars[arg] = v
            lab = ttk.Label(sf, text=label)
            lab.grid(row=row, column=2 * col, sticky="w", padx=(8, 4), pady=1)
            ttk.Entry(sf, textvariable=v, width=7).grid(row=row, column=2 * col + 1, sticky="w", padx=(0, 14), pady=1)
            Tooltip(lab, helptext)
            row += 1
        app.video.trace_add("write", lambda *_: self.after_idle(self.video_changed))
        self.after(200, lambda: self.video_changed(initial=True))
        ttk.Button(sf, text="Reset to defaults", command=self.reset_settings).grid(row=20, column=0, columnspan=2, sticky="w", padx=8, pady=6)
        es = app.settings.get("experiment", {})
        if not es.get("window_v2"):                      # narrower trial windows since 2026-12-02
            es = dict(es, before="2", after="3")
        self.chance = tk.StringVar(value=es.get("chance", "80"))
        self.win_before = tk.StringVar(value=es.get("before", "2"))
        self.win_after = tk.StringVar(value=es.get("after", "3"))
        self.parallel = tk.StringVar(value=str(es.get("parallel", "2")))
        fp = ttk.LabelFrame(f, text="Feeder openings (found from the lever moving inside each cup) - only entries into an OPEN cup count as visits")
        fp.pack(fill="x", pady=(10, 0))
        r1 = ttk.Frame(fp)
        r1.pack(fill="x", padx=8, pady=(4, 2))
        self.sched_lbl = ttk.Label(r1, text="", foreground="#0a5")
        self.sched_lbl.pack(side="left")
        ttk.Button(r1, text="Show plot", command=lambda: open_path(self.schedule_dir() / "feeder_schedule.png")
                   if (self.schedule_dir() / "feeder_schedule.png").exists() else None).pack(side="right")
        ttk.Button(r1, text="Find feeder openings again", command=self.find_openings).pack(side="right", padx=6)
        r2 = ttk.Frame(fp)
        r2.pack(fill="x", padx=8, pady=(2, 6))
        for lab, var, w, tip in [
                ("Chance LEFT opens (%)", self.chance, 16,
                 "The programmed chance that the LEFT feeder is the one that opens: one number (80), or per trial range when it "
                 "changes, e.g. '1-10:80, 11-20:20' (trials = feeding periods in the order found in the video)."),
                ("Trial windows: from tap minus (min)", self.win_before, 5,
                 "'Track trial windows' tracks each feeding period from this long before the tap (the tap is 1 min before the opening) ..."),
                ("to close plus (min)", self.win_after, 5, "... to this long after the feeder closes."),
                ("Trial windows at once", self.parallel, 3,
                 "How many feeding periods are tracked side by side. 2 uses the graphics card and processor better (roughly 1.5x "
                 "faster in total). Lower it to 1 if you see 'out of memory'.")]:
            l_ = ttk.Label(r2, text=lab)
            l_.pack(side="left")
            ttk.Entry(r2, textvariable=var, width=w).pack(side="left", padx=(4, 14))
            Tooltip(l_, tip)
        b = ttk.Frame(f)
        b.pack(fill="x", pady=10)
        ttk.Button(b, text="Run tracking", command=self.run).pack(side="left")
        ttk.Button(b, text="Track whole video", command=lambda: self.run(whole=True)).pack(side="left", padx=(8, 0))
        ttk.Button(b, text="Track trial windows", command=self.track_trials).pack(side="left", padx=(8, 0))
        ttk.Button(b, text="Make results", command=self.make_results).pack(side="left", padx=(8, 0))
        self.est_lbl = ttk.Label(f, text="", foreground="#555")
        self.est_lbl.pack(anchor="w")
        self.after(500, self.update_estimate)
        ttk.Label(self, justify="left", foreground="#333", text=(
            "Run tracking: the clip set above.  Track whole video: everything.  Track trial windows: each feeding period, from tap - 5 min to close + 5 min\n"
            "(much less than the whole video; finished windows are skipped, so it can be stopped and restarted).  The feeder openings are found\n"
            "automatically first (about a minute per hour of video), and after a whole-video or trial-window run the experiment results are made:\n"
            "FINAL/runs/experiment_<video> - visits while open vs. hidden in a closed cup, per trial shares, time course, matching (shown in Results).\n"
            "Make results: redo them (e.g. after changing the chance) from all tracking runs of this video.\n"
            "Tracker rules: ants never vanish in the open field; new ants only at the nest; touching ants keep both IDs; first in, first out at the\n"
            "cups; an exit counts once the ant moves away; anything still for 5 minutes is dead for good.")).pack(anchor="w", padx=10)

    # -- feeder openings / experiment
    def schedule_dir(self, v: str | None = None) -> Path:
        return RUNS / f"schedule_{Path(v or self.app.video.get()).stem[:30].replace(' ', '_')}"

    def update_schedule_status(self):
        sd = self.schedule_dir()
        rows = read_csv(sd / "feeder_schedule.csv") if self.app.video.get() else []
        if not rows:
            txt = "Not searched yet for this video - happens automatically before tracking."
        else:
            n = {k: sum(r["feeder"] == k for r in rows) for k in ("feeder_left", "feeder_right")}
            miss = sum(r["source"] == "not found" for r in rows)
            txt = (f"{len(rows)} feeding periods found in this video: left opened {n['feeder_left']}, right {n['feeder_right']}"
                   + (f", {miss} not found (decided from ant visits later)" if miss else "") + ".")
        if self.sched_lbl.cget("text") != txt:
            self.sched_lbl.config(text=txt)

    def detect_steps(self, force: bool = False, v: str | None = None, zd: Path | None = None) -> list[list[str]] | None:
        v = v or self.app.video.get()
        zd = Path(zd or self.app.zones_dir.get() or DEFAULT_ZONES)
        if not (zd / "tracking_zones.json").exists():
            messagebox.showerror("Track", f"The zones folder {zd.name} has no tracking_zones.json (cups) - set the zones first.")
            return None
        sd = self.schedule_dir(v)
        if (sd / "feeder_schedule.csv").exists() and not force:
            return []
        return [["detect-feeders", "--", "--video", rel(v), "--tracking-zones", rel(zd / "tracking_zones.json"), "--output", rel(sd)]]

    def results_step(self, v: str | None = None, chance: str | None = None) -> list[str]:
        v = v or self.app.video.get()
        return ["experiment-results", "--", "--schedule", rel(self.schedule_dir(v) / "feeder_schedule.csv"), "--video", rel(v),
                "--chance-left", (chance if chance is not None else self.chance.get()).strip(), "--before-min", self.win_before.get(),
                "--after-min", self.win_after.get(), "--output", rel(self.experiment_dir(v)), "--auto-runs"]

    def experiment_dir(self, v: str | None = None) -> Path:
        return RUNS / f"experiment_{Path(v or self.app.video.get()).stem[:30].replace(' ', '_')}"

    def save_experiment(self):
        self.app.settings["experiment"] = dict(chance=self.chance.get(), before=self.win_before.get(), after=self.win_after.get(),
                                               parallel=self.parallel.get(), window_v2=True)
        self.app.settings["search"] = self.search.get()
        save_settings(self.app.settings)

    def find_openings(self):
        if not Path(self.app.video.get()).exists():
            return messagebox.showerror("Track", "Video not found.")
        steps = self.detect_steps(force=True)
        if steps:
            self.app.runner.run(steps, "Finding feeder openings in the video", on_done=self.update_schedule_status)

    def make_results(self):
        if not Path(self.app.video.get()).exists():
            return messagebox.showerror("Track", "Video not found.")
        if not runs_for_video(self.app.video.get(), "track") and not runs_for_video(self.app.video.get(), "survey"):
            return messagebox.showerror("Track", "No finished tracking runs of this video yet.")
        steps = self.detect_steps()
        if steps is None:
            return
        self.save_experiment()
        self.app.save()
        out = self.experiment_dir()
        self.app.runner.run(steps + [self.results_step()], f"Experiment results -> {out.name}",
                            on_done=lambda: self.app.show_results(out))

    def track_steps(self, v, s, d, out, extra, overlay=False, zd=None) -> list[str]:
        a, zd = self.app, Path(zd or self.app.zones_dir.get() or DEFAULT_ZONES)
        return ["track-ants", "--", "--video", rel(v), "--checkpoint", rel(a.ckpt.get()), "--output", rel(out),
                "--mask", rel(zd / "tray_mask.png"), "--zones", rel(zd / "nest_clearance.json"),
                "--areas", rel(zd / "areas.json"), "--tracking-zones", rel(zd / "tracking_zones.json"),
                "--start-seconds", f"{s:.1f}", "--duration-seconds", f"{d:.1f}", "--device", a.device.get(),
                "--search", self.search.get(), *(["--overlay"] if overlay else []), *extra]

    def trial_windows(self, extra, v: str | None = None, zd=None) -> tuple[list[list[str]], int]:
        v = v or self.app.video.get()
        info = vinfo(v)
        length = info["seconds"] if info else float("inf")
        before, after = float(self.win_before.get()) * 60, float(self.win_after.get()) * 60
        stem = Path(v).stem[:20].replace(" ", "_")
        steps, done = [], 0
        for r in read_csv(self.schedule_dir(v) / "feeder_schedule.csv"):
            o, c = float(r["open_s"]), float(r["close_s"])
            s0, s1 = max(0.0, o - 60 - before), min(length, c + after)
            if s1 <= s0:
                continue
            out = RUNS / f"exp_{stem}_trial{int(r['trial']):03d}"
            if (out / "counts.csv").exists():
                done += 1
                continue
            steps.append(self.track_steps(v, s0, s1 - s0, out, extra, zd=zd))
        return steps, done

    def track_trials(self):
        a = self.app
        v, zd = a.video.get(), Path(a.zones_dir.get() or DEFAULT_ZONES)
        if not Path(v).exists():
            return messagebox.showerror("Track", "Video not found.")
        if not Path(a.ckpt.get()).exists():
            return messagebox.showerror("Track", "Model checkpoint not found.")
        miss = zones_complete(zd)
        if miss:
            return messagebox.showerror("Track", f"Zones folder is missing: {', '.join(miss)}.")
        try:
            float(self.win_before.get()); float(self.win_after.get())
            par = max(1, min(3, int(float(self.parallel.get()))))
        except ValueError:
            return messagebox.showerror("Track", "Trial window minutes and 'windows at once' must be numbers.")
        extra = self.setting_args()
        if extra is None:
            return
        self.save_experiment()
        a.save()
        det = self.detect_steps()
        if det is None:
            return

        if par > 1 and "--batch" in extra:                 # two runs share the GPU: smaller batches keep both in memory
            i = extra.index("--batch") + 1                  # (batch 4 was as fast as 8 in the lab PC speed test)
            extra[i] = str(min(int(float(extra[i])), 4))

        def queue():
            self.update_schedule_status()
            if not (self.schedule_dir() / "feeder_schedule.csv").exists():
                return messagebox.showerror("Track", "Finding the feeder openings failed - see the log.")
            steps, done = self.trial_windows(extra)
            if not steps:
                return self.make_results()
            mins = sum(float(_arg(st, "--duration-seconds", 0)) for st in steps) / 60
            est = sum(estimate_step(a, st) or 0 for st in steps) / (1.0 + 0.6 * (min(par, 3, len(steps)) - 1))
            if not messagebox.askyesno("Track trial windows", f"{len(steps)} feeding periods to track ({mins:.0f} min of video, "
                                       f"{min(par, len(steps))} at once)"
                                       + (f", {done} already done" if done else "") +
                                       f".\n\nEstimated time: {fmt_dur(est)} {estimate_note(a)}.\n\n"
                                       "The experiment results are made at the end. Start?"):
                return
            out = self.experiment_dir()
            a.runner.run(steps + [self.results_step()], f"Tracking {len(steps)} trial windows -> {out.name}",
                         on_done=lambda: a.show_results(out), parallel=par)
        if det:
            a.runner.run(det, "Finding feeder openings in the video", on_done=queue)
        else:
            queue()

    def total_estimate(self, seconds: float, info: dict) -> float:
        tf = float(self.settings_vars["track-fps"].get() or 0)
        sw = float(self.settings_vars["sweep-seconds"].get() or 2)
        t = est_track(self.app, seconds, info["fps"], tf, sw, self.overlay.get(), self.search.get())
        if self.trace.get() != "none":
            step = max(1, round(info["fps"] / tf)) if tf > 0 else 1
            t += est_trace(self.app, seconds, info["fps"] / step, 1.0 if self.trace.get() == "4K" else 0.5)
        return t

    def update_estimate(self):
        """Keep the time estimate next to the Run buttons up to date."""
        try:
            info = vinfo(self.app.video.get())
            if info:
                try:
                    start, dur = parse_time(self.start.get()), float(self.dur.get()) * 60
                except ValueError:
                    start, dur = 0.0, 0.0
                dur = max(0.0, min(dur, info["seconds"] - start))
                extra = " incl. trace video" if self.trace.get() != "none" else ""
                txt = (f"Estimated time{extra}: this clip {fmt_dur(self.total_estimate(dur, info))}, whole video "
                       f"{fmt_dur(self.total_estimate(info['seconds'], info))}  {estimate_note(self.app)}")
            else:
                txt = "Choose a video to see time estimates."
        except (ValueError, ZeroDivisionError):
            txt = "Estimated time: check the settings (numbers only)."
        if self.est_lbl.cget("text") != txt:
            self.est_lbl.config(text=txt)
        try:
            self.update_schedule_status()
        except Exception:
            pass
        self.after(1500, self.update_estimate)

    def reset_settings(self):
        for arg, label, default, _ in TRACK_SETTINGS:
            if label is not None:
                self.settings_vars[arg].set(default)
        if self.video_fps:
            self.settings_vars["track-fps"].set(default_track_fps(self.video_fps))

    def video_changed(self, initial: bool = False):
        """Read the new video's frame rate and fill 'Track at' (still editable)."""
        v = self.app.video.get()
        info = video_details(v) if v and Path(v).exists() else None
        if info is None:
            self.video_fps = None
            self.info.config(text="")
            return
        same = initial and self.app.settings.get("track_settings_video") == v
        self.video_fps = info["fps"]
        if not same:            # keep values saved for this same video; a new video gets its own default
            self.settings_vars["track-fps"].set(default_track_fps(info["fps"]))
        tf = self.settings_vars["track-fps"].get().strip()
        try:
            n = max(1, round(info["fps"] / float(tf))) if float(tf) > 0 else 1
        except ValueError:
            n = 1
        which = "every frame" if n == 1 else f"every {n}{ {2: 'nd', 3: 'rd'}.get(n, 'th') } frame"
        self.info.config(text=f"Video: {info['fps']:g} fps, {info['width']}x{info['height']}, length {fmt_time(info['seconds'])}"
                              f"   ->   'Track at' = {tf} frames/s ({which}); you can change it below")

    def setting_args(self) -> list[str] | None:
        out = []
        for arg, label, default, _ in TRACK_SETTINGS:
            if label is None:
                continue
            txt = self.settings_vars[arg].get().strip()
            try:
                float(txt)
            except ValueError:
                messagebox.showerror("Track", f"'{label}' must be a number (got '{txt}').")
                return None
            out += [f"--{arg}", txt]
        self.app.settings["track_settings"] = {k: v.get() for k, v in self.settings_vars.items()}
        return out

    def run(self, whole: bool = False):
        a = self.app
        v, ck, zd = a.video.get(), a.ckpt.get(), Path(a.zones_dir.get() or DEFAULT_ZONES)
        if not Path(v).exists():
            return messagebox.showerror("Track", "Video not found.")
        extra = self.setting_args()
        if extra is None:
            return
        if not Path(ck).exists():
            return messagebox.showerror("Track", "Model checkpoint not found.")
        miss = zones_complete(zd)
        if miss:
            return messagebox.showerror("Track", f"Zones folder is missing: {', '.join(miss)}.\nSet and save zones in the Zones tab.")
        if whole:
            info = video_details(v)
            if info is None:
                return messagebox.showerror("Track", "Could not read the video's length.")
            s, d = 0.0, info["seconds"] + 1
            tf = float(self.settings_vars["track-fps"].get() or 0)
            note = (f"Track the whole video ({fmt_time(info['seconds'])}) in one run"
                    f"{f' at {tf:g} frames/s' if tf > 0 else ' (every frame)'}?\n\n"
                    f"Estimated time{' incl. trace video' if self.trace.get() != 'none' else ''}: "
                    f"{fmt_dur(self.total_estimate(info['seconds'], info))} {estimate_note(a)}.\n\n"
                    "Stop ends it early, but then the summary files (counts, feeder visits) are not written.")
            if self.overlay.get() or self.trace.get() != "none":
                note += "\n\nThe quick check video and trace video add a lot of time on a long run - consider turning them off."
            if not messagebox.askyesno("Track whole video", note):
                return
            default_name = f"track_{Path(v).stem[:20].replace(' ', '_')}_whole"
        else:
            try:
                s, d = parse_time(self.start.get()), float(self.dur.get()) * 60
            except ValueError as e:
                return messagebox.showerror("Track", str(e))
            default_name = f"track_{Path(v).stem[:20].replace(' ', '_')}_{fmt_time(s).replace(':', '-')}_{int(d // 60)}min"
        name = self.name.get().strip() or default_name
        out = RUNS / name
        if out.exists() and any(out.iterdir()) and not messagebox.askyesno("Track", f"{out.name} already exists. Overwrite?"):
            return
        a.save()
        det = self.detect_steps()
        if det is None:
            return
        self.save_experiment()
        steps = det + [self.track_steps(v, s, d, out, extra, overlay=self.overlay.get())]
        if self.trace.get() != "none":
            steps.append(["trace-video", "--", "--run", rel(out), "--scale", "1.0" if self.trace.get() == "4K" else "0.5"])
        show = out
        if whole:
            steps.append(self.results_step())
            show = self.experiment_dir()
        a.runner.run(steps, f"Tracking {'whole video' if whole else f'{fmt_time(s)} + {d / 60:g} min'} -> {name}",
                     on_done=lambda: (self.update_schedule_status(), a.show_results(show)))


# ------------------------------------------------------------------ Queue tab

JOBS = {"trial": "Feeding periods + results", "whole": "Whole video + results", "survey": "Survey (every 5 s)"}


class QueueTab(ttk.Frame):
    """A list of videos analysed one after another with one button (e.g. overnight or over a weekend)."""

    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        self.items: list[dict] = [dict(it) for it in app.settings.get("queue", [])]
        for it in self.items:                         # the app was closed while one was running
            if it.get("status") == "running":
                it["status"], it["note"] = "waiting", "interrupted - will run again"
        self.running = False
        f = ttk.Frame(self)
        f.pack(fill="both", expand=True, padx=10, pady=10)
        top = ttk.LabelFrame(f, text="Add videos (each keeps the zones folder, job and chance chosen here when it is added)")
        top.pack(fill="x")
        r1 = ttk.Frame(top)
        r1.pack(fill="x", padx=8, pady=4)
        self.new_job = tk.StringVar(value=JOBS["trial"])
        self.new_chance = tk.StringVar(value=app.settings.get("experiment", {}).get("chance", "80"))
        ttk.Label(r1, text="Job:").pack(side="left")
        ttk.Combobox(r1, textvariable=self.new_job, values=list(JOBS.values()), width=26, state="readonly").pack(side="left", padx=(4, 14))
        ttk.Label(r1, text="Chance LEFT opens (%):").pack(side="left")
        ttk.Entry(r1, textvariable=self.new_chance, width=14).pack(side="left", padx=(4, 14))
        ttk.Button(r1, text="Add videos...", command=self.add_files).pack(side="left")
        ttk.Button(r1, text="Add the current video", command=lambda: self.add([self.app.video.get()])).pack(side="left", padx=6)
        PathField(top, "Zones folder", app.zones_dir, kind="dir").pack(fill="x", padx=8, pady=(0, 6))

        cols = ["n", "video", "job", "zones", "chance", "estimate", "status"]
        tf = ttk.Frame(f)
        tf.pack(fill="both", expand=True, pady=8)
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=14, selectmode="extended")
        for c, w, lab in zip(cols, [40, 300, 190, 160, 90, 110, 330],
                             ["#", "Video", "Job", "Zones folder", "Chance L", "Est. time", "Status"]):
            self.tree.heading(c, text=lab)
            self.tree.column(c, width=w, stretch=c in ("video", "status"))
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        for tag, col in (("done", "#e8f6e8"), ("failed", "#fbe3e3"), ("running", "#e6f0fb"), ("stopped", "#fbeee6")):
            self.tree.tag_configure(tag, background=col)
        b = ttk.Frame(f)
        b.pack(fill="x")
        for text, cmd in [("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1)), ("Remove", self.remove),
                          ("Run again (set to waiting)", self.reset), ("Clear finished", self.clear_done),
                          ("Show results", self.show_selected)]:
            ttk.Button(b, text=text, command=cmd).pack(side="left", padx=(0, 6))
        c = ttk.Frame(f)
        c.pack(fill="x", pady=(12, 0))
        self.autostart = tk.BooleanVar(value=self.startup_file().exists() if self.startup_file() else False)
        ab = ttk.Checkbutton(f, text="After a restart, open the app by itself and continue the queue (Windows)",
                             variable=self.autostart, command=self.set_autostart)
        ab.pack(anchor="w", pady=(8, 0))
        Tooltip(ab, "Puts a small starter in your Windows Startup folder. After a restart and sign-in, the app opens and an "
                    "unfinished queue continues after a 60-second countdown (press Stop queue to cancel). Windows still needs "
                    "someone to sign in after a restart unless it signs in automatically.")
        ttk.Button(c, text="Start queue", command=self.start).pack(side="left")
        ttk.Button(c, text="Stop queue", command=self.stop).pack(side="left", padx=6)
        self.total = ttk.Label(c, text="", foreground="#555")
        self.total.pack(side="left", padx=12)
        ttk.Label(f, justify="left", foreground="#333", text=(
            "The queue runs the videos from top to bottom, one after another, with the settings of the Track ants tab (tracking settings,\n"
            "tray search, trial windows, windows at once). 'Track at' is set for each video to half its own frame rate. Feeder openings\n"
            "are found first where needed. A failed video is marked and the queue goes on with the next one. The queue is saved: after\n"
            "closing the app it is still here (an interrupted video runs again). Leave the computer on and awake while it runs.")
        ).pack(anchor="w", pady=(10, 0))
        self.refresh()
        if app.settings.get("queue_running") and any(it["status"] == "waiting" for it in self.items):
            self._countdown = 60
            self.app.after(1500, self.resume_countdown)

    # -- restart handling
    def startup_file(self) -> Path | None:
        if sys.platform != "win32" or not os.environ.get("APPDATA"):
            return None
        return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "AntTracker-continue-queue.bat"

    def set_autostart(self):
        f = self.startup_file()
        if f is None:
            self.autostart.set(False)
            return messagebox.showinfo("Queue", "This works on Windows only.")
        try:
            if self.autostart.get():
                f.write_text(f'@echo off\r\ncd /d "{REPO}"\r\nstart "" "{REPO / "Ant Tracker.bat"}"\r\n')
            elif f.exists():
                f.unlink()
        except OSError as e:
            messagebox.showerror("Queue", f"Could not change the Startup folder: {e}")

    def resume_countdown(self):
        if self.running or self.app.runner.busy or not self.app.settings.get("queue_running"):
            return
        if self._countdown <= 0:
            self.app.log("Continuing the queue after a restart.\n")
            return self.start()
        try:
            self.app.nb.select(self)
        except Exception:
            pass
        self.app.set_status(f"The queue was interrupted - it continues in {self._countdown} s (press Stop queue to cancel)", running=False)
        self._countdown -= 1
        self.app.after(1000, self.resume_countdown)

    # -- list handling
    def save(self):
        self.app.settings["queue"] = self.items
        save_settings(self.app.settings)

    def add_files(self):
        paths = filedialog.askopenfilenames(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        self.add(list(paths))

    def add(self, paths):
        zd = Path(self.app.zones_dir.get() or DEFAULT_ZONES)
        miss = zones_complete(zd)
        job = next(k for k, v in JOBS.items() if v == self.new_job.get())
        if miss and job != "survey":
            return messagebox.showerror("Queue", f"The zones folder {zd.name} is missing: {', '.join(miss)}.\nSet the zones first.")
        added = 0
        for v in paths:
            if not v or not Path(v).exists():
                continue
            self.items.append(dict(video=str(Path(v).resolve()), zones=str(zd.resolve()), job=job, chance=self.new_chance.get().strip(),
                                   status="waiting", note=""))
            added += 1
        if not added:
            messagebox.showerror("Queue", "No video found to add.")
        self.save()
        self.refresh()

    def selected(self) -> list[int]:
        return sorted(int(i) for i in self.tree.selection())

    def move(self, d):
        sel = self.selected()
        for i in (sel if d < 0 else reversed(sel)):
            j = i + d
            if 0 <= j < len(self.items) and self.items[i]["status"] != "running" and self.items[j]["status"] != "running":
                self.items[i], self.items[j] = self.items[j], self.items[i]
        self.save()
        self.refresh([i + d for i in sel])

    def remove(self):
        for i in reversed(self.selected()):
            if self.items[i]["status"] != "running":
                self.items.pop(i)
        self.save()
        self.refresh()

    def reset(self):
        for i in self.selected():
            if self.items[i]["status"] != "running":
                self.items[i].update(status="waiting", note="")
        self.save()
        self.refresh()

    def clear_done(self):
        self.items = [it for it in self.items if it["status"] != "done"]
        self.save()
        self.refresh()

    def show_selected(self):
        sel = self.selected()
        if sel:
            it = self.items[sel[0]]
            out = (self.app.track.experiment_dir(it["video"]) if it["job"] != "survey"
                   else RUNS / f"survey_{Path(it['video']).stem[:20].replace(' ', '_')}_5s")
            if out.exists():
                self.app.show_results(out)
            else:
                messagebox.showinfo("Queue", "No results for this video yet.")

    def estimate(self, it) -> float | None:
        info = vinfo(it["video"])
        if not info:
            return None
        if it["job"] == "survey":
            return est_survey(self.app, info["seconds"], 5.0)
        tt = self.app.track
        try:
            tf = float(default_track_fps(info["fps"]))
            sw = float(tt.settings_vars["sweep-seconds"].get() or 2)
        except ValueError:
            return None
        detect = 0.0 if (tt.schedule_dir(it["video"]) / "feeder_schedule.csv").exists() else 30 + 60 * info["seconds"] / 3600
        whole = est_track(self.app, info["seconds"], info["fps"], tf, sw, False, tt.search.get())
        if it["job"] == "whole":
            return detect + whole + 60
        try:
            share = (float(tt.win_before.get()) + 1 + 10 + float(tt.win_after.get())) / 30
            par = max(1, min(3, int(float(tt.parallel.get()))))
        except ValueError:
            share, par = 16 / 30, 1
        return detect + whole * min(share, 1.0) / (1.0 + 0.6 * (par - 1)) + 60

    def refresh(self, select=None):
        t = self.tree
        t.delete(*t.get_children())
        total = 0.0
        for i, it in enumerate(self.items):
            est = self.estimate(it) if it["status"] in ("waiting", "running") else None
            if est and it["status"] == "waiting":
                total += est
            status = it["status"] + (f" - {it['note']}" if it.get("note") else "")
            t.insert("", "end", iid=str(i), tags=(it["status"],),
                     values=[i + 1, Path(it["video"]).name, JOBS.get(it["job"], it["job"]), Path(it["zones"]).name,
                             it.get("chance", ""), fmt_dur(est) if est else "", status])
        for i in select or []:
            if 0 <= i < len(self.items):
                t.selection_add(str(i))
        waiting = sum(it["status"] == "waiting" for it in self.items)
        self.total.config(text=(f"{waiting} waiting, about {fmt_dur(total).lstrip('~')} in total {estimate_note(self.app)}" if waiting
                                else "Nothing waiting.") + ("   - RUNNING" if self.running else ""))

    # -- running
    def start(self):
        if self.app.runner.busy:
            return messagebox.showwarning("Queue", "A job is already running. Wait for it or stop it first.")
        if not any(it["status"] == "waiting" for it in self.items):
            return messagebox.showinfo("Queue", "Nothing waiting in the queue.")
        if self.app.track.setting_args() is None:
            return
        self.running = True
        self.app.settings["queue_running"] = True
        save_settings(self.app.settings)
        keep_awake("queue", True)
        self.next_item()

    def stop(self):
        self.app.settings["queue_running"] = False
        save_settings(self.app.settings)
        self._countdown = -1
        if not self.running:
            self.app.set_status("Queue stopped", running=False)
            return
        keep_awake("queue", False)
        self.running = False
        self.app.runner.stop()
        self.refresh()

    def finish(self, it, status, note=""):
        it.update(status=status, note=note, finished=time.strftime("%Y-%m-%d %H:%M"))
        self.save()
        self.refresh()
        if self.running:
            self.app.after(1000, self.next_item)

    def next_item(self):
        if not self.running:
            return
        it = next((x for x in self.items if x["status"] == "waiting"), None)
        if it is None:
            self.running = False
            self.app.settings["queue_running"] = False
            save_settings(self.app.settings)
            keep_awake("queue", False)
            self.refresh()
            self.app.set_status("Queue finished", running=False)
            return
        n = self.items.index(it) + 1
        it.update(status="running", note=time.strftime("started %H:%M"))
        self.save()
        self.refresh()
        v, zd = it["video"], Path(it["zones"])
        tt = self.app.track
        title = f"Queue {n}/{len(self.items)}: {Path(v).name}"
        fail = lambda: self.finish(it, "stopped" if not self.running else "failed", "see the log of the run" if self.running else "")  # noqa: E731
        if not Path(v).exists():
            return self.finish(it, "failed", "video not found")
        info = vinfo(v)
        extra = tt.setting_args()
        if extra is None or info is None:
            return self.finish(it, "failed", "settings or video could not be read")
        if "--track-fps" in extra:                       # each video at half its own frame rate
            extra[extra.index("--track-fps") + 1] = default_track_fps(info["fps"])
        if it["job"] == "survey":
            out = RUNS / f"survey_{Path(v).stem[:20].replace(' ', '_')}_5s"
            steps = [["survey-video", "--", "--video", rel(v), "--checkpoint", rel(self.app.ckpt.get()), "--output", rel(out),
                      "--mask", rel(zd / "tray_mask.png"), "--zones", rel(zd / "nest_clearance.json"), "--areas", rel(zd / "areas.json"),
                      "--step-seconds", "5", "--device", self.app.device.get(), "--start-hour", "0"],
                     ["analyze-survey", "--", "--survey", rel(out)]]
            return self.app.runner.run(steps, title, on_done=lambda: self.finish(it, "done"), on_fail=fail)
        det = tt.detect_steps(v=v, zd=zd)
        if det is None:
            return self.finish(it, "failed", "zones folder has no cups")
        if it["job"] == "whole":
            out = RUNS / f"track_{Path(v).stem[:20].replace(' ', '_')}_whole"
            steps = det + ([] if (out / "counts.csv").exists() else
                           [tt.track_steps(v, 0.0, info["seconds"] + 1, out, extra, zd=zd)]) + [tt.results_step(v, it.get("chance"))]
            return self.app.runner.run(steps, title, on_done=lambda: self.finish(it, "done"), on_fail=fail)
        try:
            par = max(1, min(3, int(float(tt.parallel.get()))))
        except ValueError:
            par = 1
        if par > 1 and "--batch" in extra:
            i = extra.index("--batch") + 1
            extra[i] = str(min(int(float(extra[i])), 4))

        def windows():
            if not (tt.schedule_dir(v) / "feeder_schedule.csv").exists():
                return self.finish(it, "failed", "feeder openings could not be found")
            steps, _ = tt.trial_windows(extra, v=v, zd=zd)
            self.app.runner.run(steps + [tt.results_step(v, it.get("chance"))], title + " - feeding periods",
                                on_done=lambda: self.finish(it, "done"), on_fail=fail, parallel=par)
        if det:
            self.app.runner.run(det, title + " - finding feeder openings", on_done=windows, on_fail=fail)
        else:
            windows()


# ------------------------------------------------------------------ Survey tab

class SurveyTab(ttk.Frame):
    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        f = ttk.Frame(self)
        f.pack(fill="x", padx=10, pady=10)
        PathField(f, "Video", app.video, filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")]).pack(fill="x", pady=2)
        PathField(f, "Model", app.ckpt, filetypes=[("Checkpoints", "*.pt"), ("All", "*.*")]).pack(fill="x", pady=2)
        PathField(f, "Zones folder", app.zones_dir, kind="dir").pack(fill="x", pady=2)
        g = ttk.Frame(f)
        g.pack(fill="x", pady=8)
        self.h0, self.h1, self.step, self.name = tk.StringVar(value="0"), tk.StringVar(value=""), tk.StringVar(value="5"), tk.StringVar(value="")
        for i, (lab, var, w) in enumerate([("From hour", self.h0, 6), ("To hour (blank = end)", self.h1, 6),
                                           ("One frame every (s)", self.step, 6), ("Run name (optional)", self.name, 24)]):
            ttk.Label(g, text=lab).grid(row=0, column=2 * i, sticky="w", padx=(0, 4))
            ttk.Entry(g, textvariable=var, width=w).grid(row=0, column=2 * i + 1, sticky="w", padx=(0, 14))
        b = ttk.Frame(f)
        b.pack(fill="x", pady=10)
        ttk.Button(b, text="Run survey + analysis", command=self.run).pack(side="left")
        device_picker(b, app).pack(side="left", padx=(12, 0))
        self.est_lbl = ttk.Label(b, foreground="#555", text="")
        self.est_lbl.pack(side="left", padx=12)
        ttk.Label(f, foreground="#555", text="Finished hours are kept, so a stopped survey can be restarted.").pack(anchor="w")
        self.after(700, self.update_estimate)
        ttk.Label(self, justify="left", foreground="#333", text=(
            "The survey counts ants (no IDs) on frames spaced through the whole recording, then the analysis makes:\n"
            "hourly counts (moving / stationary / permanent), feeder occupancy, heatmaps of where ants go and rest,\n"
            "and a list of objects that never move. The analysis needs: pip install pandas matplotlib")).pack(anchor="w", padx=10)

    def update_estimate(self):
        txt = "Choose a video to see a time estimate."
        info = vinfo(self.app.video.get())
        if info:
            try:
                h0 = float(self.h0.get() or 0)
                end = min(info["seconds"], float(self.h1.get()) * 3600) if self.h1.get().strip() else info["seconds"]
                step = float(self.step.get())
                secs = max(end - h0 * 3600, 0)
                t = est_survey(self.app, secs, step)
                txt = (f"Estimated time incl. analysis: {fmt_dur(t)} for {secs / 3600:.1f} h of video "
                       f"({t / max(secs, 1):.2f}x the video length)  {estimate_note(self.app)}")
            except (ValueError, ZeroDivisionError):
                txt = "Estimated time: hours and step must be numbers."
        if self.est_lbl.cget("text") != txt:
            self.est_lbl.config(text=txt)
        self.after(1500, self.update_estimate)

    def run(self):
        a = self.app
        v, ck, zd = a.video.get(), a.ckpt.get(), Path(a.zones_dir.get() or DEFAULT_ZONES)
        if not Path(v).exists() or not Path(ck).exists():
            return messagebox.showerror("Survey", "Check the video and model paths.")
        miss = [m for m in zones_complete(zd) if m != "tracking_zones.json"]
        if miss:
            return messagebox.showerror("Survey", f"Zones folder is missing: {', '.join(miss)}.")
        try:
            h0 = int(float(self.h0.get() or 0))
            h1 = int(float(self.h1.get())) if self.h1.get().strip() else None
            step = float(self.step.get())
        except ValueError:
            return messagebox.showerror("Survey", "Hours and step must be numbers.")
        name = self.name.get().strip() or f"survey_{Path(v).stem[:20].replace(' ', '_')}_{step:g}s"
        out = RUNS / name
        a.save()
        steps = [["survey-video", "--", "--video", rel(v), "--checkpoint", rel(ck), "--output", rel(out),
                  "--mask", rel(zd / "tray_mask.png"), "--zones", rel(zd / "nest_clearance.json"), "--areas", rel(zd / "areas.json"),
                  "--step-seconds", str(step), "--device", a.device.get(), "--start-hour", str(h0), *(["--end-hour", str(h1)] if h1 is not None else [])],
                 ["analyze-survey", "--", "--survey", rel(out)]]
        a.runner.run(steps, f"Survey hours {h0}-{h1 if h1 is not None else 'end'}, every {step:g}s -> {name}",
                     on_done=lambda: a.show_results(out))


# ------------------------------------------------------------------ experiment helpers

def video_start_text(video: str) -> str:
    m = re.search(r"(\d{4})[-_.](\d{2})[-_.](\d{2})[ T_]+(\d{2})[-_.:](\d{2})[-_.:](\d{2})", Path(video).stem)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}" if m else ""


def runs_for_video(video: str, kind: str) -> list[Path]:
    """Finished tracking ('track') or analysed survey ('survey') runs made from this video (matched by file name)."""
    name, out = Path(video).name, []
    for d in sorted(RUNS.glob("*")):
        man = d / ("track_manifest.json" if kind == "track" else "survey_manifest.json")
        done = d / ("counts.csv" if kind == "track" else "analysis/per_frame.csv")
        if not (man.exists() and done.exists()):
            continue
        try:
            if Path(json.loads(man.read_text()).get("video", "")).name == name:
                out.append(d)
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ Results tab

class ResultsTab(ttk.Frame):
    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        left = ttk.Frame(self)
        left.pack(side="left", fill="y", padx=8, pady=8)
        ttk.Label(left, text="Runs", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.lb = tk.Listbox(left, width=34, height=28, exportselection=False)
        self.lb.pack(fill="y", expand=True)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.select())
        ttk.Button(left, text="Refresh", command=self.refresh).pack(fill="x", pady=2)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.title = ttk.Label(right, text="", font=("TkDefaultFont", 12, "bold"))
        self.title.pack(anchor="w")
        self.summary = tk.Text(right, height=7, wrap="word", relief="flat", background="#f6f6f6", font=("TkDefaultFont", 11))
        self.summary.pack(fill="x", pady=4)
        self.btns = ttk.Frame(right)
        self.btns.pack(fill="x", pady=4)
        self.chartf = ttk.Frame(right)                 # chart / graph area; graphs taller than it scroll
        self.chart = tk.Canvas(self.chartf, bg="white", height=330, highlightthickness=1, highlightbackground="#ccc")
        self.chart_sb = ttk.Scrollbar(self.chartf, orient="vertical", command=self.chart.yview)
        self.chart.configure(yscrollcommand=self.chart_sb.set)
        self.chart_sb.pack(side="right", fill="y")
        self.chart.pack(side="left", fill="both", expand=True)
        self.chartf.pack(fill="both", expand=True, pady=4)
        self.chart.bind("<Configure>", lambda e: self.redraw())
        self.chart.bind("<MouseWheel>", lambda e: self.chart.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units"))
        self.chart.bind("<Button-4>", lambda e: self.chart.yview_scroll(-1, "units"))
        self.chart.bind("<Button-5>", lambda e: self.chart.yview_scroll(1, "units"))
        self._shown_image: Path | None = None
        self.tablef = ttk.Frame(right)                 # tables (experiment results), shown instead of the chart
        self.table = ttk.Treeview(self.tablef, show="headings")
        ys = ttk.Scrollbar(self.tablef, orient="vertical", command=self.table.yview)
        xs = ttk.Scrollbar(self.tablef, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.tablef.rowconfigure(0, weight=1)
        self.tablef.columnconfigure(0, weight=1)
        self.table_title = ttk.Label(right, text="", font=("TkDefaultFont", 10, "bold"))
        self.runs: list[Path] = []
        self.current: Path | None = None
        self.series = None
        self.image_paths: list[Path] = []
        self.refresh()

    def refresh(self):
        found = [p for p in RUNS.glob("*") if p.is_dir() and ((p / "tracks.csv").exists() or (p / "survey_manifest.json").exists()
                                                               or (p / "experiment_summary.json").exists())]

        def order(p: Path):
            # experiments first (newest first), then tracking runs per video in time order (1st feeding period, 2nd, ...),
            # then surveys
            if (p / "experiment_summary.json").exists():
                return (0, -p.stat().st_mtime, "", 0.0)
            if (p / "tracks.csv").exists():
                try:
                    man = json.loads((p / "track_manifest.json").read_text())
                    return (1, 0, Path(man.get("video", "")).name, float(man.get("start_seconds", 0)))
                except Exception:
                    return (1, 0, "~", 0.0)
            return (2, -p.stat().st_mtime, "", 0.0)
        self.runs = sorted(found, key=order)
        self.lb.delete(0, "end")
        for p in self.runs:
            if (p / "experiment_summary.json").exists():
                self.lb.insert("end", f"EXPERIMENT  {p.name}")
            elif (p / "tracks.csv").exists():
                o = order(p)
                self.lb.insert("end", f"track  {fmt_time(o[3])}  {p.name}")
            else:
                self.lb.insert("end", f"survey  {p.name}")

    def show(self, path: Path):
        self.refresh()
        for i, p in enumerate(self.runs):
            if p.resolve() == Path(path).resolve():
                self.lb.selection_clear(0, "end")
                self.lb.selection_set(i)
                self.lb.see(i)
                self.select()

    def button(self, text, cmd):
        ttk.Button(self.btns, text=text, command=cmd).pack(side="left", padx=(0, 6))

    def select(self):
        sel = self.lb.curselection()
        if not sel:
            return
        p = self.runs[sel[0]]
        self.current = p
        for w in self.btns.winfo_children():
            w.destroy()
        self.summary.delete("1.0", "end")
        self.series = None
        self.image_paths = []
        self._shown_image = None
        self.chart.delete("all")
        self.title.config(text=p.name)
        self._canvas_mode(False)
        if not (p / "experiment_summary.json").exists():
            self.button("Open folder", lambda: open_path(p))
        if (p / "tracks.csv").exists():
            self.show_track(p)
        elif (p / "experiment_summary.json").exists():
            self.show_experiment(p)
        else:
            self.show_survey(p)
        self.draw_chart()

    # -- tracking run
    def show_track(self, p: Path):
        man = json.loads((p / "track_manifest.json").read_text()) if (p / "track_manifest.json").exists() else {}
        counts = read_csv(p / "counts.csv")
        ev = read_csv(p / "feeder_events.csv")
        visits = [v for v in read_csv(p / "feeder_visits.csv") if v.get("exit_sec")]
        lines = []
        if man:
            lines.append(f"Video {Path(man.get('video', '')).name}, from {fmt_time(float(man.get('start_seconds', 0)))} "
                         f"for {float(man.get('duration_seconds', 0)) / 60:g} min.")
        if counts:
            tray = [int(r["ants_on_tray"]) for r in counts]
            dead = [int(r.get("dead", 0)) for r in counts]
            lines.append(f"Ants on the tray: mean {np.mean(tray):.1f}, min {min(tray)}, max {max(tray)}.   Dead at the end: {dead[-1]}.")
            feeders = [k[3:] for k in counts[0] if k.startswith("in_feeder")]
            sched = RUNS / f"schedule_{Path(man.get('video', '')).stem[:30].replace(' ', '_')}" / "feeder_schedule.csv"
            periods = [(r["feeder"], float(r["open_s"]), float(r["close_s"])) for r in read_csv(sched)] if sched.exists() else []
            if periods:
                vis_all = [v for v in read_csv(p / "feeder_visits.csv") if v.get("enter_sec")]
                is_open = lambda v: any(f_ == v["feeder"] and o_ - 5 <= float(v["enter_sec"]) < c_ for f_, o_, c_ in periods)  # noqa: E731
                lines.append("Feeder visits while the feeder was OPEN (openings found in the video): " + ", ".join(
                    f"{fid.replace('feeder_', '')} {sum(v['feeder'] == fid and is_open(v) for v in vis_all)}" for fid in feeders)
                    + ".   Hidden at a closed cup (not visits): " + ", ".join(
                    f"{fid.replace('feeder_', '')} {sum(v['feeder'] == fid and not is_open(v) for v in vis_all)}" for fid in feeders) + ".")
            for fid in feeders:
                n_in = sum(e["feeder"] == fid and e["event"] == "in" for e in ev)
                n_out = sum(e["feeder"] == fid and e["event"] == "out" for e in ev)
                durs = [float(v["duration_sec"]) for v in visits if v["feeder"] == fid]
                med = f", median visit {np.median(durs):.0f} s" if durs else ""
                lines.append(f"{fid.replace('_', ' ').capitalize()}: {n_in} in, {n_out} out, {len(durs)} complete visits{med}.")
            t = [float(r["t_sec"]) for r in counts]
            self.series = dict(t=t, lines=[("ants on tray", tray, "#2a6fdb")] +
                               [(f"inside {fid.replace('feeder_', '')} cup", [int(r[f'in_{fid}']) for r in counts], c)
                                for fid, c in zip(feeders, ["#d1495b", "#00798c"])] + [("dead", dead, "#555555")])
        else:
            lines.append("No counts.csv yet (run may still be going or was stopped).")
        self.summary.insert("1.0", "\n".join(lines))
        for name, label in [("trace_4k.mp4", "Play trace video (4K)"), ("trace.mp4", "Play trace video"), ("overlay.mp4", "Play quick video")]:
            if (p / name).exists():
                self.button(label, lambda n=name: open_path(p / n))
        self.button("Make trace video (1080p)", lambda: self.app.runner.run(
            [["trace-video", "--", "--run", rel(p), "--scale", "0.5"]], f"Trace video for {p.name}", on_done=lambda: self.show(p)))
        self.button("Make trace video (4K)", lambda: self.app.runner.run(
            [["trace-video", "--", "--run", rel(p), "--scale", "1.0"]], f"4K trace video for {p.name}", on_done=lambda: self.show(p)))
        if (p / "feeder_visits.csv").exists():
            self.button("Feeder visits table", lambda: open_path(p / "feeder_visits.csv"))

    # -- experiment results
    def show_experiment(self, p: Path):
        txt = (p / "report.txt").read_text() if (p / "report.txt").exists() else ""
        self.summary.insert("1.0", txt)
        graphs = [("feeding_periods.png", "Feeding periods"), ("visits_timeline.png", "All visits (time line)"),
                  ("visits_by_period.png", "Visits per feeding period"), ("peri_opening.png", "Ants around the opening"),
                  ("trial_shares.png", "Share at left before opening"), ("matching.png", "Matching")]
        self.image_paths = [p / n for n, _ in graphs if (p / n).exists()]
        for n, label in graphs:
            if (p / n).exists():
                self.button(label, lambda ip=p / n: self.show_image(ip))
        self.button("Open folder (tables as CSV)", lambda: open_path(p))
        if self.image_paths:
            self.after(50, lambda: self.show_image(self.image_paths[0]))

    def _canvas_mode(self, table: bool):
        if table:
            self.chartf.pack_forget()
            self.table_title.pack(anchor="w")
            self.tablef.pack(fill="both", expand=True, pady=4)
        else:
            self.table_title.pack_forget()
            self.tablef.pack_forget()
            self.chartf.pack(fill="both", expand=True, pady=4)

    def show_table(self, csv_path: Path, title: str, feeder: str | None = None):
        rows = read_csv(csv_path)
        if feeder:
            rows = [r for r in rows if r.get("feeder") == feeder]
        self.series = None
        self._canvas_mode(True)
        self.table_title.config(text=f"{title}  ({len(rows)} rows; the same table is {csv_path.name} in the folder)")
        t = self.table
        t.delete(*t.get_children())
        cols = list(rows[0].keys()) if rows else ["(no rows)"]
        hide = {"enter_sec", "exit_sec", "trial", "run"} if "counted" in cols else set()
        cols = [c for c in cols if c not in hide]
        t["columns"] = cols
        for c in cols:
            t.heading(c, text=c.replace("_", " "))
            t.column(c, width=max(70, min(260, 9 * max([len(c)] + [len(str(r.get(c, ""))) for r in rows[:200]]))), stretch=False)
        t.tag_configure("open", background="#e8f6e8")
        t.tag_configure("closed", background="#fbeee6")
        t.tag_configure("band", background="#f2f2f2")
        for i, r in enumerate(rows):
            tag = ("open",) if r.get("counted", "").startswith("visit") else ("closed",) if r.get("counted") else \
                  (("band",) if i % 2 else ())
            t.insert("", "end", values=[r.get(c, "") for c in cols], tags=tag)

    # -- survey run
    def show_survey(self, p: Path):
        an = p / "analysis"
        if (an / "summary.json").exists():
            s = json.loads((an / "summary.json").read_text())
            mb = s.get("mean_by_state", {})
            self.summary.insert("1.0", (
                f"{len(s.get('hours', []))} hours, {s.get('sampled_frames', 0):,} frames (every {s.get('step_seconds')} s), "
                f"{s.get('detections', 0):,} detections.\n"
                f"Ants per frame: {mb.get('moving', 0)} moving, {mb.get('stationary', 0)} stationary, {mb.get('permanent', 0)} permanent.\n"
                f"Feeder episodes: {s.get('feeder_episodes')}.  Objects that never move: {s.get('permanent_objects')}."))
            self.image_paths = [an / n for n in ("hourly_counts.png", "feeder_occupancy.png", "heatmap_moving.png", "heatmap_stationary.png")
                                if (an / n).exists()]
            for ip in self.image_paths:
                self.button(ip.stem.replace("_", " "), lambda ip=ip: self.show_image(ip))
            if self.image_paths:
                self.after(50, lambda: self.show_image(self.image_paths[0]))
        else:
            done = len(list(p.glob("hour_*.csv")))
            self.summary.insert("1.0", f"{done} hours surveyed so far. No analysis yet: run 'Analyse again' (needs pandas + matplotlib).")
        self.button("Analyse again", lambda: self.app.runner.run([["analyze-survey", "--", "--survey", rel(p)]],
                                                                 f"Analysis of {p.name}", on_done=lambda: self.show(p)))

    def redraw(self):
        if self.series is None and self._shown_image is not None:
            self.show_image(self._shown_image)
        else:
            self.draw_chart()

    def show_image(self, ip: Path):
        """A graph, fitted to the width of the area; a tall one scrolls (mouse wheel)."""
        self._canvas_mode(False)
        self.series = None
        self._shown_image = ip
        c = self.chart
        c.delete("all")
        w = max(c.winfo_width() - 4, 300)
        im = Image.open(ip)
        if im.width > w:
            im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
        self._img = ImageTk.PhotoImage(im)
        c.create_image(w // 2, 0, image=self._img, anchor="n")
        c.configure(scrollregion=(0, 0, w, im.height))
        c.yview_moveto(0)

    def draw_chart(self):
        c = self.chart
        if self.series is not None:
            self._shown_image = None
            c.configure(scrollregion=(0, 0, c.winfo_width(), c.winfo_height()))
        if self.series is None:
            if not self.image_paths:
                c.delete("all")
            return
        c.delete("all")
        w, h = max(c.winfo_width(), 300), max(c.winfo_height(), 200)
        L, R, T, B = 50, 140, 20, 35
        t = self.series["t"]
        if len(t) < 2:
            return
        ymax = max(max(v) for _, v, _ in self.series["lines"]) or 1
        ymax = int(np.ceil(ymax * 1.1))
        X = lambda x: L + (x - t[0]) / (t[-1] - t[0]) * (w - L - R)  # noqa: E731
        Y = lambda y: h - B - y / ymax * (h - T - B)  # noqa: E731
        c.create_line(L, h - B, w - R, h - B, fill="#999")
        c.create_line(L, T, L, h - B, fill="#999")
        for k in range(0, ymax + 1, max(1, ymax // 6)):
            c.create_line(L - 4, Y(k), w - R, Y(k), fill="#eee")
            c.create_text(L - 8, Y(k), text=str(k), anchor="e", fill="#555")
        span = t[-1] - t[0]
        step = next(s for s in (10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 14400) if span / s <= 8)
        x0 = t[0] - t[0] % step + step
        while x0 <= t[-1]:
            c.create_text(X(x0), h - B + 12, text=fmt_time(x0), fill="#555")
            x0 += step
        for i, (label, ys, col) in enumerate(self.series["lines"]):
            pts = [v for x, y in zip(t, ys) for v in (X(x), Y(y))]
            c.create_line(*pts, fill=col, width=2)
            c.create_line(w - R + 10, T + 18 * i + 6, w - R + 30, T + 18 * i + 6, fill=col, width=3)
            c.create_text(w - R + 36, T + 18 * i + 6, text=label, anchor="w", fill="#333")


# ------------------------------------------------------------------ main window

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Ant tracking - Taka Lab")
        self.geometry("1400x900")
        s = load_settings()
        self.settings = s
        guess_video = next(iter(sorted(REPO.parent.glob("*.mp4"))), None)
        self.video = tk.StringVar(value=s.get("video") or (str(guess_video) if guess_video else ""))
        self.ckpt = tk.StringVar(value=s.get("ckpt") or str(DEFAULT_CKPT))
        self.zones_dir = tk.StringVar(value=s.get("zones_dir") or str(DEFAULT_ZONES))
        self.device = tk.StringVar(value=s.get("device") if s.get("device") in DEVICE_CHOICES else "auto")
        self.runner = Runner(self)
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.zones = ZonesTab(self.nb, self)
        self.track = TrackTab(self.nb, self)
        self.queue = QueueTab(self.nb, self)
        self.survey = SurveyTab(self.nb, self)
        self.results = ResultsTab(self.nb, self)
        for tab, name in [(self.zones, "1  Zones"), (self.track, "2  Track ants"), (self.queue, "3  Queue"),
                          (self.survey, "4  Whole-video survey"), (self.results, "5  Results")]:
            self.nb.add(tab, text=name)
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", side="bottom")
        bar = ttk.Frame(bottom)
        bar.pack(fill="x", padx=8, pady=4)
        self.status = ttk.Label(bar, text="Ready", width=60)
        self.status.pack(side="left")
        self.pb = ttk.Progressbar(bar, length=400, mode="determinate")
        self.pb.pack(side="left", padx=8)
        ttk.Button(bar, text="Stop", command=self.runner.stop).pack(side="left")
        ttk.Button(bar, text="Show/hide log", command=self.toggle_log).pack(side="right")
        self.logbox = tk.Text(bottom, height=10, wrap="none", font=("Courier", 10), background="#111", foreground="#ddd")
        self.log_visible = True
        self.logbox.pack(fill="x", padx=8, pady=(0, 6))
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        if Path(self.zones_dir.get()).exists() and self.video.get() and Path(self.video.get()).exists():
            self.after(300, self.zones.load_existing)

    def save(self):
        self.settings.update(video=self.video.get(), ckpt=self.ckpt.get(), zones_dir=self.zones_dir.get(), device=self.device.get())
        if hasattr(self, "track"):
            self.settings["track_settings"] = {k: v.get() for k, v in self.track.settings_vars.items()}
            self.settings["track_settings_video"] = self.video.get()
        save_settings(self.settings)

    def log(self, text: str):
        self.logbox.insert("end", text)
        self.logbox.see("end")

    def log_clear(self):
        self.logbox.delete("1.0", "end")
        self.pb["value"] = 0

    def toggle_log(self):
        if self.log_visible:
            self.logbox.pack_forget()
        else:
            self.logbox.pack(fill="x", padx=8, pady=(0, 6))
        self.log_visible = not self.log_visible

    def set_status(self, text: str, running: bool):
        self.status.config(text=("Running: " if running and not text.startswith("Running") else "") + text)

    def set_progress(self, done: int, total: int):
        self.pb["maximum"] = max(total, 1)
        self.pb["value"] = done

    def show_results(self, path: Path):
        self.nb.select(self.results)
        self.results.show(path)

    def quit_app(self):
        if self.runner.busy and not messagebox.askyesno("Quit", "A job is running. Stop it and quit?"):
            return
        self.runner.stop()
        self.save()
        self.destroy()


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()
