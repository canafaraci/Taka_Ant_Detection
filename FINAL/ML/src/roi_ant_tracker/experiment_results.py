"""Feeder-choice experiment: match the Raspberry Pi feeder log to the video and summarise each trial.

Design (Taka lab): repeating trials. A tap cue, about a minute later ONE feeder opens (which one is drawn
with a set chance, e.g. left 80 %), it stays open ~10 min, then closes. Example: tap 29 min, open 30, close 40,
tap 59, open 60, close 70, ...

Usage (from the repository root):
  python FINAL/pipeline.py experiment-results -- --log pi_log.txt --video M:\\2026-11-07_02-20-04.mp4 \\
      --runs FINAL/runs/exp_trial01 FINAL/runs/exp_trial02 [--survey FINAL/runs/survey_x] \\
      [--chance-left "80" | "1-10:80, 11-20:20"] [--feeder-map "1=left,2=right"] [--clock-offset 0]
  python FINAL/pipeline.py experiment-results -- --log pi_log.txt --video ... --check     (only read the log)

The Pi log can be any text or CSV file with one event per line. A line needs a date and time
(2026-11-07 02:49:04, 2026-11-07T02:49:04.5, 2026/11/07 02:49:04, 2026-11-07_02-49-04, or a Unix timestamp)
and a word for the event (tap / open / close, also opened, closing, shut). Open and close lines name the
feeder: left/right, "feeder 1", "servo 2", A/B, L/R, ... --feeder-map says which name is which cup.
Check the parsed result in log_events.csv and trials.csv.

Clock: video time = Pi time - clock offset - video start. The video start comes from the file name
(YYYY-MM-DD_HH-MM-SS) unless --video-start is given. --clock-offset = how many seconds the Pi clock is ahead
of the camera clock.

Data: tracking runs give ants inside each cup, ants at each cup (feeder area, outside the cup), entries and
exits; a survey run gives ants at each cup every few seconds (no inside counts, no entries). Where both
cover a time, tracking is used.

Windows per trial (relative to the actual log times):
  before = tap - --before-min .. tap      cue = tap .. open      open = open .. close      after = close .. close + --after-min

Outputs (in --output, default FINAL/runs/experiment_<video>):
  log_events.csv         every event read from the log, with video time
  trials.csv             one row per trial: times, opened feeder, chance, coverage, key results
  trial_windows.csv      trial x window x feeder: ants at / inside the cup, entries, exits
  conditions.csv         per chance setting: trials, how often each feeder opened, mean shares, latency
  peri_opening.csv/.png  ants at the opened vs the closed feeder around the opening (mean over trials)
  trial_shares.png       per trial: share of ants at the left feeder before the opening, opened feeder, chance
  matching.png           share at left vs chance left (when there are at least 2 chance settings)
  experiment_summary.json, report.txt
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from collections import defaultdict

# ------------------------------------------------------------------ Pi log

DT_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})[ T_,;]+(\d{1,2})[:\-.](\d{2})[:\-.](\d{2})(?:[.,](\d+))?")
EPOCH_RE = re.compile(r"(?<![\d.])(1[5-9]\d{8}(?:\.\d+)?)(?![\d])")
KIND_RES = [("close", re.compile(r"\bclos|\bshut", re.I)), ("open", re.compile(r"\bopen", re.I)),
            ("tap", re.compile(r"\btap", re.I))]
FEEDER_RES = [re.compile(r"\b(left|right)\b", re.I),
              re.compile(r"feeder[\s_:=#-]*([A-Za-z0-9]+)", re.I),
              re.compile(r"\b(?:servo|motor|pin|gpio|door|cup|valve)[\s_:=#-]*([A-Za-z0-9]+)", re.I),
              re.compile(r"\b([ABLR12])\b")]
P_RES = [re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%"), re.compile(r"\bp(?:rob(?:ability)?)?\s*[=:]\s*(0?\.\d+|1(?:\.0+)?)\b", re.I)]
DEFAULT_MAP = {"left": "feeder_left", "l": "feeder_left", "a": "feeder_left", "1": "feeder_left",
               "right": "feeder_right", "r": "feeder_right", "b": "feeder_right", "2": "feeder_right"}


def parse_time(line: str) -> tuple[datetime | None, str]:
    m = DT_RE.search(line)
    if m:
        y, mo, d, h, mi, s, frac = m.groups()
        t = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
        if frac:
            t += timedelta(seconds=float("0." + frac))
        return t, line[:m.start()] + " " + line[m.end():]
    m = EPOCH_RE.search(line)
    if m:
        return datetime.fromtimestamp(float(m.group(1))), line[:m.start()] + " " + line[m.end():]
    return None, line


def parse_feeder_map(text: str) -> dict[str, str]:
    out = dict(DEFAULT_MAP)
    for part in re.split(r"[,;\n]+", text or ""):
        if "=" in part:
            k, v = (x.strip() for x in part.split("=", 1))
            v = v.lower()
            out[k.lower()] = v if v.startswith("feeder_") else f"feeder_{v}"
    return out


def read_log(path: Path, fmap: dict[str, str]) -> list[dict]:
    events = []
    for no, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        t, rest = parse_time(raw)
        if t is None:
            continue
        kind = next((k for k, rx in KIND_RES if rx.search(rest)), None)
        if kind is None:
            continue
        feeder, token = "", ""
        if kind != "tap":
            for rx in FEEDER_RES:
                m = rx.search(rest)
                if m:
                    token = m.group(1)
                    feeder = fmap.get(token.lower(), "")
                    break
        p = None
        for rx in P_RES:
            m = rx.search(rest)
            if m:
                v = float(m.group(1))
                p = v / 100 if v > 1 else v
                break
        events.append(dict(line=no, time=t, event=kind, feeder=feeder, feeder_token=token, chance_logged=p, text=raw.strip()))
    events.sort(key=lambda e: (e["time"], e["line"]))
    return events


@dataclass
class Trial:
    n: int
    tap: datetime | None = None
    open: datetime | None = None
    close: datetime | None = None
    feeder: str = ""
    chance_logged: float | None = None
    notes: list = field(default_factory=list)


def build_trials(events: list[dict]) -> list[Trial]:
    trials: list[Trial] = []
    cur: Trial | None = None
    for e in events:
        if e["event"] == "tap":
            cur = Trial(len(trials) + 1, tap=e["time"])
            trials.append(cur)
        elif e["event"] == "open":
            if cur is None or cur.open is not None or (cur.tap and (e["time"] - cur.tap).total_seconds() > 600):
                cur = Trial(len(trials) + 1)
                cur.notes.append("no tap before this opening")
                trials.append(cur)
            cur.open, cur.feeder, cur.chance_logged = e["time"], e["feeder"], e["chance_logged"]
            if not e["feeder"]:
                cur.notes.append(f"feeder not recognised in '{e['text']}'")
        elif e["event"] == "close":
            if cur is not None and cur.open is not None and cur.close is None:
                cur.close = e["time"]
                if e["feeder"] and cur.feeder and e["feeder"] != cur.feeder:
                    cur.notes.append(f"closed {e['feeder']} but {cur.feeder} was open")
    for t in trials:
        if t.open is None:
            t.notes.append("tap without an opening")
        elif t.close is None:
            t.notes.append("no close found")
    return trials


def parse_conditions(text: str, n_trials: int) -> dict[int, float]:
    """'80' -> every trial 80 % left; '1-10:80, 11-20:20' -> per trial range. Returns trial -> chance left (0-1)."""
    text = (text or "").strip()
    out: dict[int, float] = {}
    if not text:
        return out
    if re.fullmatch(r"\d+(\.\d+)?", text):
        v = float(text)
        return {i: v / 100 if v > 1 else v for i in range(1, n_trials + 1)}
    for part in re.split(r"[,;\n]+", text):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+|end))?\s*:\s*(\d+(?:\.\d+)?)\s*%?\s*", part)
        if not m:
            raise SystemExit(f"Could not read the chance setting '{part}'. Use e.g. 80  or  1-10:80, 11-20:20")
        a = int(m.group(1))
        b = n_trials if m.group(2) == "end" else int(m.group(2) or a)
        v = float(m.group(3))
        for i in range(a, b + 1):
            out[i] = v / 100 if v > 1 else v
    return out


# ------------------------------------------------------------------ video data

def video_start_from_name(name: str) -> datetime | None:
    m = DT_RE.search(Path(name).stem)
    if not m:
        return None
    y, mo, d, h, mi, s, _ = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))


def read_csv(path: Path) -> list[dict]:
    import csv
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


class Series:
    """Per-second values (ants at / inside each feeder, on tray) from tracking and survey runs."""

    def __init__(self, feeders: list[str]):
        self.feeders = feeders
        self.at: dict[str, dict[int, float]] = {f: {} for f in feeders}      # ants in the feeder area, outside the cup
        self.inside: dict[str, dict[int, float]] = {f: {} for f in feeders}
        self.tray: dict[int, float] = {}
        self.src: dict[int, str] = {}
        self.entries: dict[str, list[float]] = {f: [] for f in feeders}
        self.exits: dict[str, list[float]] = {f: [] for f in feeders}
        self.track_spans: list[tuple[float, float, str]] = []
        self.visits: list[dict] = []

    def add_tracking(self, run: Path) -> None:
        man = json.loads((run / "track_manifest.json").read_text())
        s0, dur = float(man["start_seconds"]), float(man["duration_seconds"])
        # where runs overlap, the first run added wins (so entries are not counted twice)
        taken = lambda t: any(a <= t < b for a, b, _ in self.track_spans)  # noqa: E731
        dead = {r["track_id"] for r in read_csv(run / "tracks_summary.csv") if r.get("final_state") == "dead"}
        per_frame: dict[float, dict[str, int]] = {}
        for r in read_csv(run / "tracks.csv"):
            t = float(r["t_sec"])
            d = per_frame.setdefault(t, {})
            if r["state"] in ("active", "merged", "lost") and r["track_id"] not in dead and r["area"] in self.at:
                d[r["area"]] = d.get(r["area"], 0) + 1
        acc: dict[int, list] = {}
        for t, d in per_frame.items():
            acc.setdefault(int(t), []).append(d)
        for sec, ds in acc.items():
            if self.src.get(sec) == "tracking":
                continue
            for f in self.feeders:
                self.at[f][sec] = float(np.mean([d.get(f, 0) for d in ds]))
            self.src[sec] = "tracking"
        for r in read_csv(run / "counts.csv"):
            sec = int(float(r["t_sec"]))
            if taken(sec):
                continue
            for f in self.feeders:
                if f"in_{f}" in r:
                    self.inside[f][sec] = float(r[f"in_{f}"])
            self.tray[sec] = float(r.get("ants_on_tray_excl_dead_objects") or r["ants_on_tray"])
        for v in read_csv(run / "feeder_visits.csv"):
            if v.get("enter_sec") not in ("", None) and v["feeder"] in self.entries and not taken(float(v["enter_sec"])):
                self.visits.append(dict(run=run.name, feeder=v["feeder"], enter_sec=float(v["enter_sec"]),
                                        exit_sec=v.get("exit_sec", ""), duration_sec=v.get("duration_sec", "")))
        for e in read_csv(run / "feeder_events.csv"):
            if e["feeder"] in self.entries and not taken(float(e["t_sec"])):
                (self.entries if e["event"] == "in" else self.exits)[e["feeder"]].append(float(e["t_sec"]))
        self.track_spans.append((s0, s0 + dur, run.name))

    def add_survey(self, run: Path) -> None:
        pf = run / "analysis" / "per_frame.csv"
        if not pf.exists():
            raise SystemExit(f"{run}: no analysis/per_frame.csv - run the survey analysis first.")
        for r in read_csv(pf):
            sec = int(float(r["t_sec"]))
            if self.src.get(sec) == "tracking":
                continue
            for f in self.feeders:
                self.at[f][sec] = float(r.get(f"{f}__moving", 0) or 0) + float(r.get(f"{f}__stationary", 0) or 0)
            self.tray[sec] = float(r.get("tray__moving", 0) or 0) + float(r.get("tray__stationary", 0) or 0)
            self.src[sec] = "survey"

    def window(self, f: str, a: float, b: float) -> dict:
        secs = [s for s in range(int(math.floor(a)), int(math.ceil(b))) if s in self.src]
        tracked = [s for s in secs if self.src[s] == "tracking"]
        at = [self.at[f][s] for s in secs if s in self.at[f]]
        ins = [self.inside[f][s] for s in tracked if s in self.inside[f]]
        full = max(b - a, 1e-9)
        # survey samples every few seconds: coverage = sampled span, judged by gaps <= 30 s
        cov = 0.0
        if secs:
            cov = min(1.0, (len(tracked) + sum(1 for s in secs if self.src[s] == "survey") *
                            self._survey_step()) / full)
        return dict(at_mean=np.mean(at) if at else np.nan, inside_mean=np.mean(ins) if ins else np.nan,
                    entries=sum(a <= t < b for t in self.entries[f]) if tracked else np.nan,
                    exits=sum(a <= t < b for t in self.exits[f]) if tracked else np.nan,
                    coverage=round(cov, 2), source="tracking" if tracked else ("survey" if secs else ""))

    def _survey_step(self) -> float:
        if not hasattr(self, "_step"):
            ss = sorted(s for s, v in self.src.items() if v == "survey")
            self._step = float(np.median(np.diff(ss))) if len(ss) > 2 else 5.0
        return self._step


# ------------------------------------------------------------------ main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", help="Raspberry Pi feeder log (text or CSV).")
    p.add_argument("--schedule", help="feeder_schedule.csv from detect-feeders (openings found from the lid movement in the video); "
                                      "use instead of --log.")
    p.add_argument("--tap-before-s", type=float, default=60.0, help="With --schedule: the tap comes this long before the opening.")
    p.add_argument("--video", help="The recording (used for its start time and to check runs belong to it).")
    p.add_argument("--video-start", help="Camera clock at the first frame, e.g. '2026-11-07 02:20:04' (default: from the file name).")
    p.add_argument("--clock-offset", type=float, default=0.0, help="Seconds the Pi clock is ahead of the camera clock.")
    p.add_argument("--feeder-map", default="", help="Pi feeder name = cup, e.g. '1=left,2=right' (left/right/A/B/L/R/1/2 work by default).")
    p.add_argument("--chance-left", default="", help="Chance (%%) that the LEFT feeder opens: '80', or per trial range '1-10:80, 11-20:20'.")
    p.add_argument("--runs", nargs="*", default=[], help="Tracking run folders.")
    p.add_argument("--auto-runs", action="store_true",
                   help="Also use every finished tracking run and analysed survey of --video found in FINAL/runs.")
    p.add_argument("--survey", nargs="*", default=[], help="Survey run folders (with analysis/).")
    p.add_argument("--feeders", default="feeder_left,feeder_right")
    p.add_argument("--before-min", type=float, default=5.0)
    p.add_argument("--after-min", type=float, default=5.0)
    p.add_argument("--peri-before-min", type=float, default=5.0, help="Time course from this long before the opening ...")
    p.add_argument("--peri-after-min", type=float, default=15.0, help="... to this long after it.")
    p.add_argument("--bin-seconds", type=float, default=30.0, help="Time-course bins.")
    p.add_argument("--output")
    p.add_argument("--check", action="store_true", help="Only read the log and list the trials (no results).")
    p.add_argument("--json", help="With --check: also write the trial list to this JSON file (used by the app).")
    return p


def vt_(t, start, offset):
    return None if t is None else (t - start).total_seconds() - offset


def share(a: float, b: float) -> float:
    return a / (a + b) if (a + b) > 0 and not (np.isnan(a) or np.isnan(b)) else np.nan


def fmt(v, nd=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else (round(v, nd) if isinstance(v, float) else v)


def main() -> None:
    a = build_parser().parse_args()
    import csv as _csv
    fmap = parse_feeder_map(a.feeder_map)
    feeders = [f.strip() for f in a.feeders.split(",") if f.strip()]
    if not a.log and not a.schedule:
        raise SystemExit("Give --log (Raspberry Pi log) or --schedule (feeder openings found in the video).")
    events, start = [], None
    rows = []
    if a.schedule:
        sched = read_csv(Path(a.schedule))
        chance = parse_conditions(a.chance_left, len(sched))
        for r in sched:
            o, c = float(r["open_s"]), float(r["close_s"])
            rows.append(dict(trial=int(r["trial"]), tap=None, open=None, close=None, feeder=r["feeder"],
                             tap_s=max(o - a.tap_before_s, 0.0), open_s=o, close_s=c, chance_left=chance.get(int(r["trial"])),
                             chance_logged=None, notes=r.get("note", "")))
        print(f"[experiment] feeder openings from the video (lid movement): {len(rows)} trials", flush=True)
    else:
        events = read_log(Path(a.log), fmap)
        if not events:
            raise SystemExit("No events found in the log. Each line needs a date+time and the word tap, open or close.")
        trials = build_trials(events)
        start = (datetime.fromisoformat(a.video_start.strip().replace("_", " ")) if a.video_start
                 else video_start_from_name(a.video or ""))
        if start is None:
            raise SystemExit("Video start time unknown: the file name has no date/time - give --video-start 'YYYY-MM-DD HH:MM:SS'.")
        chance = parse_conditions(a.chance_left, len(trials))
        if not chance and any(t.chance_logged is not None for t in trials):
            print("[experiment] chances found in the log are listed as chance_logged; give --chance-left to use them.", flush=True)
        print(f"[experiment] log: {len(events)} events -> {len(trials)} trials; video start {start}; Pi clock offset {a.clock_offset:g} s",
              flush=True)
        for t in trials:
            rows.append(dict(trial=t.n, tap=t.tap, open=t.open, close=t.close, feeder=t.feeder,
                             tap_s=vt_(t.tap, start, a.clock_offset), open_s=vt_(t.open, start, a.clock_offset),
                             close_s=vt_(t.close, start, a.clock_offset),
                             chance_left=chance.get(t.n), chance_logged=t.chance_logged, notes="; ".join(t.notes)))
    for r in rows:
        print(f"  trial {r['trial']:>3}: tap {r['tap'] or '-'}  open {r['open'] or '-'}  {r['feeder'] or '?':<13} close {r['close'] or '-'}"
              f"   video {fmt_t(r['open_s'])}{'   ' + r['notes'] if r['notes'] else ''}", flush=True)
    if a.check:
        if a.json:
            Path(a.json).write_text(json.dumps([{k: (v.isoformat(sep=' ') if isinstance(v, datetime) else v) for k, v in r.items()}
                                                for r in rows], indent=1))
        return

    out = Path(a.output) if a.output else Path("FINAL/runs") / f"experiment_{Path(a.video or a.log or a.schedule).stem[:30].replace(' ', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    if events:
        with (out / "log_events.csv").open("w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["line", "time", "video_sec", "event", "feeder", "feeder_token", "chance_logged", "text"])
            for e in events:
                w.writerow([e["line"], e["time"], fmt(vt_(e["time"], start, a.clock_offset), 1), e["event"], e["feeder"],
                            e["feeder_token"], e["chance_logged"] or "", e["text"]])

    ser = Series(feeders)
    video_name = Path(a.video).name if a.video else None
    if a.auto_runs and video_name:
        for d in sorted(Path("FINAL/runs").glob("*")):
            try:
                if (d / "track_manifest.json").exists() and (d / "counts.csv").exists() and \
                        Path(json.loads((d / "track_manifest.json").read_text()).get("video", "")).name == video_name:
                    if str(d) not in a.runs:
                        a.runs.append(str(d))
                elif (d / "survey_manifest.json").exists() and (d / "analysis" / "per_frame.csv").exists() and \
                        Path(json.loads((d / "survey_manifest.json").read_text()).get("video", "")).name == video_name:
                    if str(d) not in a.survey:
                        a.survey.append(str(d))
            except (OSError, ValueError):
                pass
    # where runs overlap, the run added first wins: put the newest first, so old test runs made with an
    # earlier tracker version never replace a newer run of the same stretch
    def _age(r):
        c = Path(r) / "counts.csv"
        return c.stat().st_mtime if c.exists() else 0.0
    a.runs = sorted(dict.fromkeys(a.runs), key=_age, reverse=True)
    for r in a.runs:
        run = Path(r)
        if not (run / "track_manifest.json").exists():
            print(f"[experiment] skip {run}: not a tracking run", flush=True)
            continue
        man = json.loads((run / "track_manifest.json").read_text())
        if video_name and Path(man.get("video", "")).name != video_name:
            print(f"[experiment] skip {run.name}: made from {Path(man.get('video', '')).name}", flush=True)
            continue
        if not (run / "counts.csv").exists():
            print(f"[experiment] skip {run.name}: unfinished (no counts.csv)", flush=True)
            continue
        ser.add_tracking(run)
        print(f"[experiment] tracking {run.name}: {fmt_t(float(man['start_seconds']))} + {float(man['duration_seconds']) / 60:g} min", flush=True)
    for r in a.survey:
        ser.add_survey(Path(r))
        print(f"[experiment] survey {Path(r).name}", flush=True)
    if not ser.src:
        raise SystemExit("No tracking or survey data for this video - track the trial windows or run a survey first.")

    # ---- openings whose feeder is unknown (no lid movement found): the cup the ants went into while it was open
    for r in rows:
        if r["open_s"] is None or r["feeder"] in feeders:
            continue
        o, c = r["open_s"], r["close_s"] if r["close_s"] is not None else r["open_s"] + 600
        ent = {f: sum(o <= t < c for t in ser.entries[f]) for f in feeders}
        tracked = any(ser.src.get(s_) == "tracking" for s_ in range(int(o), int(c)))
        if tracked and sum(ent.values()) and max(ent.values()) >= 2 * min(ent.values()) + 2:
            r["feeder"] = max(ent, key=ent.get)
            r["notes"] = (r["notes"] + "; " if r["notes"] else "") + f"feeder decided from ant entries {ent}"

    # ---- visits: only entries into a cup while that cup was open count as feeder visits
    open_periods = [(r["feeder"], r["open_s"], r["close_s"] if r["close_s"] is not None else r["open_s"] + 600, r["trial"])
                    for r in rows if r["open_s"] is not None and r["feeder"] in feeders]
    vis_rows = []
    for v in ser.visits:
        tr_ = next((n for f_, o_, c_, n in open_periods if f_ == v["feeder"] and o_ - 5 <= v["enter_sec"] < c_), None)
        vis_rows.append(dict(v, counted="visit (feeder open)" if tr_ is not None else "hidden at a closed cup", trial=tr_ or ""))
    # every entry also gets the feeding period whose window it falls in (tap - before .. close + after)
    win_of = []
    for r in rows:
        if r["open_s"] is None:
            continue
        tap = r["tap_s"] if r["tap_s"] is not None else r["open_s"] - 60
        cl = r["close_s"] if r["close_s"] is not None else r["open_s"] + 600
        win_of.append((r["trial"], tap - a.before_min * 60, cl + a.after_min * 60, r["open_s"], cl, r["feeder"]))
    for v in vis_rows:
        w = next((w for w in win_of if w[1] <= v["enter_sec"] < w[2]), None)
        v["period"] = w[0] if w else ""
        v["phase"] = ("" if not w else "before opening" if v["enter_sec"] < w[3] else "while open" if v["enter_sec"] < w[4]
                      else "after closing")
        v["min_after_opening"] = round((v["enter_sec"] - w[3]) / 60, 2) if w else ""
        v["enter_time"] = fmt_t(v["enter_sec"])
        v["exit_time"] = fmt_t(float(v["exit_sec"])) if v.get("exit_sec") not in ("", None) else ""
    vis_rows.sort(key=lambda v: v["enter_sec"])
    cols = ["period", "feeder", "counted", "phase", "enter_time", "exit_time", "duration_sec", "min_after_opening",
            "enter_sec", "exit_sec", "trial", "run"]
    vis_rows = [{k: v.get(k, "") for k in cols} for v in vis_rows]
    write(out / "visits_labeled.csv", vis_rows)
    visits_by_trial = defaultdict(int)
    for v in vis_rows:
        if v["trial"] != "":
            visits_by_trial[v["trial"]] += 1

    # ---- per trial x window x feeder
    win_rows, trial_out = [], []
    for r in rows:
        if r["open_s"] is None:
            continue
        o = r["open_s"]
        tap = r["tap_s"] if r["tap_s"] is not None else o - 60
        cl = r["close_s"] if r["close_s"] is not None else o + 600
        wins = dict(before=(tap - a.before_min * 60, tap), cue=(tap, o), open=(o, cl), after=(cl, cl + a.after_min * 60))
        res = {}
        for wn, (w0, w1) in wins.items():
            for f in feeders:
                m = ser.window(f, w0, w1)
                res[(wn, f)] = m
                win_rows.append(dict(trial=r["trial"], window=wn, feeder=f, opened=int(f == r["feeder"]), start_s=round(w0, 1),
                                     end_s=round(w1, 1), **{k: fmt(v) for k, v in m.items()}))
        p_left = r["chance_left"]
        rich = "" if p_left is None or p_left == 0.5 else ("feeder_left" if p_left > 0.5 else "feeder_right")
        other = next((f for f in feeders if f != r["feeder"]), "")
        L, Rr = (feeders + ["", ""])[:2]

        def tot(wn, f):
            m = res[(wn, f)]
            return (0 if np.isnan(m["at_mean"]) else m["at_mean"]) + (0 if np.isnan(m["inside_mean"]) else m["inside_mean"]) \
                if not (np.isnan(m["at_mean"]) and np.isnan(m["inside_mean"])) else np.nan
        ent_open = [t for t in ser.entries.get(r["feeder"], []) if o <= t < cl]
        prev = trial_out[-1]["opened"] if trial_out else ""
        trial_out.append(dict(
            trial=r["trial"], tap=r["tap"], open=r["open"], close=r["close"], opened=r["feeder"], chance_left=fmt(p_left),
            rich=rich, opened_rich="" if not rich else int(r["feeder"] == rich),
            tap_s=fmt(r["tap_s"], 1), open_s=fmt(o, 1), close_s=fmt(r["close_s"], 1),
            coverage_before=res[("before", L)]["coverage"], coverage_cue=res[("cue", L)]["coverage"],
            coverage_open=res[("open", L)]["coverage"], source_open=res[("open", L)]["source"],
            share_left_before=fmt(share(tot("before", L), tot("before", Rr))),
            share_left_cue=fmt(share(tot("cue", L), tot("cue", Rr))),
            share_at_opened_open=fmt(share(tot("open", r["feeder"]), tot("open", other))) if r["feeder"] in feeders else "",
            ants_inside_opened=fmt(res[("open", r["feeder"])]["inside_mean"]) if r["feeder"] in feeders else "",
            entries_opened=fmt(res[("open", r["feeder"])]["entries"]) if r["feeder"] in feeders else "",
            entries_closed=fmt(res[("open", other)]["entries"]) if other else "",
            visits_open=visits_by_trial.get(r["trial"], 0) if res[("open", L)]["source"] == "tracking" else "",
            first_entry_s=fmt(ent_open[0] - o, 1) if ent_open and res[("open", r["feeder"])]["source"] == "tracking" else "",
            ants_on_tray_open=fmt(np.mean([ser.tray[s] for s in range(int(o), int(cl)) if s in ser.tray])
                                  if any(s in ser.tray for s in range(int(o), int(cl))) else np.nan),
            share_last_opened_cue=fmt(share(tot("cue", prev), tot("cue", next(f for f in feeders if f != prev))))
            if prev in feeders else "",
            notes=r["notes"]))
    write(out / "trials.csv", trial_out)
    # one easy table per feeding period, in time order
    per = []
    for t in trial_out:
        n = t["trial"]
        mine = [v for v in vis_rows if v["period"] == n]
        cnt = lambda f, lab: sum(v["feeder"] == f and v["counted"].startswith(lab) for v in mine)  # noqa: E731
        per.append(dict(period=n, opens=fmt_t(float(t["open_s"])) if t["open_s"] != "" else "",
                        closes=fmt_t(float(t["close_s"])) if t["close_s"] != "" else "", opened=t["opened"].replace("feeder_", ""),
                        visits_left=cnt("feeder_left", "visit") if t["source_open"] == "tracking" else "",
                        visits_right=cnt("feeder_right", "visit") if t["source_open"] == "tracking" else "",
                        hidden_closed_left=cnt("feeder_left", "hidden") if t["source_open"] == "tracking" else "",
                        hidden_closed_right=cnt("feeder_right", "hidden") if t["source_open"] == "tracking" else "",
                        first_entry_s=t["first_entry_s"], ants_inside_opened=t["ants_inside_opened"],
                        share_at_opened=t["share_at_opened_open"], share_left_before_opening=t["share_left_cue"],
                        ants_on_tray=t["ants_on_tray_open"], data=t["source_open"] or "none", notes=t["notes"]))
    write(out / "feeding_periods.csv", per)
    periods = [dict(period=r["trial"], open_s=r["open_s"], close_s=r["close_s"] if r["close_s"] is not None else r["open_s"] + 600,
                    tap_s=r["tap_s"], feeder=r["feeder"]) for r in rows if r["open_s"] is not None]
    try:
        visit_plots(out, per, vis_rows, periods, a.before_min, a.after_min)
    except Exception as e:                                # plots must never stop the results
        print(f"[experiment] could not draw the visit graphs: {e}", flush=True)
    write(out / "trial_windows.csv", win_rows)

    # ---- per chance setting
    cond_rows = []
    groups: dict = {}
    for t in trial_out:
        groups.setdefault(t["chance_left"], []).append(t)
    for p_left, ts in sorted(groups.items(), key=lambda kv: (kv[0] == "", kv[0])):
        num = lambda k: [float(t[k]) for t in ts if t[k] not in ("", None)]  # noqa: E731
        cond_rows.append(dict(chance_left=p_left, trials=len(ts),
                              opened_left=sum(t["opened"] == "feeder_left" for t in ts),
                              opened_right=sum(t["opened"] == "feeder_right" for t in ts),
                              mean_share_left_before=fmt(np.mean(num("share_left_before")) if num("share_left_before") else np.nan),
                              mean_share_left_cue=fmt(np.mean(num("share_left_cue")) if num("share_left_cue") else np.nan),
                              mean_share_at_opened_open=fmt(np.mean(num("share_at_opened_open")) if num("share_at_opened_open") else np.nan),
                              mean_entries_opened=fmt(np.mean(num("entries_opened")) if num("entries_opened") else np.nan),
                              median_first_entry_s=fmt(float(np.median(num("first_entry_s"))) if num("first_entry_s") else np.nan, 1),
                              trials_with_data=sum(t["source_open"] != "" for t in ts)))
    write(out / "conditions.csv", cond_rows)

    # ---- time course around the opening
    edges = np.arange(-a.peri_before_min * 60, a.peri_after_min * 60 + 1e-9, a.bin_seconds)
    peri = {k: [[] for _ in range(len(edges) - 1)] for k in ("opened_at", "opened_inside", "closed_at", "tray")}
    for r in rows:
        if r["open_s"] is None or r["feeder"] not in feeders:
            continue
        other = next(f for f in feeders if f != r["feeder"])
        for i in range(len(edges) - 1):
            s0, s1 = r["open_s"] + edges[i], r["open_s"] + edges[i + 1]
            secs = [s for s in range(int(s0), int(s1)) if s in ser.src]
            if not secs:
                continue
            peri["opened_at"][i].append(np.mean([ser.at[r["feeder"]].get(s, 0) for s in secs]))
            peri["closed_at"][i].append(np.mean([ser.at[other].get(s, 0) for s in secs]))
            ins = [ser.inside[r["feeder"]][s] for s in secs if s in ser.inside[r["feeder"]]]
            if ins:
                peri["opened_inside"][i].append(np.mean(ins))
            tr = [ser.tray[s] for s in secs if s in ser.tray]
            if tr:
                peri["tray"][i].append(np.mean(tr))
    peri_rows = [dict(t_min=round((edges[i] + edges[i + 1]) / 2 / 60, 2), trials=len(peri["opened_at"][i]),
                      **{k: fmt(np.mean(v[i]) if v[i] else np.nan) for k, v in peri.items()}) for i in range(len(edges) - 1)]
    write(out / "peri_opening.csv", peri_rows)

    # ---- matching (needs >= 2 chance settings with data)
    match = None
    pts = []
    for t in trial_out:
        if t["chance_left"] in ("", None) or t["share_left_cue"] in ("", None) or not (0 < float(t["chance_left"]) < 1):
            continue
        pts.append((float(t["chance_left"]), float(t["share_left_cue"])))
    if len({p for p, _ in pts}) >= 2:
        eps = 0.02
        x = np.array([math.log(p / (1 - p)) for p, _ in pts])
        y = np.array([math.log((s + eps) / (1 - s + eps)) for _, s in pts])
        sl, ic = np.polyfit(x, y, 1)
        match = dict(sensitivity_s=round(float(sl), 3), bias_log_b=round(float(ic), 3), trials=len(pts),
                     note="Generalized matching law on the cue window: log(at left / at right) = s * log(chance left / chance right) + log b")

    rel_tap = [r["tap_s"] - r["open_s"] for r in rows if r["tap_s"] is not None and r["open_s"] is not None]
    rel_close = [r["close_s"] - r["open_s"] for r in rows if r["close_s"] is not None and r["open_s"] is not None]
    marks = dict(tap=float(np.median(rel_tap)) / 60 if rel_tap else None, close=float(np.median(rel_close)) / 60 if rel_close else None)
    plots(out, trial_out, peri_rows, pts, match, feeders, marks)
    n_cov = sum(t["source_open"] != "" for t in trial_out)
    vis_open = {f: sum(v["feeder"] == f and v["trial"] != "" for v in vis_rows) for f in feeders}
    vis_closed = {f: sum(v["feeder"] == f and v["trial"] == "" for v in vis_rows) for f in feeders}
    summary = dict(source="lid movement in the video" if a.schedule else "Raspberry Pi log", visits_open=vis_open,
                   hidden_at_closed_cup=vis_closed, log=str(a.log or a.schedule), video=a.video, video_start=str(start), clock_offset_s=a.clock_offset, trials=len(rows),
                   trials_with_opening=len(trial_out), trials_with_data=n_cov,
                   opened={f: sum(t["opened"] == f for t in trial_out) for f in feeders},
                   tracking_runs=[n for *_, n in ser.track_spans], survey_runs=[Path(s).name for s in a.survey],
                   conditions=cond_rows, matching=match,
                   problems=[f"trial {r['trial']}: {r['notes']}" for r in rows if r["notes"]])
    (out / "experiment_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    report(out, summary, trial_out)
    print(f"[experiment] {len(trial_out)} trials with an opening, {n_cov} with video data -> {out}", flush=True)


def fmt_t(sec) -> str:
    if sec is None:
        return "-"
    sgn = "-" if sec < 0 else ""
    sec = int(round(abs(sec)))
    return f"{sgn}{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def write(path: Path, rows: list[dict]) -> None:
    import csv
    with path.open("w", newline="") as fh:
        if not rows:
            fh.write("")
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# colours: categorical slots 1 and 2 of the reference palette (left = blue, right = orange); text in neutral inks
COL = {"feeder_left": "#257de0", "feeder_right": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def visit_plots(out: Path, per: list[dict], visits: list[dict], periods: list[dict], before_min: float, after_min: float) -> None:
    """Graphs of the feeding periods and of every cup entry (open-cup visits solid, closed-cup entries hatched)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK})
    num = lambda v: float(v) if v not in ("", None) else np.nan  # noqa: E731
    sides = [("feeder_left", "left"), ("feeder_right", "right")]
    legend = [Patch(facecolor=COL["feeder_left"], label="left cup: visit while open"),
              Patch(facecolor="white", edgecolor=COL["feeder_left"], hatch="////", label="left cup: entry while closed"),
              Patch(facecolor=COL["feeder_right"], label="right cup: visit while open"),
              Patch(facecolor="white", edgecolor=COL["feeder_right"], hatch="////", label="right cup: entry while closed")]

    # 1. feeding periods: visits per cup (stacked: open visits + closed-cup entries), time to first entry, ants on tray
    if per:
        x = np.arange(len(per))
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
        ax = axes[0]
        w = 0.36
        for k, (fid, short) in enumerate(sides):
            xo = x + (k - 0.5) * (w + 0.04)
            vis = np.array([num(p[f"visits_{short}"]) for p in per])
            hid = np.array([num(p[f"hidden_closed_{short}"]) for p in per])
            v0, h0 = np.nan_to_num(vis), np.nan_to_num(hid)
            ax.bar(xo[v0 > 0], v0[v0 > 0], w, color=COL[fid], edgecolor="white", linewidth=1)
            ax.bar(xo[h0 > 0], h0[h0 > 0], w, bottom=v0[h0 > 0], color="white", edgecolor=COL[fid], hatch="////", linewidth=1)
            for xi, v, h in zip(xo, vis, hid):
                if not np.isnan(v) and v + (0 if np.isnan(h) else h) > 0:
                    ax.text(xi, v + (0 if np.isnan(h) else h) + 0.15, f"{int(v)}", ha="center", va="bottom", fontsize=8, color=INK)
        top = ax.get_ylim()[1]
        for xi, p in zip(x, per):
            lab = {"left": "L open", "right": "R open"}.get(p["opened"], "?")
            ax.text(xi, top * 1.02, lab, ha="center", va="bottom", fontsize=9, color=INK2)
            if p.get("data") in ("none", ""):
                ax.text(xi, top * 0.5, "not\ntracked", ha="center", va="center", fontsize=8, color=INK2)
        ax.set_ylim(0, top * 1.12)
        ax.set_ylabel("entries into the cup")
        ax.set_title("Feeding periods: entries into each cup (number above a bar = visits while that cup was open)", loc="left", fontsize=11)
        _style(ax)
        fe = np.array([num(p["first_entry_s"]) / 60 for p in per])
        axes[1].plot(x, fe, "o-", color=INK2, lw=2, ms=8)
        axes[1].set_ylabel("first entry\n(min after opening)")
        _style(axes[1])
        tray = np.array([num(p["ants_on_tray"]) for p in per])
        axes[2].plot(x, tray, "o-", color=INK2, lw=2, ms=8)
        axes[2].set_ylabel("ants on the tray\n(mean while open)")
        _style(axes[2])
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([f"{p['period']}\n{p['opens']}" for p in per], fontsize=9)
        axes[2].set_xlabel("feeding period (and the time it opened in the video)")
        fig.legend(handles=legend, fontsize=8, ncol=4, frameon=False, loc="lower center")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / "feeding_periods.png", dpi=110)
        plt.close(fig)

    # 2. all visits on the video's time line, one lane per cup; shaded = that cup open
    fig, ax = plt.subplots(figsize=(12, 3.6))
    lanes = {"feeder_left": 1, "feeder_right": 0}
    for pr in periods:
        if pr["feeder"] in lanes:
            y = lanes[pr["feeder"]]
            ax.add_patch(plt.Rectangle((pr["open_s"] / 3600, y - 0.42), (pr["close_s"] - pr["open_s"]) / 3600, 0.84,
                                       color=COL[pr["feeder"]], alpha=0.13, lw=0))
            ax.text((pr["open_s"] + pr["close_s"]) / 7200, 1.62, str(pr["period"]), ha="center", fontsize=8, color=INK2)
    end_h = 0.0
    for v in visits:
        if v["feeder"] not in lanes:
            continue
        t0 = float(v["enter_sec"])
        t1 = float(v["exit_sec"]) if v.get("exit_sec") not in ("", None) else t0 + 30
        end_h = max(end_h, t1 / 3600)
        dur = max(t1 - t0, 25) / 3600                      # at least ~25 s wide so short entries stay visible
        y = lanes[v["feeder"]]
        if str(v["counted"]).startswith("visit"):
            ax.add_patch(plt.Rectangle((t0 / 3600, y - 0.28), dur, 0.56, color=COL[v["feeder"]], lw=0))
        else:
            ax.add_patch(plt.Rectangle((t0 / 3600, y - 0.18), dur, 0.36, facecolor="white", edgecolor=COL[v["feeder"]],
                                       hatch="////", lw=0.8))
    xmax = max([end_h] + [pr["close_s"] / 3600 for pr in periods] + [0.1])
    ax.set_xlim(0, xmax * 1.01)
    ax.set_ylim(-0.6, 1.85)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["right cup", "left cup"])
    ax.set_xlabel("hours into the video   (shaded = that cup open; numbers = feeding period)")
    ax.set_title("Every entry into a cup, in time order", loc="left", fontsize=11)
    ax.legend(handles=legend, fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "visits_timeline.png", dpi=110)
    plt.close(fig)

    # 3. the same entries lined up on each opening: one row per feeding period, minutes from the opening
    if periods:
        fig, ax = plt.subplots(figsize=(11, 0.55 * len(periods) + 2.2))
        n = len(periods)
        for i, pr in enumerate(periods):
            y = n - i
            cl = (pr["close_s"] - pr["open_s"]) / 60
            if pr["feeder"] in COL:
                ax.add_patch(plt.Rectangle((0, y - 0.45), cl, 0.9, color=COL[pr["feeder"]], alpha=0.12, lw=0))
            for v in visits:
                if v.get("period") != pr["period"] or v["feeder"] not in COL:
                    continue
                t0 = (float(v["enter_sec"]) - pr["open_s"]) / 60
                t1 = ((float(v["exit_sec"]) if v.get("exit_sec") not in ("", None) else float(v["enter_sec"]) + 30) - pr["open_s"]) / 60
                dy = -0.2 if v["feeder"] == "feeder_left" else 0.02
                if str(v["counted"]).startswith("visit"):
                    ax.add_patch(plt.Rectangle((t0, y + dy), max(t1 - t0, 0.4), 0.18, color=COL[v["feeder"]], lw=0))
                else:
                    ax.add_patch(plt.Rectangle((t0, y + dy), max(t1 - t0, 0.4), 0.18, facecolor="white",
                                               edgecolor=COL[v["feeder"]], hatch="////", lw=0.8))
        ax.axvline(0, color=INK, lw=1)
        ax.axvline(-1, color=INK2, lw=1, ls=":")
        mc = float(np.median([(p["close_s"] - p["open_s"]) / 60 for p in periods]))
        ax.axvline(mc, color=INK2, lw=1, ls=":")
        for xv, lab in ((-1, "tap"), (0, "open"), (mc, "close")):
            ax.text(xv, n + 0.75, lab, ha="center", fontsize=9, color=INK2)
        ax.set_xlim(-1 - before_min, mc + after_min + 0.5)
        ax.set_ylim(0.3, n + 1.1)
        ax.set_yticks([n - i for i in range(n)])
        ax.set_yticklabels([f"period {p['period']} ({p['feeder'].replace('feeder_', '') or '?'} open)" for p in periods], fontsize=9)
        ax.set_xlabel("minutes from the opening   (shaded = feeding period of the cup that opened; in each row: left cup below, right cup above)")
        ax.set_title("Entries into the cups, lined up on each opening", loc="left", fontsize=11)
        ax.legend(handles=legend, fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(out / "visits_by_period.png", dpi=110)
        plt.close(fig)


def plots(out: Path, trials: list[dict], peri: list[dict], pts, match, feeders, marks: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # time course
    fig, ax = plt.subplots(figsize=(9, 4.2))
    t = [r["t_min"] for r in peri]
    for k, lab, c in [("opened_at", "at the opened feeder (outside cup)", "#d1495b"), ("opened_inside", "inside the opened cup", "#8f2d56"),
                      ("closed_at", "at the closed feeder", "#00798c")]:
        y = [np.nan if r[k] == "" else r[k] for r in peri]
        ax.plot(t, y, label=lab, color=c, lw=2)
    top = ax.get_ylim()[1]
    for x, lab in [(0, "open"), ((marks or {}).get("tap"), "tap"), ((marks or {}).get("close"), "close")]:
        if x is not None:
            ax.axvline(x, color="k", lw=1, ls="-" if lab == "open" else ":")
            ax.text(x, top, f" {lab}", va="top", fontsize=9)
    ax.set_xlabel("minutes from the opening")
    ax.set_ylabel("ants (mean over trials)")
    n = max((r["trials"] for r in peri), default=0)
    ax.set_title(f"Ants around the opening ({n} trials with data)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "peri_opening.png", dpi=110); plt.close(fig)
    # per trial
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for tr in trials:
        x = tr["trial"]
        if tr["share_left_cue"] not in ("", None):
            ax.plot(x, tr["share_left_cue"], "o", color="#2a6fdb")
        if tr["share_left_before"] not in ("", None):
            ax.plot(x, tr["share_left_before"], ".", color="#9db8ec")
        ax.text(x, 1.04, "L" if tr["opened"] == "feeder_left" else ("R" if tr["opened"] == "feeder_right" else "?"),
                ha="center", fontsize=8, color="#d1495b")
        if tr["chance_left"] not in ("", None):
            ax.plot([x - 0.4, x + 0.4], [tr["chance_left"]] * 2, color="#555", lw=1)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("trial   (letters: feeder that opened)")
    ax.set_ylabel("share of ants at the LEFT feeder")
    ax.set_title("Per trial: share at left before the opening (dot: cue, light: 5 min before; line: chance left)")
    fig.tight_layout(); fig.savefig(out / "trial_shares.png", dpi=110); plt.close(fig)
    # matching
    if match:
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.plot([p for p, _ in pts], [s for _, s in pts], "o", alpha=0.6)
        ax.plot([0, 1], [0, 1], "--", color="#999", label="perfect matching")
        ax.set_xlabel("chance LEFT opens")
        ax.set_ylabel("share of ants at left (cue window)")
        ax.set_title(f"Matching: s = {match['sensitivity_s']}, log b = {match['bias_log_b']}")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "matching.png", dpi=110); plt.close(fig)


def report(out: Path, s: dict, trials: list[dict]) -> None:
    L = [f"Experiment results - {Path(s['video'] or '').name}", "",
         f"Feeder openings from: {s['source']}. {s['trials']} trials, {s['trials_with_opening']} with an opening; "
         f"{s['trials_with_data']} have video data "
         f"(tracking runs: {len(s['tracking_runs'])}, surveys: {len(s['survey_runs'])}).",
         "Opened: " + ", ".join(f"{k.replace('feeder_', '')} {v}" for k, v in s["opened"].items()) + ".",
         "Feeder visits (going into a cup while it was open): " + ", ".join(f"{k.replace('feeder_', '')} {v}" for k, v in
                                                                            s["visits_open"].items())
         + ".  Hidden at a closed cup (not counted as visits): " + ", ".join(f"{k.replace('feeder_', '')} {v}" for k, v in
                                                                               s["hidden_at_closed_cup"].items()) + "."]
    d = lambda v: "-" if v in ("", None) else v  # noqa: E731
    for c in s["conditions"]:
        L.append(f"Chance left {c['chance_left'] if c['chance_left'] not in ('', None) else '(not given)'}: {c['trials']} trials "
                 f"(left opened {c['opened_left']}, right {c['opened_right']}; {c['trials_with_data']} with video data). "
                 f"Share of ants at the left feeder before the opening: {d(c['mean_share_left_cue'])} (tap to opening), "
                 f"{d(c['mean_share_left_before'])} (before the tap). While open: share at the opened feeder "
                 f"{d(c['mean_share_at_opened_open'])}, entries into the opened cup {d(c['mean_entries_opened'])} per trial, "
                 f"first entry after {d(c['median_first_entry_s'])} s (median).")
    if s["matching"]:
        m = s["matching"]
        L.append(f"Matching law: sensitivity s = {m['sensitivity_s']} (1 = matching, < 1 under-, > 1 over-matching), "
                 f"bias log b = {m['bias_log_b']} (> 0 = left bias).")
    if s["problems"]:
        L += ["", "Check these trials:"] + [f"  {p}" for p in s["problems"]]
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
