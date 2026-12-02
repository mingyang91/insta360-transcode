#!/usr/bin/env python3
"""Discard lens-occluded intervals from Insta360 recordings.

Detection is one ffmpeg decode per file. Frames are downscaled to 320x180 and
passed through `signalstats`, which yields per-frame luma statistics. A frame
counts as occluded when it is dark AND has no bright content anywhere:

    YAVG < --mean-th   (dark: mean luma)
    YMAX < --ymax-th   (uniform: even the brightest pixel is dim)

YAVG alone confuses a dark scene with an occlusion; the YMAX test separates
them, because a hand, cloth, or pocket over the lens leaves no light source in
frame while a dim room keeps at least one bright highlight. The rule is
deterministic and needs no vision API.

Cutting keeps everything except [start - margin, end + margin] around each
occluded interval, so a little context on either side goes with it. Segments
are stream-copied (`-c copy`) and concatenated, so cut points land on the
nearest keyframe and the copy has no re-encode. Originals are never touched;
the cut copies and the report are written under --out-dir. If the whole clip
is judged occluded, no copy is written and the report says so.

Only an occluded segment lasting at least --min-discard seconds is actually
dropped; shorter ones are kept (a hand or cloth over the lens for a few seconds
is not worth a cut). `occluded_total` still counts every detected segment, while
`dropped_intervals`/`dropped_duration` list only the segments long enough to
drop. When no segment reaches the limit the clip is copied whole.

Detection runs on the paired LRV_*.lrv proxy by default, because on the test
set the proxy segments matched the original within one frame (see the LRV
comparison in the task detail) and the proxy decodes in a fraction of the time.
If a clip has no proxy, or --no-probe-source is given, the original is used.
The report records which file each verdict came from (`analyzed_from`).

usage:
  insta360_occlusion_cut.py VIDEO [options]
  insta360_occlusion_cut.py --glob '/Volumes/CAMERA_CARD/DCIM/Camera01/VID_*.mp4' [options]

options:
  --out-dir DIR        directory for the cut copies and the report
  --probe-source       detect on the paired LRV_*.lrv proxy (default; same timeline)
  --no-probe-source    detect on the original recording instead
  --margin 0.25        seconds kept on each side of an occluded interval
  --mean-th 60         dark if mean luma below this (limited range 16..235)
  --ymax-th 110        uniform if the brightest pixel is below this
  --min-dur 0.5        shortest reported interval, seconds
  --min-discard 30     only drop occluded segments at least this many seconds long
  --gap 0.6            non-occluded blips shorter than this do not split an interval
  --fps 0              analysis rate; 0 = analyze every frame, else subsample
  --w 320 --h 180      analysis raster fed to signalstats
  --format csv|json    report format (default csv)
  --out FILE           write the report here instead of --out-dir
  --dry-run            detect and report only; write no media
  --time               print per-file wall time to stderr
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")

SEG_FIELDS = ("video", "start", "end", "duration", "mean_luma", "max_luma",
              "mean_spread", "mean_ydif", "occluded_frames", "gap_frames")
STAT_KEYS = ("YAVG", "YMIN", "YMAX", "YLOW", "YHIGH", "YDIF", "SATAVG", "SATMAX")
# VID_20261122_120437_00_016 -> timestamp 20261122_120437, take 016
VID_STEM_RE = re.compile(r"^VID_(.*)_(\d+)_(\d+)$", re.IGNORECASE)
MIN_KEEP = 0.05  # seconds; shorter keep stubs between two drops are dropped


@dataclass(frozen=True)
class DetectParams:
    """Detection and cut parameters; the single source of truth for thresholds.

    Importers (the auto-transcode pipeline) construct this instead of re-declaring
    any threshold, so the rule lives in exactly one place.
    """

    margin: float = 0.25
    mean_th: float = 60.0
    ymax_th: float = 110.0
    min_dur: float = 0.5
    min_discard: float = 30.0
    gap: float = 0.6
    fps: float = 0.0
    w: int = 320
    h: int = 180
    probe_source: bool = True


class DetectError(RuntimeError):
    """Raised when detection could not run, e.g. ffmpeg failed to decode."""


def find_lrv(video: Path) -> Path | None:
    """Return the LRV proxy paired with a VID file, or None.

    The camera writes LRV_<stamp>_01_<take>.lrv next to VID_<stamp>_00_<take>.mp4:
    same timestamp and take, different sequence field between them.
    """
    m = VID_STEM_RE.match(video.stem)
    if not m:
        return None
    stamp, _seq, take = m.groups()
    hits = sorted(video.parent.glob(f"LRV_{stamp}_*_{take}.lrv"))
    return hits[0] if hits else None


def probe_duration(path: Path) -> float | None:
    p = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(path)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        return None
    try:
        return float(p.stdout.strip())
    except ValueError:
        return None


def sample(video: Path, a, stats_path: Path) -> tuple[subprocess.CompletedProcess, float]:
    # fps 0 = analyze every frame (exact boundaries, still decode-bound at 320x180).
    # format=yuv420p normalizes the raster to 8-bit so signalstats reports luma on the
    # same 0..255 scale the thresholds were calibrated on; a 10-bit input otherwise
    # reports values scaled ~4x (a black 10-bit frame reads YAVG=64, above mean_th).
    chain = "" if a.fps <= 0 else f"fps={a.fps},"
    vf = (f"{chain}scale={a.w}:{a.h}:flags=area,format=yuv420p,signalstats,"
          f"metadata=print:file={stats_path}")
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(video), "-vf", vf,
           "-an", "-sn", "-dn", "-f", "null", "-"]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return p, time.time() - t0


def read_stats(path: Path) -> list[dict]:
    rows: list[dict] = []
    cur: dict | None = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("frame:"):
                if cur is not None:
                    rows.append(cur)
                cur = {"t": 0.0}
                for part in line.split():
                    if part.startswith("pts_time:"):
                        cur["t"] = float(part.split(":", 1)[1])
            elif line.startswith("lavfi.signalstats.") and cur is not None:
                k, _, v = line.partition("=")
                k = k.split(".")[-1]
                if k in STAT_KEYS:
                    cur[k] = float(v)
    if cur is not None:
        rows.append(cur)
    return rows


def occluded(fr: dict, a) -> bool:
    if fr.get("YAVG", 255) >= a.mean_th:
        return False
    if fr.get("YMAX", 255) >= a.ymax_th:
        return False
    return True


def segments(rows: list[dict], a, frame_dur: float) -> list[dict]:
    runs: list[list[int]] = []
    run: list[int] | None = None
    for i, fr in enumerate(rows):
        if occluded(fr, a):
            if run is None:
                run = []
            run.append(i)
        elif run is not None and fr["t"] - rows[run[-1]]["t"] > a.gap:
            runs.append(run)
            run = None
    if run is not None:
        runs.append(run)
    out = []
    for idx in runs:
        span_start = rows[idx[0]]["t"]
        span_end = rows[idx[-1]]["t"] + frame_dur
        dur = span_end - span_start
        if dur < a.min_dur:
            continue
        members = [rows[k] for k in idx]
        mean = lambda k: sum(f.get(k, 0) for f in members) / len(members)
        span_frames = idx[-1] - idx[0] + 1
        out.append({
            "video": "",
            "start": round(span_start, 3),
            "end": round(span_end, 3),
            "duration": round(dur, 3),
            "mean_luma": round(mean("YAVG"), 2),
            "max_luma": round(max(f.get("YMAX", 0) for f in members), 1),
            "mean_spread": round(mean("YHIGH") - mean("YLOW"), 1),
            "mean_ydif": round(mean("YDIF"), 2),
            "occluded_frames": len(members),
            "gap_frames": span_frames - len(members),
        })
    return out


def analyze(video: Path, a) -> tuple[dict | None, float, str | None]:
    fd, stats = tempfile.mkstemp(prefix="sa33stats.", suffix=".txt")
    os.close(fd)
    try:
        p, dt = sample(video, a, Path(stats))
        if p.returncode != 0:
            return None, dt, p.stderr.decode(errors="replace")[-400:]
        rows = read_stats(Path(stats))
        if len(rows) > 1:
            frame_dur = rows[1]["t"] - rows[0]["t"] or (1.0 / 30)
        elif rows:
            frame_dur = 1.0 / a.fps if a.fps > 0 else 1.0 / 30
        else:
            frame_dur = 1.0 / 30
        segs = segments(rows, a, frame_dur)
        return {
            "video": str(video),
            "analyzed_frames": len(rows),
            "frame_rate": round(1.0 / frame_dur, 3),
            "raster": f"{a.w}x{a.h}",
            "rule": f"YAVG<{a.mean_th} and YMAX<{a.ymax_th}",
            "analyzed_from": str(video),
            "occluded_total": round(sum(s["duration"] for s in segs), 3),
            "segments": segs,
        }, dt, None
    finally:
        os.unlink(stats)


def merge_drops(segs: list[dict], duration: float, margin: float) -> list[tuple[float, float]]:
    drops = []
    for s in segs:
        a = max(0.0, s["start"] - margin)
        b = min(duration, s["end"] + margin)
        if b > a:
            drops.append((a, b))
    drops.sort()
    merged: list[list[float]] = []
    for a, b in drops:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def keep_intervals(drops: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    keeps = []
    cur = 0.0
    for a, b in drops:
        if a - cur >= MIN_KEEP:
            keeps.append((cur, a))
        cur = max(cur, b)
    if duration - cur >= MIN_KEEP:
        keeps.append((cur, duration))
    return keeps


def detect(video: Path, params: DetectParams = DetectParams(), *, source: Path | None = None,
           probe_source_path: Path | None = None) -> dict:
    """Detect occluded intervals in `video` and return one record dict.

    The record carries the raw `segments`, the merged drop intervals
    (`dropped_intervals`), the keep intervals (`keeps`), the source and kept/dropped
    durations, and `analyzed_from` — the file the statistics came from.

    Only segments at least `params.min_discard` seconds long become drops; every
    detected segment still counts toward `occluded_total`.

    Detection runs on the paired LRV proxy when `params.probe_source` is set, looked
    up next to `probe_source_path` (or `video` when that is None); it falls back to
    `video` itself when no proxy is found. `source` overrides the detection input
    outright. Durations are always probed from `video`.

    Raises DetectError when ffmpeg fails to produce statistics.
    """
    video = Path(video)
    if source is None:
        if params.probe_source:
            probe_target = Path(probe_source_path) if probe_source_path is not None else video
            source = find_lrv(probe_target)
        if source is None:
            source = video
    source = Path(source)
    res, elapsed, err = analyze(source, params)
    if res is None:
        raise DetectError(err or f"ffmpeg failed on {source}")
    duration = probe_duration(video)
    rec = dict(res)
    rec["video"] = str(video)
    rec["analyzed_from"] = str(source)
    rec["analyzed_seconds"] = round(elapsed, 3)
    for seg in rec["segments"]:
        seg["video"] = str(video)
    drop_segs = [s for s in rec["segments"] if s["duration"] >= params.min_discard]
    drops = merge_drops(drop_segs, duration, params.margin) if duration else []
    keeps = keep_intervals(drops, duration) if duration else []
    rec["duration"] = round(duration, 3) if duration else None
    rec["margin"] = params.margin
    rec["min_discard"] = params.min_discard
    rec["dropped_intervals"] = [[round(a, 3), round(b, 3)] for a, b in drops]
    rec["kept_duration"] = round(sum(e - s for s, e in keeps), 3)
    rec["dropped_duration"] = round(sum(e - s for s, e in drops), 3)
    rec["keeps"] = [[round(a, 3), round(b, 3)] for a, b in keeps]
    return rec


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def cut(video: Path, keeps: list[tuple[float, float]], out_path: Path) -> tuple[bool, str]:
    """Stream-copy each keep interval and concatenate. Returns (ok, message)."""
    if not keeps:
        return False, "entire clip judged occluded; no copy written"
    if out_path.exists():
        out_path.unlink()
    tmpdir = Path(tempfile.mkdtemp(prefix="sa33cut.", dir=str(out_path.parent)))
    try:
        chunks = []
        for i, (s, e) in enumerate(keeps):
            # -ss after -i (output seek): with -c copy ffmpeg starts at the first
            # keyframe at or after s, so a cut never keeps the occluded frames that an
            # input-side seek would drag in; the price is up to one GOP (~0.5 s) of
            # extra good footage dropped per cut.
            chunk = tmpdir / f"chunk{i:03d}.mp4"
            p = run([FFMPEG, "-v", "error", "-nostdin", "-i", str(video),
                     "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}", "-c", "copy", "-map", "0",
                     "-avoid_negative_ts", "make_zero", "-y", str(chunk)])
            if p.returncode != 0 or not chunk.exists() or chunk.stat().st_size == 0:
                return False, f"ffmpeg failed on keep {i} [{s:.3f},{e:.3f}]: " \
                              f"{p.stderr.decode(errors='replace')[-300:]}"
            chunks.append(chunk)
        list_path = tmpdir / "concat.txt"
        with open(list_path, "w") as fh:
            for c in chunks:
                fh.write(f"file '{c.name}'\n")
        p = run([FFMPEG, "-v", "error", "-nostdin", "-f", "concat", "-safe", "0",
                 "-i", str(list_path), "-c", "copy", "-y", str(out_path)])
        if p.returncode != 0 or not out_path.exists():
            return False, f"concat failed: {p.stderr.decode(errors='replace')[-300:]}"
        return True, f"{len(chunks)} chunk(s) concatenated"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def emit(rec: dict, a, fh) -> None:
    if a.format == "csv":
        w = csv.DictWriter(fh, fieldnames=SEG_FIELDS, extrasaction="ignore")
        for s in rec["segments"]:
            w.writerow(s)
    else:
        fh.write(json.dumps(rec) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--glob")
    ap.add_argument("--out-dir")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--probe-source", dest="probe_source", action="store_true",
                     default=True, help="detect on the paired LRV_*.lrv proxy (default)")
    src.add_argument("--no-probe-source", dest="probe_source", action="store_false",
                     help="detect on the original recording instead of the proxy")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--mean-th", type=float, default=60.0)
    ap.add_argument("--ymax-th", type=float, default=110.0)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--min-discard", type=float, default=30.0)
    ap.add_argument("--gap", type=float, default=0.6)
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=180)
    ap.add_argument("--format", choices=("json", "csv"), default="csv")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()

    vids = sorted(Path(p) for p in glob.glob(a.glob)) if a.glob else \
        ([Path(a.video)] if a.video else [])
    if not vids:
        ap.error("give a video or --glob")
    out_dir = Path(a.out_dir).expanduser() if a.out_dir else None
    if out_dir is None and not a.dry_run:
        ap.error("--out-dir is required unless --dry-run")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(a.out).expanduser() if a.out else (
        (out_dir / f"occlusion_report.{a.format}") if out_dir else None)
    fh = open(report_path, "w") if report_path else sys.stdout
    rc = 0
    try:
        if a.format == "csv":
            csv.DictWriter(fh, fieldnames=SEG_FIELDS).writeheader()
        params = DetectParams(
            margin=a.margin, mean_th=a.mean_th, ymax_th=a.ymax_th,
            min_dur=a.min_dur, min_discard=a.min_discard, gap=a.gap,
            fps=a.fps, w=a.w, h=a.h,
            probe_source=a.probe_source,
        )
        for v in vids:
            source = find_lrv(v) if a.probe_source else None
            if source is None:
                if a.probe_source:
                    print(f"{v.name}: no LRV proxy found, falling back to the original",
                          file=sys.stderr)
                source = v
            try:
                rec = detect(v, params, source=source)
            except DetectError as exc:
                print(f"{v}: ffmpeg failed: {exc}", file=sys.stderr)
                rc = 1
                continue
            keeps = [(s, e) for s, e in rec["keeps"]]
            rec["output"] = None
            rec["status"] = "dry-run" if a.dry_run else ""
            if not a.dry_run and out_dir is not None:
                out_path = out_dir / f"{v.stem}_cut{v.suffix}"
                ok, msg = cut(v, keeps, out_path)
                if ok:
                    rec["output"] = str(out_path)
                    rec["output_duration"] = probe_duration(out_path)
                    rec["status"] = msg
                else:
                    rec["status"] = msg
                    if keeps:
                        rc = 1
            emit(rec, a, fh)
            print(f"{v.name}: occluded={rec['occluded_total']}s in "
                  f"{len(rec['segments'])} seg(s), dropped={rec['dropped_duration']}s, "
                  f"kept={rec['kept_duration']}s, status={rec['status'] or 'ok'}"
                  + (f" wall={rec['analyzed_seconds']:.1f}s" if a.time else ""),
                  file=sys.stderr)
    finally:
        if report_path:
            fh.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
