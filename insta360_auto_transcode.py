#!/opt/homebrew/bin/python3
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

# insta360_occlusion_cut.py lives beside this script. Importing it keeps the occlusion
# rule and thresholds in exactly one place; this module only drives the cut and records
# the result. Both files still run standalone.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import insta360_occlusion_cut as occlusion  # noqa: E402
import media_remote_transcode as mrt  # noqa: E402

DEST_DIR = Path(__file__).resolve().parent
FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
FFPROBE = Path("/opt/homebrew/bin/ffprobe")
AV1AN = Path("/opt/homebrew/bin/av1an")
# The AV1 encode goes through the remote-transcode transport layer beside this script:
# its av1an subcommand uses the configured WSL worker when reachable, and falls
# back to this Mac's av1an otherwise. See media_remote_transcode.py.
TRANSPORT = Path(__file__).resolve().parent / "media_remote_transcode.py"
# 编码方式：av1an + SVT-AV1 固定 crf，体积目标取「成品 ≈ 源体积 25%」的普适参数。
# 采用统一参数。初次编码使用 CRF 52，体积超过上界时用 CRF 55 重试一次。
TARGET_CRF = 52
RETRY_CRF = 55
# 体积比 = 产物字节 / 源字节。目标 0.25，接受上界 0.28。
TARGET_SIZE_RATIO = 0.25
SIZE_RATIO_MAX = 0.28
# 成片三点 NEG 的下限：只作坏编码的保险（不过就不归档），不驱动重试、不参与选档。
# 下限取 70，以免误拒高难度画面的正常成片。
TARGET_FLOOR = 70.0
# 体积闸门：成片实测体积不超过编码输入（遮挡剪切后的文件）。
SIZE_GATE_RATIO = 1.0
AV1AN_PRESET = 6
AV1AN_TUNE = 5
# Insta360 保持 10-bit 像素格式。
AV1AN_PIX_FMT = "yuv420p10le"
# 远端执行的显式超时：不是编码预算，只用来防 av1an 挂住时永久持有锁。
# 给长素材保留足够的处理时间，每次尝试最多等待 24 小时。
DEFAULT_REMOTE_TIMEOUT = 24 * 60 * 60.0
# 同一素材连续失败这么多次、且每次错误同属一类，就判定为确定性失败并放弃重试。
# 计数以 source_size/source_mtime_ns 为界：源一变就重新计。
ABANDON_AFTER_ATTEMPTS = 5
VIDEO_NAME_RE = re.compile(r"^VID_.*\.mp4$", re.IGNORECASE)
# Extra metadata on a completed manifest item (occlusion record plus the VMAF tier that
# actually produced the output). Preserved verbatim when a later pass re-records an
# already-archived basename, so the fields are not lost on the skip path.
PRESERVED_ITEM_FIELDS = (
    "source_duration", "output_duration", "occluded_seconds", "dropped_seconds",
    "dropped_intervals", "probe_source", "discarded", "min_vmaf_used",
    "tier", "band_used", "neg_vmaf", "attempts", "pipeline", "size_ratio",
)
PYTHON = Path("/opt/homebrew/bin/python3")
HDR_COLOR_TRANSFERS = {"smpte2084", "arib-std-b67"}
HDR_COLOR_PRIMARIES = {"bt2020"}
HDR_COLOR_SPACES = {"bt2020nc", "bt2020c"}


@dataclass(frozen=True)
class Config:
    dest_dir: Path
    staging_dir: Path
    manifest_path: Path
    lock_path: Path
    log_path: Path
    transcode_worker: str = "auto"
    transcode_host: str | None = None
    size_gate_ratio: float = SIZE_GATE_RATIO
    remote_timeout: float = DEFAULT_REMOTE_TIMEOUT
    log_redaction: re.Pattern[str] | None = None

    @classmethod
    def from_dest(cls, dest: Path, *, transcode_worker: str = "auto",
                  transcode_host: str | None = None,
                  size_gate_ratio: float = SIZE_GATE_RATIO,
                  remote_timeout: float = DEFAULT_REMOTE_TIMEOUT,
                  log_redaction: re.Pattern[str] | None = None) -> "Config":
        dest = dest.expanduser()
        return cls(
            dest_dir=dest,
            staging_dir=dest / ".insta360_import_staging",
            manifest_path=dest / ".insta360_auto_transcode_manifest.json",
            lock_path=dest / ".insta360_auto_transcode.lock",
            log_path=dest / ".insta360_auto_transcode.log",
            transcode_worker=transcode_worker,
            transcode_host=transcode_host,
            size_gate_ratio=size_gate_ratio,
            remote_timeout=remote_timeout,
            log_redaction=log_redaction,
        )


@dataclass(frozen=True)
class ProbeResult:
    codec_name: str | None
    codec_tag_string: str | None
    bit_rate: int | None
    pix_fmt: str | None
    color_range: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None

    @property
    def bit_rate_mbps(self) -> float | None:
        if self.bit_rate is None:
            return None
        return round(self.bit_rate / 1_000_000, 2)

    @property
    def bit_depth(self) -> int | None:
        if self.pix_fmt is None:
            return None
        if "12" in self.pix_fmt:
            return 12
        if "10" in self.pix_fmt or self.pix_fmt in {"p010le", "p010be", "p210le", "p210be"}:
            return 10
        if "9" in self.pix_fmt:
            return 9
        return 8

    @property
    def is_hdr(self) -> bool:
        if self.color_transfer in HDR_COLOR_TRANSFERS:
            return True
        if (
            self.color_primaries in HDR_COLOR_PRIMARIES
            and self.color_space in HDR_COLOR_SPACES
            and (self.bit_depth or 0) >= 10
        ):
            return True
        return False

    @property
    def is_imported_output(self) -> bool:
        return self.codec_name in {"hevc", "av1"}

    @property
    def is_verified_output(self) -> bool:
        return self.codec_name == "av1" and self.codec_tag_string == "av01"


class TranscodeError(Exception):
    pass


class VerificationError(Exception):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def append_log(config: Config, message: str) -> None:
    if config.log_redaction:
        message = config.log_redaction.sub("[redacted]", message)
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    with config.log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"{utc_now()} {message}\n")


def ensure_base_paths(config: Config) -> None:
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    config.lock_path.parent.mkdir(parents=True, exist_ok=True)


def check_required_tools(config: Config) -> bool:
    required = (PYTHON, FFMPEG, FFPROBE, AV1AN)
    missing = [path for path in required if not path.is_file() or not os.access(path, os.X_OK)]
    if not missing:
        return True
    for path in missing:
        append_log(config, f"missing required executable: {path}")
    return False


def acquire_lock(config: Config):
    lock_file = config.lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        append_log(config, "another run is active; exiting")
        lock_file.close()
        return None
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"pid={os.getpid()} started_at={utc_now()}\n")
    lock_file.flush()
    return lock_file


def load_manifest(config: Config) -> dict[str, Any]:
    if not config.manifest_path.exists():
        return {"version": 1, "items": {}}
    try:
        with config.manifest_path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except Exception as exc:
        append_log(config, f"failed to load manifest; exiting: {exc}")
        raise
    if not isinstance(manifest, dict):
        raise ValueError("manifest root must be an object")
    if manifest.get("version") != 1:
        append_log(config, f"unsupported manifest version; exiting: {manifest.get('version')!r}")
        raise ValueError("unsupported manifest version")
    items = manifest.setdefault("items", {})
    if not isinstance(items, dict):
        raise ValueError("manifest items must be an object")
    return manifest


def save_manifest(config: Config, manifest: dict[str, Any]) -> None:
    tmp_path = config.manifest_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as tmp_file:
        json.dump(manifest, tmp_file, indent=2, sort_keys=True)
        tmp_file.write("\n")
    os.replace(tmp_path, config.manifest_path)


def stderr_tail(text: str, limit: int = 4000) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def parse_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def probe_video(path: Path) -> ProbeResult | None:
    result = subprocess.run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,codec_tag_string,bit_rate,pix_fmt,color_range,color_space,color_transfer,color_primaries",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    streams = payload.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    return ProbeResult(
        codec_name=stream.get("codec_name"),
        codec_tag_string=stream.get("codec_tag_string"),
        bit_rate=parse_int(stream.get("bit_rate")),
        pix_fmt=stream.get("pix_fmt"),
        color_range=stream.get("color_range"),
        color_space=stream.get("color_space"),
        color_transfer=stream.get("color_transfer"),
        color_primaries=stream.get("color_primaries"),
    )


def verify_output(output_path: Path, source_probe: ProbeResult | None = None) -> ProbeResult:
    probe = probe_video(output_path)
    if probe is None:
        raise VerificationError("ffprobe did not report a video stream")
    if not probe.is_verified_output:
        raise VerificationError(
            f"expected av1/av01, got codec_name={probe.codec_name!r} "
            f"codec_tag_string={probe.codec_tag_string!r}"
        )
    if source_probe is not None and source_probe.is_hdr and not probe.is_hdr:
        raise VerificationError(
            f"expected HDR output, got color_primaries={probe.color_primaries!r} "
            f"color_transfer={probe.color_transfer!r} color_space={probe.color_space!r} "
            f"pix_fmt={probe.pix_fmt!r}"
        )
    return probe


def is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=False))
    except ValueError:
        return False
    return True


def scan_candidates(scan_roots: list[Path], config: Config) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()
    dest_resolved = config.dest_dir.resolve(strict=False)

    for scan_root in scan_roots:
        scan_root = scan_root.expanduser()
        if not scan_root.exists():
            append_log(config, f"scan root missing; skipped: {scan_root}")
            continue
        scan_root_resolved = scan_root.resolve(strict=False)
        is_volumes_root = scan_root_resolved == Path("/Volumes")

        def onerror(error: OSError) -> None:
            append_log(config, f"scan error: {error.filename}: {error.strerror}")

        for root, dirs, files in os.walk(scan_root, onerror=onerror):
            root_path = Path(root)
            if is_inside(root_path, dest_resolved):
                dirs[:] = []
                continue

            pruned_dirs: list[str] = []
            for dirname in dirs:
                if dirname.startswith("."):
                    continue
                if dirname.endswith(".app"):
                    continue
                if is_volumes_root and root_path.resolve(strict=False) == scan_root_resolved and dirname == "Macintosh HD":
                    continue
                dir_path = root_path / dirname
                if is_inside(dir_path, dest_resolved):
                    continue
                pruned_dirs.append(dirname)
            dirs[:] = pruned_dirs

            for filename in files:
                if not VIDEO_NAME_RE.match(filename):
                    continue
                candidate = root_path / filename
                if is_inside(candidate, dest_resolved):
                    continue
                try:
                    if not candidate.is_file():
                        continue
                except OSError as exc:
                    append_log(config, f"candidate stat failed; skipped: {candidate}: {exc}")
                    continue
                key = str(candidate)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(candidate)
    candidates.sort(key=lambda path: str(path))
    return candidates


def wait_until_stable(source_path: Path, config: Config) -> os.stat_result | None:
    for attempt in range(12):
        try:
            first = source_path.stat()
        except FileNotFoundError:
            append_log(config, f"source disappeared; skipped: {source_path}")
            return None
        except OSError as exc:
            append_log(config, f"source stat failed; skipped: {source_path}: {exc}")
            return None
        time.sleep(5)
        try:
            second = source_path.stat()
        except FileNotFoundError:
            append_log(config, f"source disappeared; skipped: {source_path}")
            return None
        except OSError as exc:
            append_log(config, f"source stat failed; skipped: {source_path}: {exc}")
            return None
        if first.st_size == second.st_size and first.st_mtime_ns == second.st_mtime_ns:
            return second
        append_log(
            config,
            f"source changing; waiting: {source_path} "
            f"attempt={attempt + 1}/12 old_size={first.st_size} new_size={second.st_size}",
        )
    append_log(config, f"source still changing; skip this run: {source_path}")
    return None


def source_fields(source_path: Path, stat_result: os.stat_result) -> dict[str, Any]:
    return {
        "source_path": str(source_path),
        "source_size": stat_result.st_size,
        "source_mtime_ns": stat_result.st_mtime_ns,
    }

def quick_source_fields(
    source_path: Path,
    existing_item: dict[str, Any] | None,
) -> dict[str, Any]:
    try:
        return source_fields(source_path, source_path.stat())
    except OSError:
        existing_item = existing_item or {}
        source_size = existing_item.get("source_size")
        source_mtime_ns = existing_item.get("source_mtime_ns")
        if isinstance(source_size, int) and isinstance(source_mtime_ns, int):
            return {
                "source_path": existing_item.get("source_path") or str(source_path),
                "source_size": source_size,
                "source_mtime_ns": source_mtime_ns,
            }
        return {
            "source_path": str(source_path),
            "source_size": 0,
            "source_mtime_ns": 0,
        }


def fields_from_staged(staged_path: Path, existing_item: dict[str, Any] | None) -> dict[str, Any]:
    stat_result = staged_path.stat()
    existing_item = existing_item or {}
    size = existing_item.get("source_size")
    mtime_ns = existing_item.get("source_mtime_ns")
    if (
        isinstance(size, int)
        and isinstance(mtime_ns, int)
        and size == stat_result.st_size
        and mtime_ns == stat_result.st_mtime_ns
    ):
        return {
            "source_path": existing_item.get("source_path") or str(staged_path),
            "source_size": size,
            "source_mtime_ns": mtime_ns,
        }
    # 暂存内容与记录不符（新素材或被替换）：以暂存文件自身作为失败计数的基准，
    # 这样 source_size/source_mtime_ns 一变就会重新计数。
    return {
        "source_path": str(staged_path),
        "source_size": stat_result.st_size,
        "source_mtime_ns": stat_result.st_mtime_ns,
    }


def completed_manifest_item(
    fields: dict[str, Any],
    output_path: Path,
    probe: ProbeResult,
    occlusion_rec: dict[str, Any] | None = None,
    output_duration: float | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item = {
        "source_path": fields["source_path"],
        "source_size": fields["source_size"],
        "source_mtime_ns": fields["source_mtime_ns"],
        "output_path": str(output_path),
        "status": "completed",
        "output_video_mbps": probe.bit_rate_mbps,
        "completed_at": utc_now(),
    }
    if stats is not None:
        item.update(stats)
    if occlusion_rec is not None:
        item["source_duration"] = occlusion_rec["duration"]
        item["output_duration"] = output_duration
        item["occluded_seconds"] = occlusion_rec["occluded_total"]
        item["dropped_seconds"] = occlusion_rec["dropped_duration"]
        item["dropped_intervals"] = occlusion_rec["dropped_intervals"]
        item["probe_source"] = occlusion_rec["analyzed_from"]
    return item


def occluded_discarded_manifest_item(fields: dict[str, Any], occlusion_rec: dict[str, Any]) -> dict[str, Any]:
    """Record for a clip the occlusion rule judged entirely occluded: nothing archived."""
    return {
        "source_path": fields["source_path"],
        "source_size": fields["source_size"],
        "source_mtime_ns": fields["source_mtime_ns"],
        "output_path": None,
        "status": "completed",
        "discarded": "occluded",
        "source_duration": occlusion_rec["duration"],
        "output_duration": 0.0,
        "occluded_seconds": occlusion_rec["occluded_total"],
        "dropped_seconds": occlusion_rec["dropped_duration"],
        "dropped_intervals": occlusion_rec["dropped_intervals"],
        "probe_source": occlusion_rec["analyzed_from"],
        "completed_at": utc_now(),
    }


def discarded_occluded_item(manifest: dict[str, Any], basename: str) -> dict[str, Any] | None:
    """Return the manifest entry if this basename was already discarded as fully occluded."""
    item = manifest["items"].get(basename)
    if isinstance(item, dict) and item.get("status") == "completed" and item.get("discarded") == "occluded":
        return item
    return None


def delete_staged_source(config: Config, staged_path: Path) -> bool:
    try:
        staged_path.unlink()
    except OSError as exc:
        append_log(config, f"failed to delete staged source: {staged_path}: {exc}")
        return False
    append_log(config, f"deleted staged source: {staged_path}")
    return True


def failed_manifest_item(fields: dict[str, Any], output_path: Path, error: str) -> dict[str, Any]:
    return {
        "source_path": fields["source_path"],
        "source_size": fields["source_size"],
        "source_mtime_ns": fields["source_mtime_ns"],
        "output_path": str(output_path),
        "status": "failed",
        "error": error,
    }


def normalized_error_signature(error: str) -> str:
    """把错误里最有信息量的一行归一成稳定签名，便于跨轮比较。

    尾行常常是 `MRT-MS=...`、分隔线之类的噪声，所以优先取最后一条带错误关键词的
    行；再去掉时间戳、临时目录随机名与数字。
    """
    lines = [line.strip() for line in (error or "").splitlines() if line.strip()]
    marker = re.compile(r"(?i)\b(error|failed|failure|invalid|cannot|unable)\b|错误|失败")
    line = ""
    for candidate in reversed(lines):
        if marker.search(candidate):
            line = candidate
            break
    if not line:
        line = lines[-1] if lines else ""
    line = re.sub(r"^\[[^\]]*\]\s*", "", line)
    line = re.sub(r"\b[0-9a-f]{8,}\b", "#", line, flags=re.IGNORECASE)
    line = re.sub(r"\d+(?:\.\d+)?", "#", line)
    return line[:160]


def error_category(error: str) -> str:
    """把失败归到稳定的类别；同一类别连续失败才会触发放弃。"""
    lowered = (error or "").lower()
    if lowered.startswith("quality gate"):
        return "av1an-quality"
    if lowered.startswith("size gate"):
        return "av1an-size"
    if "超时" in lowered or "timeout" in lowered:
        return "timeout"
    if "av1an" in lowered:
        return "av1an:" + normalized_error_signature(error)
    if "ssh" in lowered or "transport" in lowered or "远端" in lowered or "wsl" in lowered:
        return "transport"
    if (
        "verification" in lowered or "did not report" in lowered or "expected av1" in lowered
        or "structural check" in lowered or "remux" in lowered or "libvmaf" in lowered
        or "ffprobe" in lowered or "no video stream" in lowered
    ):
        return "verification"
    return "other:" + normalized_error_signature(error)


def abandoned_item(
    manifest: dict[str, Any],
    basename: str,
    fields: dict[str, Any],
) -> dict[str, Any] | None:
    """源未变化时返回已放弃的条目；源码变化（size 或 mtime）后不再算放弃。"""
    item = manifest["items"].get(basename)
    if not isinstance(item, dict):
        return None
    if item.get("status") != "failed" or not item.get("abandoned"):
        return None
    if item.get("source_size") != fields.get("source_size"):
        return None
    if item.get("source_mtime_ns") != fields.get("source_mtime_ns"):
        return None
    return item


def mark_failed(
    config: Config,
    manifest: dict[str, Any],
    basename: str,
    fields: dict[str, Any],
    output_path: Path,
    error: str,
    dry_run: bool,
) -> None:
    if dry_run:
        append_log(config, f"dry-run: would mark failed: {basename}: {error}")
        return
    existing = manifest["items"].get(basename)
    category = error_category(error)
    attempts = 1
    consecutive = 1
    if (
        isinstance(existing, dict)
        and existing.get("status") == "failed"
        and existing.get("source_size") == fields["source_size"]
        and existing.get("source_mtime_ns") == fields["source_mtime_ns"]
    ):
        attempts = int(existing.get("attempts") or 0) + 1
        if existing.get("last_error_category") == category:
            consecutive = int(existing.get("consecutive_failures") or 0) + 1
    abandoned = consecutive >= ABANDON_AFTER_ATTEMPTS
    item = failed_manifest_item(fields, output_path, error)
    item.update({
        "attempts": attempts,
        "consecutive_failures": consecutive,
        "last_error": error,
        "last_error_category": category,
        "abandoned": abandoned,
        "failed_at": utc_now(),
    })
    manifest["items"][basename] = item
    save_manifest(config, manifest)
    if abandoned:
        append_log(
            config,
            f"abandoned: {basename}: category={category} "
            f"consecutive_failures={consecutive} attempts={attempts}; "
            f"source unchanged, will not retry",
        )
    else:
        append_log(
            config,
            f"failed: {basename}: attempts={attempts} consecutive_failures={consecutive} "
            f"category={category}: {error}",
        )


def archived_record_for(item: Any, fields: dict[str, Any], output_path: Path) -> bool:
    """manifest 记录是否已经说明「同一份源、同一个归档文件已存在」。

    只读记录，不碰归档文件：归档目录改成仅云端（#29）后，打开归档文件会把它下载回本机，
    插卡时整批打开就把整批下载回来。source_size/source_mtime_ns 必须一致，源变了就不算。
    """
    return (
        isinstance(item, dict)
        and item.get("status") == "completed"
        and isinstance(item.get("output_path"), str)
        and Path(item["output_path"]).name == output_path.name
        and item.get("source_size") == fields.get("source_size")
        and item.get("source_mtime_ns") == fields.get("source_mtime_ns")
    )


def existing_output_is_imported(
    config: Config,
    manifest: dict[str, Any],
    basename: str,
    fields: dict[str, Any],
    output_path: Path,
    dry_run: bool,
) -> bool:
    # 先查 manifest 记录，只用 stat 看文件在不在；记录缺失或过期时才 ffprobe，
    # 而且只探测 this 一个归档文件，不扫归档目录。
    existing = manifest["items"].get(basename)
    if archived_record_for(existing, fields, output_path) and output_path.exists():
        append_log(config, f"destination already archived (manifest record); skipped: {basename}")
        return True
    if not output_path.exists():
        return False
    probe = probe_video(output_path)
    if probe is not None and probe.is_imported_output:
        append_log(
            config,
            f"destination basename already exists as {probe.codec_name}; skipped: {basename} "
            f"（manifest 记录缺失或与源不符，仅探测这一个文件）",
        )
        if not dry_run:
            item = completed_manifest_item(fields, output_path, probe)
            # 只在旧的记录本身是 completed 时保留它的附加字段：failed 记录里的 attempts
            # 是失败轮次计数，含义与成片记录里的编码尝试次数不同，不能带过来。
            if isinstance(existing, dict) and existing.get("status") == "completed":
                for key in PRESERVED_ITEM_FIELDS:
                    if key in existing:
                        item[key] = existing[key]
            manifest["items"][basename] = item
            save_manifest(config, manifest)
        return True
    error = "destination exists but is not HEVC or AV1; skipped"
    append_log(config, f"{error}: {output_path}")
    if not dry_run:
        manifest["items"][basename] = failed_manifest_item(fields, output_path, error)
        save_manifest(config, manifest)
    return True


def copy_to_staging(source_path: Path, staging_path: Path, config: Config) -> None:
    config.staging_dir.mkdir(parents=True, exist_ok=True)
    copying_path = config.staging_dir / f"{source_path.name}.copying"
    if copying_path.exists():
        copying_path.unlink()
    append_log(config, f"copying to staging: {source_path} -> {staging_path}")
    try:
        shutil.copy2(source_path, copying_path)
        os.replace(copying_path, staging_path)
    except Exception:
        if copying_path.exists():
            copying_path.unlink()
        raise


# ffprobe 的色彩名 -> AV1 序列头的 H.273 码值（照 fidelity 的 COLOR_CODES，补上 PQ/HLG）。
COLOR_CODES = {
    "color_primaries": ("color_primaries", {"bt709": 1, "bt470bg": 5, "smpte170m": 6, "bt2020": 9}),
    "color_transfer": ("transfer_characteristics", {
        "bt709": 1, "smpte170m": 6, "bt2020-10": 14, "smpte2084": 16, "arib-std-b67": 18}),
    "color_space": ("matrix_coefficients", {
        "bt709": 1, "bt470bg": 5, "smpte170m": 6, "bt2020nc": 9, "bt2020c": 10}),
}


def color_bsf(source_probe: ProbeResult) -> str | None:
    """把源已知的色标写进 AV1 序列头（av1_metadata 位流滤镜，重封装时写入）。

    色标不交给编码器：av1an 的探测参考是无标记的 y4m 管道，给编码器带标记会让
    libvmaf 对参考做一次矩阵转换、分数低约 2 分。SDR 也写已知的 primaries/trc/space，
    HDR 沿用原来的取值与非法值回落。av1_metadata 同时更新流的色标字段，MP4 容器里
    因此也能读到。
    """
    if source_probe.is_hdr:
        color_range = source_probe.color_range if source_probe.color_range in {"pc", "tv"} else "tv"
        color_space = source_probe.color_space if source_probe.color_space in HDR_COLOR_SPACES else "bt2020nc"
        color_transfer = (
            source_probe.color_transfer
            if source_probe.color_transfer in HDR_COLOR_TRANSFERS
            else "smpte2084"
        )
        color_primaries = (
            source_probe.color_primaries
            if source_probe.color_primaries in HDR_COLOR_PRIMARIES
            else "bt2020"
        )
        stream = {
            "color_range": color_range,
            "color_space": color_space,
            "color_transfer": color_transfer,
            "color_primaries": color_primaries,
        }
    else:
        stream = {
            "color_range": source_probe.color_range if source_probe.color_range in {"pc", "tv"} else "pc",
            "color_space": source_probe.color_space,
            "color_transfer": source_probe.color_transfer,
            "color_primaries": source_probe.color_primaries,
        }
    args = [
        f"{name}={codes[stream[key]]}"
        for key, (name, codes) in COLOR_CODES.items()
        if stream.get(key) in codes
    ]
    if stream.get("color_range") in ("tv", "pc"):
        args.append(f"color_range={stream['color_range']}")
    return "av1_metadata=" + ":".join(args) if args else None


def probe_media(path: Path, *, packets: bool = False) -> dict[str, Any]:
    """ffprobe 的完整流/容器信息；packets=True 时顺带数包（音轨包数校验要用）。"""
    argv = [str(FFPROBE), "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    if packets:
        argv.append("-count_packets")
    argv.append(str(path))
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if result.returncode != 0:
        raise VerificationError(f"ffprobe failed on {path}: {stderr_tail(result.stderr)}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"ffprobe output was not JSON on {path}: {exc}") from exc


def first_video(info: dict[str, Any]) -> dict[str, Any]:
    for stream in info.get("streams") or []:
        if stream.get("codec_type") == "video":
            return stream
    raise VerificationError("ffprobe reported no video stream")


def stream_rotation(stream: dict[str, Any]) -> float:
    for side in stream.get("side_data_list") or []:
        value = side.get("rotation")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def display_dims(stream: dict[str, Any]) -> tuple[int, int]:
    """显示尺寸：display matrix 转 90/270 度时交换栅格宽高（与传输层同一口径）。"""
    width, height = int(stream["width"]), int(stream["height"])
    if abs(stream_rotation(stream)) % 180 == 90:
        return height, width
    return width, height


def run_ffmpeg(argv: list[str], label: str, config: Config) -> None:
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if result.returncode != 0:
        if result.stderr.strip():
            append_log(config, f"{label}: {stderr_tail(result.stderr)}")
        raise VerificationError(f"{label} failed: {stderr_tail(result.stderr)}")


def av1an_argv(encode_input: Path, av1an_output: Path, debug_log: Path, config: Config,
               crf: int) -> list[str]:
    """拼出传输层 av1an 子命令的 argv。

    视频参数只有固定的 preset/tune/crf（tune 5 是 VMAF 调优，只支持 CRF 率控），像素
    格式换成 Insta360 的 10-bit；不做逐块目标质量探测。传输层负责把输入传到 WSL、
    在那边跑 av1an、再把产物取回，本机只做验收。
    """
    video_params = f"--preset {AV1AN_PRESET} --tune {AV1AN_TUNE} --crf {crf} --lp 4"
    av1an_args = [
        "-e", "svt-av1",
        "-v", video_params,
        "--pix-format", AV1AN_PIX_FMT,
        "-m", "hybrid", "-c", "mkvmerge", "-w", "3",
        "--cache-mode", "temp",
        "--extra-split-sec", "10",
        "-n",
        "--sc-downscale-height", "360", "--sc-method", "fast",
        "--log-file", str(debug_log),
    ]
    argv = [
        str(PYTHON), str(TRANSPORT), "av1an",
        "--input", str(encode_input),
        "--output", str(av1an_output),
        "--worker", config.transcode_worker,
        "--remote-timeout", f"{config.remote_timeout:g}",
    ]
    if config.transcode_host:
        argv += ["--wsl-host", config.transcode_host]
    # 用 --arg=VALUE 形式：av1an 参数常以 '-' 开头，分开传会被 argparse 当选项。
    for arg in av1an_args:
        argv.append("--arg=" + str(arg))
    return argv


def run_av1an(config: Config, encode_input: Path, av1an_output: Path, debug_log: Path,
              crf: int, label: str) -> None:
    append_log(
        config,
        f"av1an encode ({label}): {encode_input} -> {av1an_output} "
        f"target=crf{crf} worker={config.transcode_worker} "
        f"pix_fmt={AV1AN_PIX_FMT} preset={AV1AN_PRESET} tune={AV1AN_TUNE} "
        f"remote_timeout={config.remote_timeout:g}s",
    )
    env = os.environ.copy()
    env["PATH"] = str(FFMPEG.parent) + os.pathsep + env.get("PATH", os.defpath)
    argv = av1an_argv(encode_input, av1an_output, debug_log, config, crf)
    try:
        result = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env,
            timeout=config.remote_timeout + 1800,
        )
    except subprocess.TimeoutExpired as exc:
        raise TranscodeError(
            f"av1an 超时（远端上限 {config.remote_timeout:g}s，含传输缓冲）"
        ) from exc
    for output in (result.stdout, result.stderr):
        if output.strip():
            append_log(config, f"av1an: {output.strip()}")
    if result.returncode != 0:
        raise TranscodeError(
            stderr_tail(result.stderr) or f"av1an transport exited with {result.returncode}"
        )


def remux_av1(config: Config, av1an_output: Path, encode_input: Path, dest_path: Path,
              source_probe: ProbeResult) -> None:
    """把 av1an 的视频与编码输入的音轨重封装成 MP4，并写色标。

    音轨从编码输入（遮挡剪切后的文件）直接复制；map_metadata=0 只取 av1an 产物这一路
    的容器元数据，不把源上的显示矩阵带进来（像素里的旋转已经烘焙，叠加会转两次）。
    """
    bsf = color_bsf(source_probe)
    argv = [
        str(FFMPEG), "-hide_banner", "-v", "error", "-nostdin",
        "-i", str(av1an_output), "-i", str(encode_input),
        "-map", "0:v:0", "-map", "1:a?", "-c", "copy",
    ]
    if bsf:
        argv += ["-bsf:v", bsf]
    argv += [
        "-map_metadata", "0", "-map_chapters", "-1",
        "-tag:v:0", "av01",
        "-movflags", "+faststart",
        "-video_track_timescale", "60000",
        "-n", str(dest_path),
    ]
    run_ffmpeg(argv, f"remux {dest_path.name}", config)


def encode_input_profile(encode_input: Path) -> dict[str, Any]:
    """编码输入的尺寸、帧率、时长与每像素比特数：选目标带与抽样点要用。"""
    info = probe_media(encode_input)
    stream = first_video(info)
    fps = float(Fraction(str(stream["r_frame_rate"])))
    if fps <= 0:
        raise VerificationError(f"ffprobe reported a non-positive frame rate for {encode_input}")
    frames = parse_int(stream.get("nb_frames"))
    duration = None
    for candidate in (stream.get("duration"), (info.get("format") or {}).get("duration")):
        try:
            duration = float(candidate)
            break
        except (TypeError, ValueError):
            continue
    if duration is None and frames:
        duration = frames / fps
    if duration is None:
        raise VerificationError(f"cannot determine the duration of {encode_input}")
    width, height = int(stream["width"]), int(stream["height"])
    audio_bps = sum(
        parse_int(s.get("bit_rate")) or 0
        for s in info.get("streams") or []
        if s.get("codec_type") == "audio"
    )
    video_bps = parse_int(stream.get("bit_rate"))
    if not video_bps:
        container_bps = parse_int((info.get("format") or {}).get("bit_rate"))
        if container_bps:
            video_bps = max(container_bps - audio_bps, 0)
    bpp = video_bps / (width * height * fps) if video_bps and fps > 0 else None
    return {
        "info": info,
        "stream": stream,
        "fps": fps,
        "frames": frames,
        "duration": duration,
        "width": width,
        "height": height,
        "video_bps": video_bps,
        "bits_per_pixel": bpp,
        "sample_points": [
            max(0.0, min(duration - 4.0, round(duration * fraction * fps) / fps))
            for fraction in (0.1, 0.5, 0.9)
        ],
    }


def structural_checks(output: Path, encode_input: Path, config: Config, label: str) -> dict[str, Any]:
    """结构校验：编码/显示尺寸、帧数 ±2、音轨包数相等、时长容差。

    比的是**编码输入**（遮挡剪切后的文件），不是卡上原件：成片时长等于剪切后的
    时长，拿原件比会必然不符。
    """
    out = probe_media(output, packets=True)
    src = probe_media(encode_input, packets=True)
    outv, srcv = first_video(out), first_video(src)
    if outv.get("codec_name") != "av1":
        raise VerificationError(
            f"structural check: output codec {outv.get('codec_name')!r}, expected av1"
        )
    if display_dims(outv) != display_dims(srcv):
        raise VerificationError(
            f"structural check: display size {display_dims(outv)} != input {display_dims(srcv)}"
        )
    frames_in = int(srcv["nb_read_packets"])
    frames_out = int(outv["nb_read_packets"])
    diff = frames_out - frames_in
    if abs(diff) > 2:
        raise VerificationError(f"structural check: frame count {frames_out} vs input {frames_in}")
    audio_in = [
        (s.get("codec_name"), int(s["nb_read_packets"]))
        for s in src.get("streams") or [] if s.get("codec_type") == "audio"
    ]
    audio_out = [
        (s.get("codec_name"), int(s["nb_read_packets"]))
        for s in out.get("streams") or [] if s.get("codec_type") == "audio"
    ]
    if audio_in != audio_out:
        raise VerificationError(f"structural check: audio streams {audio_out} != input {audio_in}")
    fps = Fraction(str(srcv["r_frame_rate"]))
    frame_seconds = float(1 / fps)
    out_video_seconds = float(outv.get("duration") or out["format"]["duration"])
    in_video_seconds = float(srcv.get("duration") or src["format"]["duration"])
    if abs(out_video_seconds - in_video_seconds) > frame_seconds * (1 + abs(diff)) + 0.002:
        raise VerificationError(
            f"structural check: video duration {out_video_seconds} vs input {in_video_seconds}"
        )
    if abs(float(out["format"]["duration"]) - float(src["format"]["duration"])) > 0.06 + abs(diff) / float(fps):
        raise VerificationError(
            f"structural check: container duration {out['format']['duration']} "
            f"vs input {src['format']['duration']}"
        )
    append_log(
        config,
        f"structural checks passed ({label}): frames {frames_in}->{frames_out} ({diff:+d}) "
        f"audio={audio_out} video_seconds={out_video_seconds:.3f}",
    )
    return {"frames": frames_out, "frame_diff": diff, "audio": audio_out}


def filtergraph_quote(value: str) -> str:
    """filtergraph 的选项值加单引号：iCloud 路径带空格，不加引号会被当成下一个选项。"""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def score_clip(dist: Path, ref: Path, log_path: Path, config: Config,
               start: float | None = None, seconds: int | None = None,
               offset: int = 0) -> dict[str, Any]:
    """一段的 NEG VMAF；offset 是 ±帧的偏移，用来补偿一次重复或丢帧。"""
    fps = Fraction(str(first_video(probe_media(ref))["r_frame_rate"]))
    argv = [str(FFMPEG), "-hide_banner", "-v", "error", "-nostdin", "-threads", "4"]
    for path in (dist, ref):
        if start is not None:
            # 容器时间戳按毫秒取整，早一点起跳让两路都留住同一帧。
            argv += ["-ss", f"{max(0, start - .005):.6f}"]
        if seconds is not None:
            argv += ["-t", str(seconds)]
        argv += ["-i", str(path)]

    def index_expr(shift: int) -> str:
        return f"(N+{shift})*{fps.denominator}/({fps.numerator}*TB)"

    # 按帧号对齐；两路的色标都清空，免得 libvmaf 自己插矩阵转换、分数低约 2 分。
    same = "setparams=range=tv:colorspace=unknown:color_primaries=unknown:color_trc=unknown"
    # 只用 NEG 模型：本机 ffmpeg 9.0.2 的 libvmaf 不接受 model 值里的 "name=" 语法
    # （多模型写法只保留第一个），而验收指标就是 NEG，标准模型只作参考，故不另跑一趟。
    model = "model=version=vmaf_v0.6.1neg"
    graph = (
        f"[0:v]settb=AVTB,setpts={index_expr(max(offset, 0))},{same}[d];"
        f"[1:v]settb=AVTB,setpts={index_expr(max(-offset, 0))},{same}[r];"
        f"[d][r]libvmaf=n_threads=4:{model}:log_fmt=json:log_path={filtergraph_quote(str(log_path))}"
    )
    run_ffmpeg(argv + ["-an", "-filter_complex", graph, "-f", "null", "-"], "libvmaf", config)
    payload = json.loads(log_path.read_text())
    pooled = payload["pooled_metrics"]["vmaf"]
    return {
        "mean": float(pooled["mean"]),
        "min": float(pooled["min"]),
        "frames": len(payload["frames"]),
    }


def score_output(output: Path, encode_input: Path, config: Config, basename: str,
                 points: list[float], label: str) -> tuple[float, list[float], list[int]]:
    """成片三点 NEG 复核：10%/50%/90% 各 4 秒，逐点搜 ±2 帧偏移取最高，按帧数加权。"""
    checks: list[float] = []
    offsets: list[int] = []
    details: list[dict[str, Any]] = []
    config.staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        for index, start in enumerate(points):
            best: tuple[int, dict[str, Any]] | None = None
            for offset in (-2, -1, 0, 1, 2):
                log_path = config.staging_dir / f"{basename}.neg-{label}-{index}-{offset}.json"
                candidate = score_clip(output, encode_input, log_path, config,
                                       start=start, seconds=4, offset=offset)
                if best is None or candidate["mean"] > best[1]["mean"]:
                    best = (offset, candidate)
            assert best is not None
            offsets.append(best[0])
            checks.append(best[1]["mean"])
            details.append(best[1])
    finally:
        for stale in config.staging_dir.glob(f"{basename}.neg-{label}-*.json"):
            stale.unlink(missing_ok=True)
    total_frames = sum(detail["frames"] for detail in details)
    if total_frames <= 0:
        raise VerificationError("three-point NEG review scored no frames")
    mean = sum(detail["mean"] * detail["frames"] for detail in details) / total_frames
    append_log(
        config,
        f"three-point NEG ({label}): mean={mean:.3f} "
        f"points={[round(check, 3) for check in checks]} offsets={offsets} frames={total_frames}",
    )
    return mean, [round(check, 3) for check in checks], offsets


def encode_attempt(config: Config, basename: str, encode_input: Path, dest_path: Path,
                   source_probe: ProbeResult, profile: dict[str, Any],
                   crf: int, size_basis: int, index: int) -> dict[str, Any]:
    """一次完整尝试：av1an 固定 crf 编码 -> 重封装写色标 -> 结构校验 -> 三点 NEG 复核。

    `size_basis` 是体积比的分母（源字节），`ratio` 是相对编码输入的旧口径，
    只为兼容 manifest 里旧记录的语义。
    """
    label = f"attempt{index}"
    av1an_output = config.staging_dir / f"{basename}.av1an{index}.mkv"
    debug_log = config.staging_dir / f"{basename}.av1an{index}.debug.log"
    for stale in (av1an_output, dest_path):
        stale.unlink(missing_ok=True)
    try:
        run_av1an(config, encode_input, av1an_output, debug_log, crf, label)
        remux_av1(config, av1an_output, encode_input, dest_path, source_probe)
        structural = structural_checks(dest_path, encode_input, config, label)
        mean, checks, offsets = score_output(dest_path, encode_input, config, basename,
                                             profile["sample_points"], label)
        size = dest_path.stat().st_size
        input_size = encode_input.stat().st_size
        attempt = {
            "index": index,
            "target": f"crf{crf}",
            "crf": crf,
            "path": dest_path,
            "size": size,
            "input_size": input_size,
            "ratio": size / input_size,
            "source_ratio": size / size_basis,
            "mean": mean,
            "samples": checks,
            "offsets": offsets,
            "structural": structural,
        }
        append_log(
            config,
            f"attempt {index}: target={attempt['target']} size={size} input_size={input_size} "
            f"ratio={attempt['ratio']:.4f} source_ratio={attempt['source_ratio']:.4f} "
            f"neg={mean:.3f}",
        )
        debug_log.unlink(missing_ok=True)
        return attempt
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        av1an_output.unlink(missing_ok=True)


def encode_target_quality(config: Config, basename: str, encode_input: Path,
                          part_output: Path, source_probe: ProbeResult,
                          source_size: int | None = None) -> dict[str, Any]:
    """固定 crf 编码：先 crf 52 编一遍，体积越出上界只补一遍 crf 55。

    体积比按「产物字节 / 源字节」计（`source_size`；缺失时退回编码输入，即遮挡剪切
    后的文件）。判据如下：
    - 体积比 ≤ SIZE_RATIO_MAX（0.28）且成片 NEG ≥ TARGET_FLOOR（70）：单遍直接采用。
      这正是旧口径的缺陷所在：旧提前退出比较的是探测带上界 86，而成片天生高 4-6 分，
      条件恒不成立，每条都白编第二遍。
      NEG 下限用于拒绝明显异常的成片。
    - 第一遍体积比 > 0.28：确定性补一遍 RETRY_CRF（55），不探测、不二分、不扫曲线。
    - 采用时在「体积比 ≤ size_gate_ratio（1.0）且 NEG ≥ 下限」的尝试里取体积最小的。
    两次都不满足时按原因降级取最小：先在有质量的那次里取，再退到全部；仍然越界就
    上抛，交给调用方的有限重试与 5 次同类放弃。
    """
    profile = encode_input_profile(encode_input)
    bpp = profile["bits_per_pixel"]
    floor = TARGET_FLOOR
    input_size = encode_input.stat().st_size
    size_limit = input_size * config.size_gate_ratio
    source_based = bool(source_size and source_size > 0)
    size_basis = source_size if source_based else input_size
    append_log(
        config,
        f"encode plan: {basename} crf={TARGET_CRF} retry_crf={RETRY_CRF} floor={floor} "
        f"bpp={'n/a' if bpp is None else f'{bpp:.5f}'} "
        f"size_basis={'source' if source_based else 'input'} basis_bytes={size_basis} "
        f"size_target={TARGET_SIZE_RATIO:.2f} size_max={SIZE_RATIO_MAX:.2f} "
        f"size_limit={size_limit:.0f} frames={profile['frames']} fps={profile['fps']:.4f} "
        f"duration={profile['duration']:.3f}",
    )
    attempts: list[dict[str, Any]] = []
    crf = TARGET_CRF
    for index in range(2):
        attempt = encode_attempt(
            config, basename, encode_input,
            config.staging_dir / f"{basename}.part{index}.mp4",
            source_probe, profile, crf, size_basis, index,
        )
        attempts.append(attempt)
        if attempt["mean"] >= floor and attempt["source_ratio"] <= SIZE_RATIO_MAX:
            break
        if index == 0 and attempt["source_ratio"] > SIZE_RATIO_MAX:
            crf = RETRY_CRF
            append_log(
                config,
                f"retry: size ratio {attempt['source_ratio']:.4f} above "
                f"{SIZE_RATIO_MAX:.2f}; next crf{crf} (one deterministic retry)",
            )
            continue
        break
    valid = [a for a in attempts if a["mean"] >= floor and a["size"] <= size_limit]
    if valid:
        best = min(valid, key=lambda a: a["size"])
    else:
        qualified = [a for a in attempts if a["mean"] >= floor]
        best = min(qualified or attempts, key=lambda a: a["size"])
    for stale in attempts:
        if stale is not best:
            stale["path"].unlink(missing_ok=True)
    if best["mean"] < floor:
        best["path"].unlink(missing_ok=True)
        raise TranscodeError(
            f"quality gate: 成片 NEG {best['mean']:.3f} 低于下限 {floor}"
            f"（两次尝试 {[round(a['mean'], 3) for a in attempts]}）"
        )
    if best["size"] > size_limit:
        best["path"].unlink(missing_ok=True)
        raise TranscodeError(
            f"size gate: 成片 {best['size']} 字节超过上限 {size_limit:.0f} 字节"
            f"（比 {best['ratio']:.4f}，输入 {input_size} 字节）"
        )
    if best["path"] != part_output:
        part_output.unlink(missing_ok=True)
        os.replace(best["path"], part_output)
    if best["source_ratio"] > SIZE_RATIO_MAX:
        append_log(
            config,
            f"size note: {basename} source_ratio={best['source_ratio']:.4f} still above "
            f"{SIZE_RATIO_MAX:.2f} after crf{RETRY_CRF}; taking the smallest gated attempt",
        )
    append_log(
        config,
        f"encode chosen: {basename} target={best['target']} attempts={len(attempts)} "
        f"size={best['size']} ratio={best['ratio']:.4f} "
        f"source_ratio={best['source_ratio']:.4f} neg={best['mean']:.3f}",
    )
    return {
        "tier": "crf",
        "band_used": best["target"],
        "neg_vmaf": round(best["mean"], 3),
        "attempts": len(attempts),
        "pipeline": "av1an",
        "size_ratio": round(best["ratio"], 4),
        "source_ratio": round(best["source_ratio"], 4),
        "neg_points": best["samples"],
        "bits_per_pixel": None if bpp is None else round(bpp, 5),
    }


def retime_cut_video(cut_path: Path, dest_path: Path, config: Config) -> Path:
    """把遮挡剪切产物的视频时间轴重排成无洞的固定帧率，供 av1an 编码。

    occlusion.cut 是逐段 stream copy 再 concat，拼接点上会留下一两帧的空洞
    （实测 54.7ms：分段各短一两帧）。av1an 的 hybrid 分块按帧数切管道，遇到这种
    时间轴会以 `Failed to read y4m frame delimiter` 失败（已复现）。这里用 setts
    位流滤镜只重排时间戳、不重编码：保留的帧、画面内容与音轨都不变，只是把视频
    帧按固定帧率从 0 编号。返回重排后的路径。
    """
    info = probe_media(cut_path, packets=True)
    stream = first_video(info)
    fps = Fraction(str(stream["r_frame_rate"]))
    try:
        time_base = Fraction(str(stream["time_base"]))
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise VerificationError(f"cannot read the time base of {cut_path}: {exc}") from exc
    if fps <= 0 or time_base <= 0:
        raise VerificationError(f"cannot derive a frame tick count for {cut_path}")
    # 每帧的刻度 = 帧时长 / 时基；相机 50fps（time_base 1/50000 -> 1000）与 29.97fps
    # （1/30000 -> 1001）都整除。时基不整除时四舍五入会带来累积漂移，这里算出来核对。
    exact_ticks = Fraction(1, 1) / fps / time_base
    ticks = round(exact_ticks)
    if ticks <= 0:
        raise VerificationError(f"cannot derive a frame tick count for {cut_path}")
    run_ffmpeg([
        str(FFMPEG), "-hide_banner", "-v", "error", "-nostdin",
        "-i", str(cut_path), "-map", "0", "-c", "copy",
        "-bsf:v", f"setts=pts=N*{ticks}:duration={ticks}",
        "-y", str(dest_path),
    ], f"retime {dest_path.name}", config)
    before = int(stream["nb_read_packets"])
    after_info = probe_media(dest_path, packets=True)
    after_stream = first_video(after_info)
    after = int(after_stream["nb_read_packets"])
    if before != after:
        raise VerificationError(
            f"retime changed the frame count of {cut_path.name}: {before} -> {after}"
        )
    retimed_seconds = float(after_stream.get("duration") or after_info["format"]["duration"])
    drift = abs(retimed_seconds - after / float(fps))
    append_log(
        config,
        f"retimed cut timeline: {cut_path.name} -> {dest_path.name} frames={after} "
        f"ticks_per_frame={ticks} (exact={float(exact_ticks):.4f}) fps={float(fps):.4f} "
        f"duration={retimed_seconds:.3f}s drift={drift:.3f}s",
    )
    if drift > 0.2:
        raise VerificationError(
            f"retimed cut timeline drifts {drift:.3f}s from {after} frames at {float(fps):.4f} fps "
            f"({cut_path.name}, time_base {time_base})"
        )
    return dest_path


def transcode_and_finalize(
    config: Config,
    manifest: dict[str, Any],
    basename: str,
    fields: dict[str, Any],
    staged_path: Path,
    dry_run: bool,
    probe_source_path: Path | None = None,
) -> bool:
    output_path = config.dest_dir / basename
    part_output = config.staging_dir / f"{basename}.part.mp4"
    cut_path = config.staging_dir / f"{basename}.occlusion-cut.mp4"
    retimed_path = config.staging_dir / f"{basename}.occlusion-cut.cfr.mp4"

    if dry_run:
        append_log(config, f"dry-run: would transcode {staged_path} to {part_output} and rename to {output_path}")
        return True

    try:
        source_probe = probe_video(staged_path)
        if source_probe is None:
            raise VerificationError(f"ffprobe did not report source video stream: {staged_path}")

        occlusion_rec: dict[str, Any] | None = None
        try:
            occlusion_rec = occlusion.detect(staged_path, probe_source_path=probe_source_path)
        except occlusion.DetectError as exc:
            append_log(config, f"occlusion detection failed; transcoding whole file: {basename}: {exc}")

        if occlusion_rec is not None and not occlusion_rec["keeps"]:
            # The rule judged the whole clip occluded. Archive nothing, but record it so
            # later passes skip this basename instead of re-detecting it every run.
            manifest["items"][basename] = occluded_discarded_manifest_item(fields, occlusion_rec)
            save_manifest(config, manifest)
            append_log(
                config,
                f"discarded occluded: {basename} occluded_seconds={occlusion_rec['occluded_total']} "
                f"source_duration={occlusion_rec['duration']} probe_source={occlusion_rec['analyzed_from']}",
            )
            delete_staged_source(config, staged_path)
            return True

        encode_source = staged_path
        if occlusion_rec is not None and occlusion_rec["dropped_intervals"]:
            keeps = [(start, end) for start, end in occlusion_rec["keeps"]]
            if cut_path.exists():
                cut_path.unlink()
            ok, message = occlusion.cut(staged_path, keeps, cut_path)
            if not ok:
                raise TranscodeError(f"occlusion cut failed: {message}")
            append_log(
                config,
                f"cut occluded intervals: {basename} dropped={occlusion_rec['dropped_duration']}s "
                f"kept={occlusion_rec['kept_duration']}s intervals={len(occlusion_rec['dropped_intervals'])} "
                f"-> {cut_path}",
            )
            encode_source = retime_cut_video(cut_path, retimed_path, config)
        elif occlusion_rec is not None and occlusion_rec["occluded_total"] > 0:
            # Occlusion was detected, but no single segment reached min_discard, so
            # nothing is cut: the staged source is transcoded as-is, saving a copy.
            append_log(
                config,
                f"occlusion detected but all segments shorter than "
                f"{occlusion_rec['min_discard']}s; keeping source uncut: {basename} "
                f"occluded_seconds={occlusion_rec['occluded_total']}",
            )

        part_output.parent.mkdir(parents=True, exist_ok=True)
        if part_output.exists():
            part_output.unlink()
        stats = encode_target_quality(
            config, basename, encode_source, part_output, source_probe,
            source_size=fields.get("source_size"),
        )
        probe = verify_output(part_output, source_probe)
        if output_path.exists():
            raise VerificationError(f"destination appeared during transcode; refusing to overwrite: {output_path}")
        os.replace(part_output, output_path)
        output_duration = occlusion.probe_duration(output_path)
        manifest["items"][basename] = completed_manifest_item(
            fields, output_path, probe, occlusion_rec=occlusion_rec,
            output_duration=output_duration, stats=stats,
        )
        save_manifest(config, manifest)
        append_log(
            config,
            f"completed: {basename} output_video_mbps={probe.bit_rate_mbps} "
            f"tier={stats['tier']} band_used={stats['band_used']} neg_vmaf={stats['neg_vmaf']} "
            f"attempts={stats['attempts']} size_ratio={stats['size_ratio']}",
        )
        return delete_staged_source(config, staged_path)
    except Exception as exc:
        if part_output.exists():
            try:
                part_output.unlink()
            except OSError as cleanup_exc:
                append_log(config, f"failed to delete part output: {part_output}: {cleanup_exc}")
        mark_failed(config, manifest, basename, fields, output_path, str(exc), dry_run=False)
        return False
    finally:
        for intermediate in (cut_path, retimed_path):
            if intermediate.exists():
                try:
                    intermediate.unlink()
                except OSError as cleanup_exc:
                    append_log(
                        config,
                        f"failed to delete cut intermediate: {intermediate}: {cleanup_exc}",
                    )


def process_external_candidate(
    source_path: Path,
    config: Config,
    manifest: dict[str, Any],
    dry_run: bool,
) -> bool:
    basename = source_path.name
    output_path = config.dest_dir / basename
    existing_item = manifest["items"].get(basename)
    quick_fields = quick_source_fields(
        source_path,
        existing_item if isinstance(existing_item, dict) else None,
    )

    if discarded_occluded_item(manifest, basename) is not None:
        append_log(config, f"already discarded as occluded; skipped: {basename}")
        return True

    if existing_output_is_imported(config, manifest, basename, quick_fields, output_path, dry_run):
        return True

    stat_result = wait_until_stable(source_path, config)
    if stat_result is None:
        return True
    fields = source_fields(source_path, stat_result)

    if existing_output_is_imported(config, manifest, basename, fields, output_path, dry_run):
        return True

    abandoned = abandoned_item(manifest, basename, fields)
    if abandoned is not None:
        append_log(
            config,
            f"abandoned; skipped: {basename} category={abandoned.get('last_error_category')} "
            f"consecutive_failures={abandoned.get('consecutive_failures')} "
            f"attempts={abandoned.get('attempts')} (source unchanged)",
        )
        return True

    staging_path = config.staging_dir / basename
    if dry_run:
        append_log(config, f"dry-run: would copy {source_path} to {staging_path}")
        append_log(config, f"dry-run: would transcode {staging_path} to {output_path}")
        return True

    try:
        should_copy = True
        if staging_path.exists():
            staged_stat = staging_path.stat()
            should_copy = staged_stat.st_size != stat_result.st_size
            if should_copy:
                append_log(config, f"staged source size differs; replacing: {staging_path}")
            else:
                append_log(config, f"using existing staged source: {staging_path}")
        if should_copy:
            copy_to_staging(source_path, staging_path, config)
    except Exception as exc:
        mark_failed(config, manifest, basename, fields, output_path, str(exc), dry_run=False)
        return False

    return transcode_and_finalize(
        config, manifest, basename, fields, staging_path, dry_run=False, probe_source_path=source_path,
    )


def process_staged_retries(config: Config, manifest: dict[str, Any], dry_run: bool) -> tuple[set[str], bool]:
    processed: set[str] = set()
    all_ok = True
    if not config.staging_dir.exists():
        return processed, all_ok
    for staged_path in sorted(config.staging_dir.iterdir(), key=lambda path: path.name):
        if not staged_path.is_file() or not VIDEO_NAME_RE.match(staged_path.name):
            continue
        basename = staged_path.name
        processed.add(basename)
        existing_item = manifest["items"].get(basename)
        fields = fields_from_staged(staged_path, existing_item if isinstance(existing_item, dict) else None)
        output_path = config.dest_dir / basename
        if discarded_occluded_item(manifest, basename) is not None:
            append_log(config, f"already discarded as occluded; skipped: {basename}")
            if not dry_run:
                all_ok = delete_staged_source(config, staged_path) and all_ok
            else:
                append_log(config, f"dry-run: would delete staged source {staged_path}")
            continue
        if existing_output_is_imported(config, manifest, basename, fields, output_path, dry_run):
            if not dry_run:
                all_ok = delete_staged_source(config, staged_path) and all_ok
            else:
                append_log(config, f"dry-run: would delete staged source {staged_path}")
            continue
        abandoned = abandoned_item(manifest, basename, fields)
        if abandoned is not None:
            append_log(
                config,
                f"abandoned; skipped: {basename} category={abandoned.get('last_error_category')} "
                f"consecutive_failures={abandoned.get('consecutive_failures')} "
                f"attempts={abandoned.get('attempts')} (source unchanged)",
            )
            continue
        ok = transcode_and_finalize(
            config, manifest, basename, fields, staged_path, dry_run,
            probe_source_path=Path(fields["source_path"]),
        )
        all_ok = all_ok and ok
    return processed, all_ok


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import Insta360 VID_*.mp4 files with av1an fixed-crf AV1 (crf "
            f"{TARGET_CRF}, one crf {RETRY_CRF} retry when the product exceeds "
            f"{SIZE_RATIO_MAX:.2f}x the source bytes, output capped at "
            f"{SIZE_GATE_RATIO:g}x the encoded input size)."
        ),
        epilog=(
            "Requires FFmpeg with libvmaf (for the three-point review) and av1an on the encode "
            "host; the transport layer runs av1an on the remote worker's WSL and falls back to this Mac's "
            "av1an. Video is encoded 10-bit (yuv420p10le) with SVT-AV1 preset 6, tune 5 and "
            f"scene-aware chunking at a fixed crf {TARGET_CRF}: the size target is 25% of the "
            "source bytes (one fixed parameter, no "
            f"per-source probing). A single pass is taken as soon as the product is at most "
            f"{SIZE_RATIO_MAX:.2f}x the source and its NEG stays at or above "
            f"{TARGET_FLOOR:g}; otherwise exactly one crf {RETRY_CRF} pass follows and the "
            "smallest attempt that clears both the NEG floor and the 1.0x input gate wins. If "
            "none clears them the failure is recorded and retried at most 5 times per source. "
            "Source colour tags are written into the AV1 sequence header at remux (SDR "
            "included), rotation is baked into the pixels, and metadata is not copied from the "
            "source so the baked rotation is not applied twice. Existing HEVC/AV1 outputs are "
            "kept. Camera originals are never deleted."
        ),
    )
    parser.add_argument("--dest", type=Path, help="归档目录，可用 INSTA360_DEST 设置")
    parser.add_argument("--scan-root", action="append", type=Path, default=None)
    parser.add_argument("--once", action="store_true", help="Compatibility flag; each launch already runs one pass.")
    parser.add_argument("--dry-run", action="store_true", help="Log candidate actions without copying, transcoding, or deleting staging files.")
    parser.add_argument("--transcode-worker", choices=["auto", "wsl", "local"], default="auto",
                        help="av1an 编码工作端：auto（默认）WSL 可达则用 WSL，否则回落本机；"
                             "wsl 强制 WSL（不可达即失败）；local 强制本机。")
    parser.add_argument("--transcode-host", default=None,
                        help="覆盖传输层的 WSL SSH 主机，可用 MRT_WSL_HOST 设置。")
    parser.add_argument("--size-gate-ratio", type=float, default=SIZE_GATE_RATIO,
                        help=f"成片实测体积上限，相对编码输入（遮挡剪切后的文件）的倍数"
                             f"（默认 {SIZE_GATE_RATIO:g}，即产物不大于输入）。")
    parser.add_argument("--remote-timeout", type=float, default=DEFAULT_REMOTE_TIMEOUT,
                        help=f"单次 av1an 远端执行的超时上限，秒（默认 {DEFAULT_REMOTE_TIMEOUT:g}）；"
                             f"传输层对 av1an 默认不设超时，挂住会永久持有锁。")
    args = parser.parse_args(argv)
    settings = mrt.load_machine_settings()
    args.dest = Path(mrt.configured_value("INSTA360_DEST", args.dest, settings) or DEST_DIR)
    resolved = {name: mrt.configured_value(name, None, settings)
                for name in mrt.SSH_SETTINGS.values()}
    resolved["MRT_WSL_HOST"] = mrt.configured_value("MRT_WSL_HOST", args.transcode_host, settings)
    resolved["INSTA360_DEST"] = args.dest
    args.log_redaction = mrt.make_log_redaction(resolved)
    return args


def run(argv: list[str]) -> int:
    args = parse_args(argv)
    config = Config.from_dest(
        args.dest,
        transcode_worker=args.transcode_worker,
        transcode_host=args.transcode_host,
        size_gate_ratio=args.size_gate_ratio,
        remote_timeout=args.remote_timeout,
        log_redaction=args.log_redaction,
    )
    # The occlusion module calls ffmpeg/ffprobe by name; point it at the same binaries
    # this script uses so detection also works under launchd's minimal PATH.
    occlusion.FFMPEG = str(FFMPEG)
    occlusion.FFPROBE = str(FFPROBE)
    scan_roots = args.scan_root if args.scan_root else [Path("/Volumes")]

    ensure_base_paths(config)
    if not check_required_tools(config):
        return 2

    lock_file = acquire_lock(config)
    if lock_file is None:
        return 0

    exit_code = 0
    try:
        try:
            manifest = load_manifest(config)
        except Exception:
            return 1
        append_log(config, f"scan started: roots={', '.join(str(root) for root in scan_roots)} dry_run={args.dry_run}")
        if not args.dry_run:
            save_manifest(config, manifest)

        staged_processed, staged_ok = process_staged_retries(config, manifest, args.dry_run)
        if not staged_ok:
            exit_code = 1

        candidates = scan_candidates(scan_roots, config)
        append_log(config, f"scan candidates: {len(candidates)}")
        for candidate in candidates:
            if candidate.name in staged_processed:
                append_log(config, f"candidate already handled from staging; skipped: {candidate}")
                continue
            ok = process_external_candidate(candidate, config, manifest, args.dry_run)
            if not ok:
                exit_code = 1
        append_log(config, "scan finished")
        return exit_code
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def main() -> None:
    try:
        raise SystemExit(run(sys.argv[1:]))
    except mrt.TranscodeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
