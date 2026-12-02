#!/usr/bin/env python3
"""media_remote_transcode.py — 远端转码传输层（JXL / AV1）。

把一次 JXL 或 AV1 转码送到配置的远端主机，结果取回本机；远端不可用或与本机不同网时回落本机。
只用 Python 3 标准库与本机/远端已有的 ffmpeg、cjxl，不安装任何东西。

用法：
  media_remote_transcode.py jxl --input IMG --output OUT.jxl --quality 90 [--effort 7]
  media_remote_transcode.py av1 --input VID --output OUT.mp4 [--preset 6] [--crf 30]
                             [--pix-fmt yuv420p]
  media_remote_transcode.py ab-av1 --input VID --output OUT.mp4 [--min-vmaf 95]
                             [--max-encoded-percent 100] [--preset 6]
                             [--svt-tune 5] [--pix-fmt yuv420p10le] [--acodec copy]
                             [--color-range pc] [--enc ARG ...]
  media_remote_transcode.py av1an --input VID --output OUT.mkv --arg ARG [--arg ARG ...]
                             [--worker auto|wsl|local]

公共选项：--worker auto|remote|local，--host，--port，--key，--ssh-timeout，
--remote-timeout，--keep-remote-temp，--upload-cache-limit-gb，--upload-cache-dir。

输入文件按内容的 sha256 缓存在远端（Windows：%USERPROFILE%\\.cache\\mrt-uploads，
WSL：$HOME/.cache/mrt-uploads）。同一内容第二次直接复制缓存条目，上传 0 字节；
总量超过上限时按 mtime 从最旧的条目开始清理，先写 `.part-<随机>` 再原子改名，
中断或并发不会留下能被命中的半成品。

av1an 子命令在配置的 WSL（Linux）入口执行：`-i/-o/--temp` 由传输层补，其余
`--arg` 逐字透传；WSL 不可达时 auto 回落本机 /opt/homebrew/bin/av1an。

本文件只是传输层，不接线到任何管线；调用方给出 --input/--output 即可。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

DEFAULT_PORT = 22
DEFAULT_CJXL = "/opt/homebrew/bin/cjxl"
DEFAULT_FFMPEG = "/opt/homebrew/bin/ffmpeg"
DEFAULT_FFPROBE = "/opt/homebrew/bin/ffprobe"
DEFAULT_DJXL = "/opt/homebrew/bin/djxl"
DEFAULT_JXLINFO = "/opt/homebrew/bin/jxlinfo"
DEFAULT_AB_AV1 = "/opt/homebrew/bin/ab-av1"
DEFAULT_AV1AN = "/opt/homebrew/bin/av1an"

# av1an uses a separate WSL SSH endpoint and runs Bash scripts over stdin.

# 非交互 SSH 的 PATH 很窄：av1an 在 ~/.cargo/bin，vapoursynth CLI 在 venv 里，
# 自建的 SVT-AV1/ffmpeg 在 /usr/local/bin。av1an 靠 PATH 找 SvtAv1EncApp、
# mkvmerge 与 vapoursynth（用于 `get-vsscript`）。
WSL_PATH_EXPORT = (
    'export PATH="$HOME/.cargo/bin:$HOME/av1an-build/venv/bin:/usr/local/bin:$PATH"'
)

# 远端 ffmpeg 的真身（WinGet 的 Links 目录在非交互 SSH 会话里无法执行）。
REMOTE_FFMPEG_GLOB = r"$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*"

# 远端 ab-av1 与 ffmpeg/ffprobe 同在 %USERPROFILE%\.local\bin。非交互 SSH 的 PATH
# 很窄，所以两个 exe 都用绝对路径，并把该目录显式塞进远端 PATH（ab-av1 靠 PATH 找
# ffmpeg/ffprobe）。
REMOTE_BIN_DIR = r"$env:USERPROFILE\.local\bin"
REMOTE_AB_AV1 = REMOTE_BIN_DIR + r"\ab-av1.exe"

# Windows 远端 ffmpeg 的 SVT-AV1 版本较旧，--svt tune 只接受 0..4；本机的
# SVT-AV1 接受 tune=5。远端编码把 tune 收窄到这个上限，并在日志里写明差异。
REMOTE_SVT_TUNE_MAX = 4
PROBE_TIMEOUT_S = 2.0

# 上传缓存：按输入文件内容的 sha256 落盘在远端，同一内容第二次不再上传。
# 两端各一份，默认上限 64 GiB，按 mtime 做 LRU 清理；临时名先写、再原子改名，
# 中断或并发都不会留下能被误当成命中的半成品。
WIN_CACHE_DEFAULT = r"$env:USERPROFILE\.cache\mrt-uploads"
WSL_CACHE_DEFAULT = "$HOME/.cache/mrt-uploads"
CACHE_LIMIT_GB_DEFAULT = 64.0
CACHE_HASH_CHUNK = 4 * 1024 * 1024


class TranscodeError(RuntimeError):
    """任何一步失败都以此上抛，带足够定位的文案。"""


MACHINE_SETTINGS_PATH = Path("Library/Application Support/Insta360 Transcode/settings.json")
SSH_SETTINGS = {
    "host": "MRT_HOST",
    "port": "MRT_PORT",
    "key": "MRT_KEY",
    "wsl_host": "MRT_WSL_HOST",
    "wsl_port": "MRT_WSL_PORT",
}
LOG_REDACTION: re.Pattern[str] | None = None


def load_machine_settings() -> dict[str, str]:
    """Read optional per-user deployment settings without exposing their values."""
    try:
        fd = os.open(Path.home() / MACHINE_SETTINGS_PATH,
                     os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return {}
    except OSError:
        raise TranscodeError("Cannot open private machine settings") from None
    try:
        with os.fdopen(fd, encoding="utf-8") as config:
            info = os.fstat(config.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077):
                raise TranscodeError("Private machine settings must be a user-owned file with mode 0600 or stricter")
            settings = json.load(config)
    except (OSError, ValueError):
        raise TranscodeError("Cannot read private machine settings as JSON") from None
    if not isinstance(settings, dict):
        raise TranscodeError("Private machine settings must be a JSON object")
    for name in (*SSH_SETTINGS.values(), "INSTA360_DEST"):
        if name in settings and not isinstance(settings[name], str):
            raise TranscodeError(f"{name} in private machine settings must be a string")
    return settings


def configured_value(name, explicit, settings):
    if explicit is not None:
        return explicit
    return os.environ.get(name, settings.get(name))


def ssh_port(name: str, value: str | None) -> int:
    if value is None:
        return DEFAULT_PORT
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise TranscodeError(f"{name} must be a port between 1 and 65535")
    return port


def make_log_redaction(settings) -> re.Pattern[str] | None:
    values = set()
    for name, value in settings.items():
        if not value:
            continue
        value = str(value)
        if name in ("MRT_HOST", "MRT_WSL_HOST"):
            values.update(part for part in value.split("@", 1) if part)
            values.add(value)
        elif name == "MRT_KEY":
            values.update((value, os.path.expanduser(value)))
        elif name in ("MRT_PORT", "MRT_WSL_PORT") and value != str(DEFAULT_PORT):
            values.add(value)
        elif name == "INSTA360_DEST":
            values.add(os.path.expanduser(value))
    if not values:
        return None
    alternatives = "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))
    # Match full values as well as hosts/users displayed separately by OpenSSH.
    return re.compile(r"(?<![\w.-])(?:" + alternatives + r")(?![\w.-])", re.IGNORECASE)


def safe_message(text: str) -> str:
    return LOG_REDACTION.sub("[redacted]", text) if LOG_REDACTION else text


def log(msg: str) -> None:
    print(safe_message(msg), flush=True)


def tail(text: str, n: int = 1200) -> str:
    text = safe_message(text).strip()
    return text if len(text) <= n else "..." + text[-n:]


# --------------------------------------------------------------------------
# 本机命令
# --------------------------------------------------------------------------

def run_local(argv, timeout=None, label="") -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
    except FileNotFoundError as exc:
        raise TranscodeError(f"{label or argv[0]}: 找不到可执行文件 {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TranscodeError(f"{label or argv[0]}: 本机命令超时（{timeout}s）") from exc
    return proc


def local_ffprobe_json(ffprobe: str, path: str, entries: str, stream: bool):
    argv = [ffprobe, "-v", "error"]
    if stream:
        argv += ["-select_streams", "v:0"]
    argv += ["-show_entries", entries, "-of", "json", path]
    proc = run_local(argv, timeout=60, label="ffprobe")
    if proc.returncode != 0:
        raise TranscodeError(f"ffprobe 读取 {path} 失败: {tail(proc.stderr, 400)}")
    return json.loads(proc.stdout)


def probe_video(ffprobe: str, path: str) -> dict:
    """返回 {'codec','width','height','rotation','display_width','display_height','duration','has_audio'}。

    width/height 是栅格尺寸，rotation 是容器里的 display matrix 角度（没有该标记为 None）。
    ffmpeg 重编码时默认按 display matrix 把旋转转置进像素（-autorotate），竖拍素材的产物
    栅格因此与源栅格相反，而播放方向一致：验收要比较的是 display_width/display_height。
    """
    streams = local_ffprobe_json(
        ffprobe, path, "stream=codec_type,codec_name,width,height:stream_side_data=rotation", True
    )
    fmt = local_ffprobe_json(ffprobe, path, "format=duration", False)
    v = streams.get("streams", [{}])[0] if streams.get("streams") else {}
    all_streams = local_ffprobe_json(ffprobe, path, "stream=codec_type", False)
    has_audio = any(s.get("codec_type") == "audio" for s in all_streams.get("streams", []))
    rotation = None
    for side in v.get("side_data_list") or []:
        value = side.get("rotation")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rotation = float(value)
            break
    width = v.get("width")
    height = v.get("height")
    display_width, display_height = width, height
    if rotation is not None and abs(rotation) % 180 == 90:
        display_width, display_height = height, width
    duration = None
    try:
        duration = float(fmt.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    return {
        "codec": v.get("codec_name"),
        "width": width,
        "height": height,
        "rotation": rotation,
        "display_width": display_width,
        "display_height": display_height,
        "duration": duration,
        "has_audio": has_audio,
    }


def dims_note(probe: dict) -> str:
    """尺寸的可读描述：显示尺寸在前，栅格与旋转标记在后（给日志与验收报错用）。"""
    note = f"{probe['display_width']}x{probe['display_height']}"
    note += f"（栅格 {probe['width']}x{probe['height']}"
    if probe.get("rotation"):
        note += f"，旋转 {probe['rotation']:g} 度"
    return note + "）"


def probe_image_size(ffprobe: str, path: str):
    streams = local_ffprobe_json(ffprobe, path, "stream=width,height", True)
    v = streams.get("streams", [{}])[0] if streams.get("streams") else {}
    return v.get("width"), v.get("height")


# --------------------------------------------------------------------------
# 远端命令（全部经 PowerShell -EncodedCommand，避开多层引号）
# --------------------------------------------------------------------------

def identity_args(key: str | None) -> list[str]:
    return ["-i", os.path.expanduser(key)] if key else []


def ssh_base(host, port, key, connect_timeout) -> list:
    return [
        "ssh", "-T",
        *identity_args(key),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
        "-p", str(port),
        host,
    ]


def scp_base(key, connect_timeout) -> list:
    """scp 选项，不含主机（主机只出现在 SOURCE/DEST 操作数里）。"""
    return [
        "scp", "-O", "-q",
        "-o", "Compression=no",
        *identity_args(key),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
    ]


def ps_encoded(script: str) -> str:
    blob = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    return "powershell.exe -NoLogo -NoProfile -NonInteractive -EncodedCommand " + blob


def run_ssh(cfg, script: str, timeout: float) -> subprocess.CompletedProcess:
    argv = ssh_base(cfg.host, cfg.port, cfg.key, cfg.ssh_timeout) + [ps_encoded(script)]
    try:
        proc = subprocess.run(argv, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TranscodeError(f"SSH 命令超时（{timeout}s）: {tail(str(exc), 300)}") from exc
    proc.stdout_s = proc.stdout.decode("utf-8", "replace")
    proc.stderr_s = proc.stderr.decode("utf-8", "replace")
    return proc


PS_PREAMBLE = "[Console]::OutputEncoding=[Text.Encoding]::UTF8\n$ProgressPreference='SilentlyContinue'\n"


def remote_lan_ip(cfg, timeout: float):
    """读远端「有默认网关的那张网卡」的 IPv4，排除 Hyper-V vEthernet 与链路本地地址。"""
    script = PS_PREAMBLE + r'''
$routes = Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue |
          Sort-Object RouteMetric, ifIndex
foreach ($r in $routes) {
  $a = Get-NetAdapter -InterfaceIndex $r.ifIndex -ErrorAction SilentlyContinue
  if (-not $a) { continue }
  if ($a.Status -ne 'Up') { continue }
  if ($a.Name -like 'vEthernet*') { continue }
  $ip = (Get-NetIPAddress -InterfaceIndex $r.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
         Where-Object { $_.IPAddress -notlike '169.254.*' } | Select-Object -First 1).IPAddress
  if (-not $ip) { continue }
  Write-Output ("MRT-LAN=" + $ip + "|" + $a.Name + "|" + $r.NextHop + "|" + $r.RouteMetric)
  exit 0
}
Write-Output "MRT-LAN="
'''
    proc = run_ssh(cfg, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端网络查询失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        line = line.strip()
        if line.startswith("MRT-LAN="):
            payload = line[len("MRT-LAN="):]
            if not payload:
                return None
            parts = payload.split("|")
            return {
                "ip": parts[0],
                "iface": parts[1] if len(parts) > 1 else "?",
                "gateway": parts[2] if len(parts) > 2 else "?",
                "metric": parts[3] if len(parts) > 3 else "?",
            }
    raise TranscodeError(f"远端网络查询输出无法解析: {tail(proc.stdout_s, 300)}")


def remote_ffmpeg_path(cfg, timeout: float) -> str:
    script = PS_PREAMBLE + f'''
$f = Get-ChildItem "{REMOTE_FFMPEG_GLOB}" -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue |
     Select-Object -First 1 -ExpandProperty FullName
if (-not $f) {{ Write-Output "MRT-FFMPEG="; exit 0 }}
Write-Output ("MRT-FFMPEG=" + $f)
'''
    proc = run_ssh(cfg, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端 ffmpeg 定位失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-FFMPEG="):
            path = line.strip()[len("MRT-FFMPEG="):]
            if not path:
                raise TranscodeError("远端找不到 ffmpeg.exe（WinGet 包目录里没有）")
            return path
    raise TranscodeError(f"远端 ffmpeg 定位输出无法解析: {tail(proc.stdout_s, 300)}")


def remote_ab_av1_path(cfg, timeout) -> str:
    """定位远端 ab-av1.exe：先看 %USERPROFILE%\\.local\\bin，再看显式 PATH 里的 ab-av1。"""
    script = PS_PREAMBLE + f'''
$bin = "{REMOTE_BIN_DIR}"
$env:PATH = $bin + ";" + $env:PATH
$p = Join-Path $bin "ab-av1.exe"
if (Test-Path -LiteralPath $p) {{ Write-Output ("MRT-ABAV1=" + $p); exit 0 }}
$c = Get-Command ab-av1.exe -ErrorAction SilentlyContinue
if ($c) {{ Write-Output ("MRT-ABAV1=" + $c.Source); exit 0 }}
Write-Output "MRT-ABAV1="
'''
    proc = run_ssh(cfg, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端 ab-av1 定位失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-ABAV1="):
            path = line.strip()[len("MRT-ABAV1="):]
            if not path:
                raise TranscodeError("远端找不到 ab-av1.exe（既不在 %USERPROFILE%\\.local\\bin，也不在 PATH）")
            return path
    raise TranscodeError(f"远端 ab-av1 定位输出无法解析: {tail(proc.stdout_s, 300)}")


def remote_make_temp(cfg, timeout: float) -> str:
    """在远端 %TEMP% 下建一个唯一目录，返回 Windows 形式路径。"""
    name = f"mrt-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    script = PS_PREAMBLE + f'''
$d = Join-Path $env:TEMP "{name}"
New-Item -ItemType Directory -Force -Path $d | Out-Null
Write-Output ("MRT-DIR=" + $d)
'''
    proc = run_ssh(cfg, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端建临时目录失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-DIR="):
            return line.strip()[len("MRT-DIR="):]
    raise TranscodeError(f"远端建临时目录输出无法解析: {tail(proc.stdout_s, 300)}")


def strip_mrt_prefix(text: str) -> str:
    out = []
    for line in text.splitlines():
        out.append(line[len("MRT-OUT: "):] if line.startswith("MRT-OUT: ") else line)
    return "\n".join(out)


def remote_remove_temp(cfg, remote_dir: str, timeout: float = 60) -> None:
    script = PS_PREAMBLE + f'''
Remove-Item -Recurse -Force -LiteralPath "{remote_dir}" -ErrorAction SilentlyContinue
Write-Output ("MRT-EXISTS=" + (Test-Path -LiteralPath "{remote_dir}"))
'''
    try:
        proc = run_ssh(cfg, script, timeout)
        still = "MRT-EXISTS=True" in proc.stdout_s
        log(f"[remote] 清理临时目录 {remote_dir}: 清理后仍存在={still}")
    except TranscodeError as exc:
        log(f"[remote] 清理临时目录失败（不致命）: {exc}")


def remote_run_exe(cfg, exe: str, argv: list, timeout, *, prepend_path: str | None = None,
                   label: str = "远端命令") -> str:
    """在远端执行一个 exe，返回去掉 MRT-OUT 前缀的输出。

    prepend_path 是一段 PowerShell 表达式（如 `$env:USERPROFILE\\.local\\bin`），会被
    插到远端 PATH 最前面——非交互 SSH 的 PATH 很窄，ab-av1 需要它来找到 ffmpeg/ffprobe。
    非零退出以 TranscodeError 上抛，错误里带远端 stderr。
    """
    ps_args = ",".join("'" + a.replace("'", "''") + "'" for a in argv)
    env_lines = ""
    if prepend_path:
        env_lines = f'$env:PATH = "{prepend_path}" + ";" + $env:PATH\n'
    script = PS_PREAMBLE + env_lines + f'''
$exe = "{exe}"
$argv = @({ps_args})
$sw = [Diagnostics.Stopwatch]::StartNew()
$out = & $exe @argv 2>&1
$rc = $LASTEXITCODE
$sw.Stop()
if ($out) {{ $out | ForEach-Object {{ Write-Output ("MRT-OUT: " + $_) }} }}
Write-Output ("MRT-RC=" + $rc)
Write-Output ("MRT-MS=" + $sw.ElapsedMilliseconds)
exit $rc
'''
    proc = run_ssh(cfg, script, timeout)
    for line in proc.stdout_s.splitlines():
        if line.startswith("MRT-RC="):
            rc = int(line[len("MRT-RC="):].strip())
            detail = strip_mrt_prefix(proc.stdout_s + "\n" + proc.stderr_s)
            detail_clean = "\n".join(
                item for item in detail.splitlines()
                if not item.startswith(("MRT-RC=", "MRT-MS=")))
            if rc != 0:
                raise TranscodeError(f"{label} 非零退出 ({rc}): {tail(detail_clean, 800)}")
            return detail
    raise TranscodeError(f"{label} 没有返回退出码: {tail(strip_mrt_prefix(proc.stdout_s + proc.stderr_s), 800)}")


def remote_run_ffmpeg(cfg, ffmpeg: str, argv: list, timeout) -> None:
    remote_run_exe(cfg, ffmpeg, argv, timeout, label="远端 ffmpeg")


def remote_has_rsync(cfg, timeout: float = 30) -> bool:
    script = PS_PREAMBLE + '''
$c = Get-Command rsync -ErrorAction SilentlyContinue
if ($c) { Write-Output ("MRT-RSYNC=" + $c.Source) } else { Write-Output "MRT-RSYNC=" }
'''
    proc = run_ssh(cfg, script, timeout)
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-RSYNC=") and line.strip()[len("MRT-RSYNC="):]:
            return True
    return False


# --------------------------------------------------------------------------
# 传输
# --------------------------------------------------------------------------

def win_to_slash(path: str) -> str:
    return path.replace("\\", "/")


def remote_copy(cfg, local_path: str, remote_path: str, to_remote: bool, use_rsync: bool) -> None:
    remote_slash = win_to_slash(remote_path)
    if use_rsync:
        ssh_e = shlex.join([
            "ssh", *identity_args(cfg.key),
            "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", f"ConnectTimeout={cfg.ssh_timeout}",
            "-p", str(cfg.port),
        ])
        if to_remote:
            argv = ["rsync", "-q", "--partial", "--inplace", "-e", ssh_e,
                    local_path, f"{cfg.host}:{remote_slash}"]
        else:
            argv = ["rsync", "-q", "--partial", "--inplace", "-e", ssh_e,
                    f"{cfg.host}:{remote_slash}", local_path]
    else:
        if to_remote:
            argv = scp_base(cfg.key, cfg.ssh_timeout) + ["-P", str(cfg.port),
                                                        local_path, f"{cfg.host}:{remote_slash}"]
        else:
            argv = scp_base(cfg.key, cfg.ssh_timeout) + ["-P", str(cfg.port),
                                                         f"{cfg.host}:{remote_slash}", local_path]
    label = "上传" if to_remote else "下载"
    t0 = time.time()
    proc = run_local(argv, timeout=cfg.transfer_timeout, label=f"{label} {os.path.basename(local_path)}")
    if proc.returncode != 0:
        raise TranscodeError(
            f"{label}失败 ({'rsync' if use_rsync else 'scp'}) "
            f"{local_path} <-> {remote_slash}: {tail(proc.stderr, 400)}"
        )
    dt = time.time() - t0
    if not to_remote:
        if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
            raise TranscodeError(f"下载后本机文件缺失或为空: {local_path}")
    size = os.path.getsize(local_path) if not to_remote else os.path.getsize(local_path)
    rate = size / dt / (1024 * 1024) if dt > 0 else 0.0
    log(f"[transfer] {label} {os.path.basename(local_path)}: "
        f"{size} 字节，{dt:.2f}s（{rate:.1f} MiB/s）")


# --------------------------------------------------------------------------
# WSL 工作端（远端主机 的 Linux 侧：bash 经 stdin 执行，文件在 ext4 上）
# --------------------------------------------------------------------------

def run_ssh_bash(cfg, host: str, port: int, script: str, timeout) -> subprocess.CompletedProcess:
    """把一段 bash 脚本送到远端 `bash -s` 执行（Linux 侧，避开 PowerShell 引号层）。"""
    argv = ssh_base(host, port, cfg.key, cfg.ssh_timeout) + ["bash", "-s"]
    try:
        proc = subprocess.run(argv, input=script.encode(), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TranscodeError(f"WSL SSH 命令超时（{timeout}s）: {tail(str(exc), 300)}") from exc
    proc.stdout_s = proc.stdout.decode("utf-8", "replace")
    proc.stderr_s = proc.stderr.decode("utf-8", "replace")
    return proc


def wsl_probe(cfg, timeout: float) -> dict:
    """探测 WSL 是否可达且 av1an 的运行依赖齐全；不可达/缺工具时由调用方决定回落。"""
    script = "\n".join([
        WSL_PATH_EXPORT,
        'printf "MRT-AV1AN=%s\\n" "$(command -v av1an || true)"',
        'printf "MRT-MKVMERGE=%s\\n" "$(command -v mkvmerge || true)"',
        'printf "MRT-SVT=%s\\n" "$(command -v SvtAv1EncApp || true)"',
        'printf "MRT-VERSION=%s\\n" "$(av1an --version 2>/dev/null | head -1)"',
    ]) + "\n"
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(
            f"WSL SSH 不可达（{cfg.wsl_host}:{cfg.wsl_port}，rc={proc.returncode}）: "
            f"{tail(proc.stderr_s, 400)}")
    info: dict = {}
    for line in proc.stdout_s.splitlines():
        for key in ("MRT-AV1AN", "MRT-MKVMERGE", "MRT-SVT", "MRT-VERSION"):
            if line.startswith(key + "="):
                info[key] = line[len(key) + 1:].strip()
    return info


def wsl_make_temp(cfg, timeout: float) -> str:
    """在 WSL 的 $HOME/.cache 下建唯一临时目录（ext4，不用 /mnt/c）。"""
    script = "\n".join([
        WSL_PATH_EXPORT,
        'mkdir -p "$HOME/.cache" || exit 91',
        'd=$(mktemp -d "$HOME/.cache/mrt.XXXXXXXX") || exit 91',
        'echo "MRT-DIR=$d"',
    ]) + "\n"
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"WSL 建临时目录失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-DIR="):
            return line.strip()[len("MRT-DIR="):]
    raise TranscodeError(f"WSL 建临时目录输出无法解析: {tail(proc.stdout_s, 300)}")


def wsl_remove_temp(cfg, remote_dir: str, timeout: float = 60) -> None:
    script = f'''rm -rf -- {shlex.quote(remote_dir)}
if [ -e {shlex.quote(remote_dir)} ]; then echo "MRT-EXISTS=True"; else echo "MRT-EXISTS=False"; fi
'''
    try:
        proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, timeout)
        still = "MRT-EXISTS=True" in proc.stdout_s
        log(f"[wsl] 清理临时目录 {remote_dir}: 清理后仍存在={still}")
    except TranscodeError as exc:
        log(f"[wsl] 清理临时目录失败（不致命）: {exc}")


def scp_wsl_base(key, connect_timeout) -> list:
    """WSL 用默认 SFTP 协议的 scp（Windows 侧才需要 -O 的旧协议）。"""
    return [
        "scp", "-q",
        "-o", "Compression=no",
        *identity_args(key),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
    ]


def wsl_copy(cfg, local_path: str, remote_path: str, to_remote: bool) -> None:
    base = scp_wsl_base(cfg.key, cfg.ssh_timeout) + ["-P", str(cfg.wsl_port)]
    if to_remote:
        argv = base + [local_path, f"{cfg.wsl_host}:{remote_path}"]
    else:
        argv = base + [f"{cfg.wsl_host}:{remote_path}", local_path]
    label = "上传" if to_remote else "下载"
    t0 = time.time()
    proc = run_local(argv, timeout=cfg.transfer_timeout,
                     label=f"{label} {os.path.basename(remote_path)}")
    if proc.returncode != 0:
        raise TranscodeError(
            f"WSL {label}失败（scp）{local_path} <-> {remote_path}: {tail(proc.stderr, 400)}")
    dt = time.time() - t0
    size = os.path.getsize(local_path)
    rate = size / dt / (1024 * 1024) if dt > 0 else 0.0
    log(f"[transfer] WSL {label} {os.path.basename(local_path)}: "
        f"{size} 字节，{dt:.2f}s（{rate:.1f} MiB/s）")


def wsl_run_av1an(cfg, argv_extra: list, remote_in: str, remote_out: str,
                  remote_temp: str, remote_dir: str, av1an_bin: str,
                  timeout, label: str = "WSL av1an") -> str:
    """在 WSL 上跑 av1an；--log-file 指向远端临时目录，输出逐行加 MRT-OUT 前缀返回。"""
    cmd = [av1an_bin, "-i", remote_in, "-o", remote_out, "--temp", remote_temp] + list(argv_extra)
    script = "\n".join([
        "set +e",
        WSL_PATH_EXPORT,
        f"mkdir -p {shlex.quote(remote_temp)} || exit 91",
        f"cd {shlex.quote(remote_dir)} || exit 91",
        "t0=$(date +%s%3N)",
        " ".join(shlex.quote(str(a)) for a in cmd) + " 2>&1 | sed 's/^/MRT-OUT: /'",
        "rc=${PIPESTATUS[0]}",
        "t1=$(date +%s%3N)",
        'echo "MRT-RC=$rc"',
        'echo "MRT-MS=$(( t1 - t0 ))"',
        "exit 0",
    ]) + "\n"
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, timeout)
    rc = None
    elapsed_ms = None
    for line in proc.stdout_s.splitlines():
        if line.startswith("MRT-RC="):
            rc = int(line[len("MRT-RC="):].strip())
        elif line.startswith("MRT-MS="):
            elapsed_ms = int(line[len("MRT-MS="):].strip())
    detail = strip_mrt_prefix(proc.stdout_s + "\n" + proc.stderr_s)
    detail = "\n".join(line for line in detail.splitlines()
                       if not line.startswith(("MRT-RC=", "MRT-MS=")))
    if rc is None:
        raise TranscodeError(
            f"{label} 没有返回退出码（ssh rc={proc.returncode}）: {tail(detail, 800)}")
    if rc != 0:
        raise TranscodeError(f"{label} 非零退出 ({rc}): {tail(detail, 1200)}")
    if elapsed_ms is not None:
        log(f"[wsl] {label} 用时 {elapsed_ms / 1000:.2f}s")
    return detail


# --------------------------------------------------------------------------
# 上传缓存（按输入内容 sha256；Windows 原生与 WSL 各一份）
# --------------------------------------------------------------------------

def sha256_file(path: str) -> tuple[str, int]:
    """流式计算内容哈希，返回 (hex 摘要, 字节数)，读一整遍文件但不占内存。"""
    digest = hashlib.sha256()
    size = 0
    t0 = time.time()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(CACHE_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    log(f"[cache] 输入 sha256={digest.hexdigest()} 字节={size} 哈希用时={time.time() - t0:.2f}s")
    return digest.hexdigest(), size


def cache_limit_bytes(cfg) -> int:
    limit_gb = float(getattr(cfg, "upload_cache_limit_gb", CACHE_LIMIT_GB_DEFAULT))
    if limit_gb <= 0:
        raise TranscodeError("--upload-cache-limit-gb 必须大于 0")
    return int(limit_gb * (1024 ** 3))


def ps_lit(value: str) -> str:
    """把字符串写成 PowerShell 单引号字面量。"""
    return "'" + value.replace("'", "''") + "'"


def cache_dir(cfg, side: str) -> str:
    """解析并建好远端缓存目录，返回不带变量表达式的字面路径（每次进程只查一次）。"""
    key = f"_cache_dir_{side}"
    cached = getattr(cfg, key, None)
    if cached:
        return cached
    override = getattr(cfg, "upload_cache_dir", None)
    if side == "windows":
        expr = override or WIN_CACHE_DEFAULT
        script = PS_PREAMBLE + f'''
$c = "{expr}"
New-Item -ItemType Directory -Force -Path $c | Out-Null
Write-Output ("MRT-CACHEDIR=" + (Resolve-Path -LiteralPath $c).Path)
'''
        proc = run_ssh(cfg, script, cfg.ssh_timeout + 15)
        if proc.returncode != 0:
            raise TranscodeError(f"远端上传缓存目录不可用: {tail(proc.stderr_s, 400)}")
        for line in proc.stdout_s.splitlines():
            if line.strip().startswith("MRT-CACHEDIR="):
                path = line.strip()[len("MRT-CACHEDIR="):]
                if path:
                    setattr(cfg, key, path)
                    return path
        raise TranscodeError(f"远端上传缓存目录输出无法解析: {tail(proc.stdout_s, 300)}")

    expr = shlex.quote(override) if override else f'"{WSL_CACHE_DEFAULT}"'
    script = f"mkdir -p {expr} && cd {expr} && pwd\n"
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, cfg.ssh_timeout + 15)
    lines = [line for line in proc.stdout_s.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        raise TranscodeError(f"WSL 上传缓存目录不可用: {tail(proc.stderr_s, 400)}")
    path = lines[-1].strip()
    setattr(cfg, key, path)
    return path


def windows_cache_lookup(cfg, sha: str) -> int | None:
    """命中返回缓存条目的字节数，未命中返回 None。"""
    cache = cache_dir(cfg, "windows")
    script = PS_PREAMBLE + f'''
$p = Join-Path {ps_lit(cache)} {ps_lit(sha)}
if (Test-Path -LiteralPath $p) {{
  Write-Output ("MRT-CACHE=hit|" + (Get-Item -LiteralPath $p -Force).Length)
}} else {{
  Write-Output "MRT-CACHE=miss"
}}
'''
    proc = run_ssh(cfg, script, cfg.ssh_timeout + 30)
    if proc.returncode != 0:
        raise TranscodeError(f"远端缓存查询失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        line = line.strip()
        if line == "MRT-CACHE=miss":
            return None
        if line.startswith("MRT-CACHE=hit|"):
            return int(line[len("MRT-CACHE=hit|"):])
    raise TranscodeError(f"远端缓存查询输出无法解析: {tail(proc.stdout_s, 300)}")


def windows_cache_materialize(cfg, sha: str, remote_in: str, expected: int) -> None:
    """命中时把缓存条目复制到本次远端临时输入；同时刷新 mtime 供 LRU 使用。"""
    cache = cache_dir(cfg, "windows")
    script = PS_PREAMBLE + f'''
$src = Join-Path {ps_lit(cache)} {ps_lit(sha)}
$dst = {ps_lit(remote_in)}
Copy-Item -LiteralPath $src -Destination $dst -Force
(Get-Item -LiteralPath $src -Force).LastWriteTimeUtc = [DateTime]::UtcNow
Write-Output ("MRT-CACHE-DEST=" + (Get-Item -LiteralPath $dst -Force).Length)
'''
    proc = run_ssh(cfg, script, cfg.transfer_timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端缓存复制到临时输入失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-CACHE-DEST="):
            got = int(line.strip()[len("MRT-CACHE-DEST="):])
            if got != expected:
                raise TranscodeError(f"缓存复制后大小不符: 缓存条目 {expected} 字节，临时输入 {got} 字节")
            return
    raise TranscodeError(f"缓存复制输出无法解析: {tail(proc.stdout_s, 300)}")


def windows_cache_commit(cfg, sha: str, part: str, remote_in: str, expected: int) -> None:
    """把刚上传的临时名原子改名成缓存条目，复制到临时输入，并做 LRU 清理。"""
    cache = cache_dir(cfg, "windows")
    limit = cache_limit_bytes(cfg)
    script = PS_PREAMBLE + f'''
$part = Join-Path {ps_lit(cache)} {ps_lit(part)}
$final = Join-Path {ps_lit(cache)} {ps_lit(sha)}
$dst = {ps_lit(remote_in)}
if (-not (Test-Path -LiteralPath $final)) {{
  try {{ [System.IO.File]::Move($part, $final) }} catch {{ }}
}}
if (Test-Path -LiteralPath $part) {{ Remove-Item -LiteralPath $part -Force }}
if (-not (Test-Path -LiteralPath $final)) {{ throw "cache commit failed: $final" }}
Copy-Item -LiteralPath $final -Destination $dst -Force
(Get-Item -LiteralPath $final -Force).LastWriteTimeUtc = [DateTime]::UtcNow
$n = (Get-Item -LiteralPath $dst -Force).Length
$all = Get-ChildItem -LiteralPath {ps_lit(cache)} -File | Where-Object {{ $_.Name -notlike '*.part-*' }}
$total = [long](($all | Measure-Object Length -Sum).Sum)
$removed = 0
$freed = 0
$items = $all | Where-Object {{ $_.Name -ne {ps_lit(sha)} }}
foreach ($it in ($items | Sort-Object LastWriteTimeUtc)) {{
  if ($total -le {limit}) {{ break }}
  Remove-Item -LiteralPath $it.FullName -Force
  $total -= $it.Length
  $removed += 1
  $freed += $it.Length
}}
Get-ChildItem -LiteralPath {ps_lit(cache)} -File -Filter '*.part-*' |
  Where-Object {{ $_.LastWriteTimeUtc -lt (Get-Date).ToUniversalTime().AddHours(-24) }} |
  Remove-Item -Force -ErrorAction SilentlyContinue
Write-Output ("MRT-CACHE-STORE=" + $n + "|" + $removed + "|" + $freed + "|" + $total)
'''
    proc = run_ssh(cfg, script, cfg.transfer_timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"远端缓存提交失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-CACHE-STORE="):
            parts = line.strip()[len("MRT-CACHE-STORE="):].split("|")
            got, removed, freed, total = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
            if got != expected:
                raise TranscodeError(f"缓存提交后大小不符: {expected} 字节 -> {got} 字节")
            log(f"[cache] 缓存目录 {cache}：清理 {removed} 个旧条目，释放 {freed} 字节，现用 {total} 字节"
                f"（上限 {limit} 字节）")
            return
    raise TranscodeError(f"缓存提交输出无法解析: {tail(proc.stdout_s, 300)}")


def wsl_cache_lookup(cfg, sha: str) -> int | None:
    cache = cache_dir(cfg, "wsl")
    target = shlex.quote(cache + "/" + sha)
    script = f'''if [ -f {target} ]; then
  printf 'MRT-CACHE=hit|%s\\n' "$(stat -c %s -- {target})"
else
  echo MRT-CACHE=miss
fi
'''
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, cfg.ssh_timeout + 30)
    if proc.returncode != 0:
        raise TranscodeError(f"WSL 缓存查询失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        line = line.strip()
        if line == "MRT-CACHE=miss":
            return None
        if line.startswith("MRT-CACHE=hit|"):
            return int(line[len("MRT-CACHE=hit|"):])
    raise TranscodeError(f"WSL 缓存查询输出无法解析: {tail(proc.stdout_s, 300)}")


def wsl_cache_materialize(cfg, sha: str, remote_in: str, expected: int) -> None:
    cache = cache_dir(cfg, "wsl")
    src = shlex.quote(cache + "/" + sha)
    dst = shlex.quote(remote_in)
    script = f'''set -e
cp -f --reflink=auto -- {src} {dst}
touch -c -- {src}
printf 'MRT-CACHE-DEST=%s\\n' "$(stat -c %s -- {dst})"
'''
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, cfg.transfer_timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"WSL 缓存复制到临时输入失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-CACHE-DEST="):
            got = int(line.strip()[len("MRT-CACHE-DEST="):])
            if got != expected:
                raise TranscodeError(f"缓存复制后大小不符: 缓存条目 {expected} 字节，临时输入 {got} 字节")
            return
    raise TranscodeError(f"WSL 缓存复制输出无法解析: {tail(proc.stdout_s, 300)}")


def wsl_cache_commit(cfg, sha: str, part: str, remote_in: str, expected: int) -> None:
    cache = cache_dir(cfg, "wsl")
    limit = cache_limit_bytes(cfg)
    part_path = shlex.quote(cache + "/" + part)
    final_path = shlex.quote(cache + "/" + sha)
    dst = shlex.quote(remote_in)
    sha_arg = shlex.quote(sha)
    script = f'''set -e
part={part_path}
final={final_path}
dst={dst}
if [ -f "$final" ]; then rm -f -- "$part"; else mv -f -- "$part" "$final"; fi
touch -c -- "$final"
cp -f --reflink=auto -- "$final" "$dst"
n=$(stat -c %s -- "$dst")
limit={limit}
total=0
for s in $(find {shlex.quote(cache)} -maxdepth 1 -type f ! -name '*.part-*' -printf '%s\\n'); do
  total=$(( total + s ))
done
removed=0
freed=0
while IFS='|' read -r ts size pth; do
  if [ "$total" -le "$limit" ]; then break; fi
  rm -f -- "$pth"
  total=$(( total - size ))
  removed=$(( removed + 1 ))
  freed=$(( freed + size ))
done < <(find {shlex.quote(cache)} -maxdepth 1 -type f ! -name {sha_arg} ! -name '*.part-*' -printf '%T@|%s|%p\\n' | sort -t'|' -k1,1n)
find {shlex.quote(cache)} -maxdepth 1 -type f -name '*.part-*' -mmin +1440 -delete 2>/dev/null || true
printf 'MRT-CACHE-STORE=%s|%s|%s|%s\\n' "$n" "$removed" "$freed" "$total"
'''
    proc = run_ssh_bash(cfg, cfg.wsl_host, cfg.wsl_port, script, cfg.transfer_timeout)
    if proc.returncode != 0:
        raise TranscodeError(f"WSL 缓存提交失败: {tail(proc.stderr_s, 400)}")
    for line in proc.stdout_s.splitlines():
        if line.strip().startswith("MRT-CACHE-STORE="):
            parts = line.strip()[len("MRT-CACHE-STORE="):].split("|")
            got, removed, freed, total = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
            if got != expected:
                raise TranscodeError(f"缓存提交后大小不符: {expected} 字节 -> {got} 字节")
            log(f"[cache] 缓存目录 {cache}：清理 {removed} 个旧条目，释放 {freed} 字节，现用 {total} 字节"
                f"（上限 {limit} 字节）")
            return
    raise TranscodeError(f"WSL 缓存提交输出无法解析: {tail(proc.stdout_s, 300)}")


def stage_remote_input(cfg, src: str, remote_in: str, use_rsync: bool, side: str) -> None:
    """把本机输入放到远端临时输入路径；同一内容已在缓存里就不再上传。"""
    sha, size = sha256_file(src)
    hit_size = windows_cache_lookup(cfg, sha) if side == "windows" else wsl_cache_lookup(cfg, sha)
    where = "Windows" if side == "windows" else "WSL"
    if hit_size == size:
        if side == "windows":
            windows_cache_materialize(cfg, sha, remote_in, size)
        else:
            wsl_cache_materialize(cfg, sha, remote_in, size)
        log(f"[cache] 命中 {where} 缓存 {sha}（{size} 字节）：上传 0 字节")
        return
    if hit_size is not None:
        log(f"[cache] {where} 条目 {sha} 大小不符（缓存 {hit_size} vs 本地 {size}），按未命中重新上传")
    part = f"{sha}.part-{uuid.uuid4().hex[:8]}"
    if side == "windows":
        cache = cache_dir(cfg, "windows")
        remote_copy(cfg, src, cache + "\\" + part, to_remote=True, use_rsync=use_rsync)
        windows_cache_commit(cfg, sha, part, remote_in, size)
    else:
        cache = cache_dir(cfg, "wsl")
        wsl_copy(cfg, src, cache + "/" + part, to_remote=True)
        wsl_cache_commit(cfg, sha, part, remote_in, size)
    log(f"[cache] 未命中 {where}：上传 {size} 字节并存入缓存 {sha}")


# --------------------------------------------------------------------------
# 工作端判定
# --------------------------------------------------------------------------

def tcp_probe(ip: str, port: int, timeout: float):
    t0 = time.time()
    try:
        with socket.create_connection((ip, port), timeout=timeout) as sock:
            local_ip = sock.getsockname()[0]
            banner = b""
            sock.settimeout(timeout)
            try:
                banner = sock.recv(64)
            except OSError:
                pass
        return {"ok": True, "ms": (time.time() - t0) * 1000, "local_ip": local_ip,
                "banner": banner.decode("utf-8", "replace").strip()}
    except OSError as exc:
        return {"ok": False, "ms": (time.time() - t0) * 1000, "err": str(exc)}


def same_subnet(a: str, b: str, prefix_bits: int = 24) -> bool:
    def to_int(x):
        parts = x.split(".")
        if len(parts) != 4:
            return None
        try:
            return sum(int(p) << (8 * (3 - i)) for i, p in enumerate(parts))
        except ValueError:
            return None

    ia, ib = to_int(a), to_int(b)
    if ia is None or ib is None:
        return False
    mask = (0xFFFFFFFF << (32 - prefix_bits)) & 0xFFFFFFFF
    return (ia & mask) == (ib & mask)


def choose_worker(cfg) -> str:
    """返回 'remote' 或 'local'；把判定过程与结论打印出来。"""
    log(f"[worker] 模式: {cfg.worker}")

    if cfg.worker == "local":
        log("[worker] 结论: LOCAL（--worker local 强制本机）")
        return "local"
    if not cfg.host:
        if cfg.worker == "remote":
            raise TranscodeError("--worker remote requires --host or MRT_HOST")
        log("[worker] 结论: LOCAL（未配置 Windows SSH 入口）")
        return "local"

    t0 = time.time()
    try:
        lan = remote_lan_ip(cfg, timeout=cfg.ssh_timeout + 10)
    except TranscodeError as exc:
        if cfg.worker == "remote":
            raise
        log(f"[worker] 查询远端 SSH 入口失败，用时 {time.time() - t0:.1f}s: {tail(str(exc), 200)}")
        log("[worker] 结论: LOCAL（回落：远端 SSH 不可达）")
        return "local"

    if lan is None:
        log("[worker] 远端没有「已连接、非 Hyper-V vEthernet、带默认网关」的 IPv4 网卡地址")
        if cfg.worker == "remote":
            raise TranscodeError("--worker remote 要求远端可达，但远端没有可用的局域网地址")
        log("[worker] 结论: LOCAL（回落：远端局域网地址不可用）")
        return "local"

    probe = tcp_probe(lan["ip"], cfg.port, PROBE_TIMEOUT_S)
    log(f"[worker] 远端局域网 TCP 可达={probe['ok']}，探测用时 {probe['ms']:.0f} ms")

    if not probe["ok"]:
        if cfg.worker == "remote":
            raise TranscodeError("--worker remote 要求远端可达，但局域网 TCP 探测失败")
        log("[worker] 结论: LOCAL（回落：远端局域网地址探测不通）")
        return "local"

    if probe.get("local_ip"):
        same = same_subnet(probe["local_ip"], lan["ip"])
        log(f"[worker] 本机与远端位于同一 /24 = {same}（仅供参考）")

    log("[worker] 结论: REMOTE")
    return "remote"


def choose_av1an_worker(cfg) -> str:
    """av1an 子命令的工作端：'wsl' 或 'local'。WSL 可达且依赖齐全优先。"""
    log(f"[worker] 模式: {cfg.worker}")

    if cfg.worker == "local":
        log("[worker] 结论: LOCAL（--worker local 强制本机）")
        return "local"

    if not cfg.wsl_host:
        if cfg.worker == "wsl":
            raise TranscodeError("--worker wsl requires --wsl-host or MRT_WSL_HOST")
        log("[worker] 结论: LOCAL（未配置 WSL SSH 入口）")
        return "local"

    t0 = time.time()
    try:
        info = wsl_probe(cfg, cfg.ssh_timeout + 10)
    except TranscodeError as exc:
        if cfg.worker == "wsl":
            raise
        log(f"[worker] WSL 探测失败，用时 {time.time() - t0:.1f}s: "
            f"{tail(str(exc), 240)}")
        log("[worker] 结论: LOCAL（回落：WSL 不可达）")
        return "local"

    missing = [name for name, key in
               (("av1an", "MRT-AV1AN"), ("mkvmerge", "MRT-MKVMERGE"),
                ("SvtAv1EncApp", "MRT-SVT"))
               if not info.get(key)]
    if missing:
        if cfg.worker == "wsl":
            raise TranscodeError(f"--worker wsl 要求 WSL 可用，但缺 {', '.join(missing)}")
        log(f"[worker] WSL 缺少 {', '.join(missing)}")
        log("[worker] 结论: LOCAL（回落：WSL 缺 av1an 运行依赖）")
        return "local"

    cfg.wsl_info = info
    log(f"[worker] 结论: WSL（av1an 与依赖可用，探测 {time.time() - t0:.1f}s）")
    return "wsl"


# --------------------------------------------------------------------------
# 任务执行
# --------------------------------------------------------------------------

def distance_from_quality(q: float) -> float:
    """libjxl JxlEncoderDistanceFromQuality 的等价实现（cjxl -q 内部的映射）。"""
    if q >= 100.0:
        return 0.0
    if q >= 30:
        return 0.1 + (100.0 - q) * 0.09
    return 53.0 / 3000.0 * q * q - 23.0 / 20.0 * q + 25.0


def validate_jxl(cfg, out_path: str, src_path: str) -> None:
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 1024:
        raise TranscodeError(f"验收失败：产物缺失或过小（{os.path.getsize(out_path) if os.path.exists(out_path) else 'N/A'} 字节）")

    dec_dir = tempfile.mkdtemp(prefix="mrt-val-")
    dec = os.path.join(dec_dir, "decoded.png")
    try:
        proc = run_local([cfg.djxl, out_path, dec], timeout=120, label="djxl 解码")
        if proc.returncode != 0:
            raise TranscodeError(f"验收失败：djxl 无法解码产物: {tail(proc.stderr, 400)}")
        if not os.path.exists(dec) or os.path.getsize(dec) == 0:
            raise TranscodeError("验收失败：djxl 解码结果为空")

        info = run_local([cfg.jxlinfo, out_path], timeout=30, label="jxlinfo")
        if info.returncode != 0:
            raise TranscodeError(f"验收失败：jxlinfo 读不出产物: {tail(info.stderr, 300)}")
        out_dims = None
        for token in info.stdout.replace(",", " ").split():
            if "x" in token and token[0].isdigit():
                a, _, b = token.partition("x")
                if a.isdigit() and b.isdigit():
                    out_dims = (int(a), int(b))
                    break
        src_dims = probe_image_size(cfg.ffprobe, src_path)
        if out_dims is None:
            raise TranscodeError(f"验收失败：无法从 jxlinfo 解析尺寸: {tail(info.stdout, 200)}")
        if src_dims[0] and src_dims[1] and out_dims != src_dims:
            raise TranscodeError(f"验收失败：尺寸不符 源{src_dims} vs 产物{out_dims}")
        log(f"[verify] jxl 通过：djxl 可解码，尺寸 {out_dims[0]}x{out_dims[1]} 与源一致，"
            f"{os.path.getsize(out_path)} 字节")
    finally:
        shutil.rmtree(dec_dir, ignore_errors=True)


def validate_av1(cfg, out_path: str, src_path: str) -> None:
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise TranscodeError("验收失败：产物缺失或为空")
    out = probe_video(cfg.ffprobe, out_path)
    src = probe_video(cfg.ffprobe, src_path)
    if out["codec"] != "av1":
        raise TranscodeError(f"验收失败：产物编码不是 av1（{out['codec']}）")
    # 按显示尺寸比较：竖拍（带 display matrix）的源在重编码时被 ffmpeg 默认的 -autorotate
    # 转置进像素，产物栅格与源栅格相反而播放方向一致；比栅格会把这类产物误判成尺寸不符。
    # 显示尺寸仍能抓出真正丢了方向的产物：标记丢了又没烘焙的产物，显示尺寸会与源相反。
    if (out["display_width"], out["display_height"]) != (src["display_width"], src["display_height"]):
        raise TranscodeError(
            f"验收失败：尺寸不符 源{dims_note(src)} vs 产物{dims_note(out)}")
    if src["duration"] and out["duration"]:
        diff = abs(out["duration"] - src["duration"])
        tol = max(1.0, src["duration"] * 0.02)
        if diff > tol:
            raise TranscodeError(
                f"验收失败：时长不符 源{src['duration']:.2f}s vs 产物{out['duration']:.2f}s（容差 {tol:.2f}s）")
    log(f"[verify] av1 通过：codec=av1，{dims_note(out)}，"
        f"{out['duration']:.2f}s（源 {src['duration']:.2f}s），{os.path.getsize(out_path)} 字节")


def publish(tmp_out: str, output: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(output)) or "."
    os.makedirs(out_dir, exist_ok=True)
    staging = os.path.join(out_dir, f".{os.path.basename(output)}.mrt-part-{os.getpid()}")
    try:
        shutil.copyfile(tmp_out, staging)
        os.replace(staging, output)
    finally:
        if os.path.exists(staging):
            os.remove(staging)


def build_av1_args(src: str, dst: str, preset: int, crf: int, pix_fmt: str, has_audio: bool) -> list:
    argv = ["-y", "-hide_banner", "-loglevel", "error",
            "-i", src, "-c:v", "libsvtav1",
            "-preset", str(preset), "-crf", str(crf), "-pix_fmt", pix_fmt]
    if has_audio:
        argv += ["-c:a", "copy"]
    argv.append(dst)
    return argv


def run_remote_jxl(cfg, args, src: str, tmp_out: str) -> None:
    ffmpeg = remote_ffmpeg_path(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] ffmpeg: {ffmpeg}")
    remote_dir = remote_make_temp(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] 临时目录: {remote_dir}")
    suffix = Path(src).suffix.lower() or ".bin"
    remote_in = remote_dir + "\\in" + suffix
    remote_out = remote_dir + "\\out.jxl"
    use_rsync = False
    try:
        use_rsync = remote_has_rsync(cfg)
        log(f"[transfer] 传输方式: {'rsync' if use_rsync else 'scp'}"
            + ("" if use_rsync else "（远端没有 rsync）"))
        stage_remote_input(cfg, src, remote_in, use_rsync, "windows")

        effort = min(args.effort, 9)  # 远端 ffmpeg 的 libjxl 只到 9
        if effort != args.effort:
            log(f"[remote] effort 由 {args.effort} 收窄到 {effort}（远端 ffmpeg libjxl 上限 9）")
        distance = distance_from_quality(args.quality)
        log(f"[remote] quality {args.quality} -> distance {distance:.4f}，effort {effort}")
        ff_args = ["-y", "-hide_banner", "-loglevel", "error",
                   "-i", remote_in, "-c:v", "libjxl",
                   "-distance", f"{distance:.6f}", "-effort", str(effort), remote_out]
        log(f"[remote] 执行: ffmpeg -i in{suffix} -c:v libjxl -distance {distance:.6f} -effort {effort} out.jxl")
        remote_run_ffmpeg(cfg, ffmpeg, ff_args, cfg.remote_timeout)

        remote_copy(cfg, tmp_out, remote_out, to_remote=False, use_rsync=use_rsync)
    finally:
        if cfg.keep_remote_temp:
            log(f"[remote] --keep-remote-temp：保留 {remote_dir}")
        else:
            remote_remove_temp(cfg, remote_dir)


def run_local_jxl(cfg, args, src: str, tmp_out: str) -> None:
    log(f"[local] {cfg.cjxl} -q {args.quality} -e {args.effort} --lossless_jpeg=0")
    argv = [cfg.cjxl, src, tmp_out, "-q", str(args.quality), "-e", str(args.effort),
            "--lossless_jpeg=0"]
    proc = run_local(argv, timeout=cfg.remote_timeout, label="cjxl")
    if proc.returncode != 0:
        raise TranscodeError(f"本机 cjxl 失败: {tail(proc.stderr, 600)}")


def run_remote_av1(cfg, args, src: str, tmp_out: str, has_audio: bool) -> None:
    ffmpeg = remote_ffmpeg_path(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] ffmpeg: {ffmpeg}")
    remote_dir = remote_make_temp(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] 临时目录: {remote_dir}")
    suffix = Path(src).suffix.lower() or ".bin"
    out_suffix = Path(args.output).suffix.lower() or ".mp4"
    remote_in = remote_dir + "\\in" + suffix
    remote_out = remote_dir + "\\out" + out_suffix
    use_rsync = False
    try:
        use_rsync = remote_has_rsync(cfg)
        log(f"[transfer] 传输方式: {'rsync' if use_rsync else 'scp'}"
            + ("" if use_rsync else "（远端没有 rsync）"))
        stage_remote_input(cfg, src, remote_in, use_rsync, "windows")

        ff_args = build_av1_args(remote_in, remote_out, args.preset, args.crf, args.pix_fmt, has_audio)
        log(f"[remote] 执行: ffmpeg -i in{suffix} -c:v libsvtav1 -preset {args.preset} "
            f"-crf {args.crf} -pix_fmt {args.pix_fmt}" + (" -c:a copy" if has_audio else ""))
        remote_run_ffmpeg(cfg, ffmpeg, ff_args, cfg.remote_timeout)

        remote_copy(cfg, tmp_out, remote_out, to_remote=False, use_rsync=use_rsync)
    finally:
        if cfg.keep_remote_temp:
            log(f"[remote] --keep-remote-temp：保留 {remote_dir}")
        else:
            remote_remove_temp(cfg, remote_dir)


def run_local_av1(cfg, args, src: str, tmp_out: str, has_audio: bool) -> None:
    argv = build_av1_args(src, tmp_out, args.preset, args.crf, args.pix_fmt, has_audio)
    argv[0:1] = [cfg.ffmpeg]
    log(f"[local] ffmpeg -i {os.path.basename(src)} -c:v libsvtav1 -preset {args.preset} "
        f"-crf {args.crf} -pix_fmt {args.pix_fmt}" + (" -c:a copy" if has_audio else ""))
    proc = run_local(argv, timeout=cfg.remote_timeout, label="ffmpeg")
    if proc.returncode != 0:
        raise TranscodeError(f"本机 ffmpeg 失败: {tail(proc.stderr, 800)}")


def build_ab_av1_args(src: str, dst: str, temp_dir: str, min_vmaf: float,
                      max_encoded_percent: float, preset: int, svt_tune: int,
                      pix_fmt: str, acodec: str, enc_args: list) -> list:
    """拼出 ab-av1 auto-encode 的参数（不含 ab-av1 自身路径）。除了输入/输出/临时目录，
    其余参数两端逐字相同（--verify --fail-fast 与颜色/元数据参数都在这里固定）。

    `max_encoded_percent` 是 ab-av1 的产物体积上限（占输入体积的百分比）：100 表示
    产物不大于源，inf 表示不限。ab-av1 在 min-vmaf 与体积上限无法同时满足时报
    「Failed to find a suitable crf」。
    """
    argv = ["auto-encode",
            "--input", src,
            "--output", dst,
            "--encoder", "libsvtav1",
            "--preset", str(preset),
            "--svt", f"tune={svt_tune}",
            "--pix-format", pix_fmt,
            "--min-vmaf", str(min_vmaf),
            "--max-encoded-percent", f"{max_encoded_percent:g}",
            "--sample-duration", "30s",
            "--vmaf-fps", "0",
            "--temp-dir", temp_dir,
            "--acodec", acodec]
    for arg in enc_args:
        argv += ["--enc", arg]
    argv += ["--verify", "--fail-fast", "--verbose"]
    return argv


def ab_av1_enc_args(args) -> list:
    """把 --color-range 与 --enc 合成传给 ab-av1 的输出选项列表（--color-range 排前）。"""
    enc_args: list = []
    if getattr(args, "color_range", None):
        enc_args.append(f"color_range={args.color_range}")
    enc_args += list(getattr(args, "enc", []) or [])
    return enc_args


def run_remote_ab_av1(cfg, args, src: str, tmp_out: str) -> None:
    ab_av1 = remote_ab_av1_path(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] ab-av1: {ab_av1}")
    remote_dir = remote_make_temp(cfg, cfg.ssh_timeout + 10)
    log(f"[remote] 临时目录: {remote_dir}")
    suffix = Path(src).suffix.lower() or ".bin"
    out_suffix = Path(args.output).suffix.lower() or ".mp4"
    remote_in = remote_dir + "\\in" + suffix
    remote_out = remote_dir + "\\out" + out_suffix
    tune = min(args.svt_tune, REMOTE_SVT_TUNE_MAX)
    if tune != args.svt_tune:
        log(f"[remote] svt tune 由 {args.svt_tune} 收窄到 {tune}"
            f"（远端 ffmpeg 8.1.1 内置 SVT-AV1 4.1.0 只接受 0..{REMOTE_SVT_TUNE_MAX}）")
    enc_args = ab_av1_enc_args(args)
    use_rsync = False
    try:
        use_rsync = remote_has_rsync(cfg)
        log(f"[transfer] 传输方式: {'rsync' if use_rsync else 'scp'}"
            + ("" if use_rsync else "（远端没有 rsync）"))
        stage_remote_input(cfg, src, remote_in, use_rsync, "windows")

        argv = build_ab_av1_args(remote_in, remote_out, remote_dir, args.min_vmaf,
                                 args.max_encoded_percent, args.preset, tune,
                                 args.pix_fmt, args.acodec, enc_args)
        log(f"[remote] 执行: ab-av1 auto-encode -i in{suffix} -o out{out_suffix} "
            f"encoder=libsvtav1 preset={args.preset} svt_tune={tune} pix_fmt={args.pix_fmt} "
            f"min_vmaf={args.min_vmaf} max_encoded_percent={args.max_encoded_percent:g} "
            f"acodec={args.acodec} enc={enc_args}")
        output = remote_run_exe(cfg, ab_av1, argv, cfg.remote_timeout,
                                prepend_path=REMOTE_BIN_DIR, label="远端 ab-av1")
        if output.strip():
            log(output.strip())

        remote_copy(cfg, tmp_out, remote_out, to_remote=False, use_rsync=use_rsync)
    finally:
        if cfg.keep_remote_temp:
            log(f"[remote] --keep-remote-temp：保留 {remote_dir}")
        else:
            remote_remove_temp(cfg, remote_dir)


def run_local_ab_av1(cfg, args, src: str, tmp_out: str) -> None:
    enc_args = ab_av1_enc_args(args)
    argv = [cfg.ab_av1] + build_ab_av1_args(src, tmp_out, os.path.dirname(tmp_out),
                                            args.min_vmaf, args.max_encoded_percent,
                                            args.preset, args.svt_tune,
                                            args.pix_fmt, args.acodec, enc_args)
    log(f"[local] ab-av1 auto-encode -i {os.path.basename(src)} -o {os.path.basename(tmp_out)} "
        f"encoder=libsvtav1 preset={args.preset} svt_tune={args.svt_tune} pix_fmt={args.pix_fmt} "
        f"min_vmaf={args.min_vmaf} max_encoded_percent={args.max_encoded_percent:g} "
        f"acodec={args.acodec} enc={enc_args}")
    proc = run_local(argv, timeout=cfg.remote_timeout, label="ab-av1")
    if proc.returncode != 0:
        raise TranscodeError(f"本机 ab-av1 失败: {tail(proc.stderr, 800)}")


def rewrite_log_file_arg(av1an_args: list, remote_debug: str):
    """把 --log-file 的本机路径改到远端临时目录，返回 (新参数, 本机原路径或 None)。

    av1an 的调试日志写在执行主机上；本机绝对路径在 WSL 上建不出来，所以换到远端
    临时目录，跑完再取回本机原路径，调用方看到的文件不变。
    """
    out: list = []
    local_debug = None
    i = 0
    while i < len(av1an_args):
        a = av1an_args[i]
        if a == "--log-file" and i + 1 < len(av1an_args):
            local_debug = av1an_args[i + 1]
            out += [a, remote_debug]
            i += 2
            continue
        if a.startswith("--log-file="):
            local_debug = a[len("--log-file="):]
            out.append("--log-file=" + remote_debug)
            i += 1
            continue
        out.append(a)
        i += 1
    return out, local_debug


def wsl_fetch_debug(cfg, remote_debug: str, local_debug: str) -> None:
    try:
        parent = os.path.dirname(os.path.abspath(local_debug))
        if parent:
            os.makedirs(parent, exist_ok=True)
        wsl_copy(cfg, local_debug, remote_debug, to_remote=False)
    except TranscodeError as exc:
        log(f"[wsl] 取回 av1an 调试日志失败（不致命）: {exc}")


def run_wsl_av1an(cfg, args, src: str, tmp_out: str) -> None:
    info = getattr(cfg, "wsl_info", None) or wsl_probe(cfg, cfg.ssh_timeout + 10)
    cfg.wsl_info = info
    av1an_bin = info["MRT-AV1AN"]
    remote_dir = wsl_make_temp(cfg, cfg.ssh_timeout + 10)
    log(f"[wsl] 临时目录: {remote_dir}")
    suffix = Path(src).suffix.lower() or ".bin"
    out_suffix = Path(args.output).suffix.lower() or ".mkv"
    remote_in = f"{remote_dir}/in{suffix}"
    remote_out = f"{remote_dir}/out{out_suffix}"
    remote_temp = f"{remote_dir}/temp"
    arg_list, local_debug = rewrite_log_file_arg(list(args.arg), f"{remote_dir}/av1an-debug.log")
    if local_debug:
        log(f"[wsl] --log-file 改到远端 {remote_dir}/av1an-debug.log，跑完取回 {local_debug}")
    try:
        stage_remote_input(cfg, src, remote_in, False, "wsl")
        log(f"[wsl] 执行: av1an -i in{suffix} -o out{out_suffix} --temp temp "
            f"{' '.join(str(a) for a in arg_list)}")
        output = wsl_run_av1an(cfg, arg_list, remote_in, remote_out, remote_temp,
                               remote_dir, av1an_bin, cfg.remote_timeout)
        if output.strip():
            log(output.strip())
        wsl_copy(cfg, tmp_out, remote_out, to_remote=False)
    finally:
        if local_debug:
            wsl_fetch_debug(cfg, f"{remote_dir}/av1an-debug.log", local_debug)
        if cfg.keep_remote_temp:
            log(f"[wsl] --keep-remote-temp：保留 {remote_dir}")
        else:
            wsl_remove_temp(cfg, remote_dir)


def run_local_av1an_tool(cfg, args, src: str, tmp_out: str, local_temp: str) -> None:
    argv = [cfg.av1an, "-i", src, "-o", tmp_out, "--temp", local_temp] + list(args.arg)
    log(f"[local] av1an -i {os.path.basename(src)} -o {os.path.basename(tmp_out)} "
        f"--temp {os.path.basename(local_temp)} {' '.join(str(a) for a in args.arg)}")
    proc = run_local(argv, timeout=cfg.remote_timeout, label="av1an")
    if proc.returncode != 0:
        raise TranscodeError(f"本机 av1an 失败: {tail(proc.stderr, 1200)}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="远端转码传输层（JXL / AV1）：远端执行、本机验收，远端不可用回落本机。")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, workers=("auto", "remote", "local"),
               worker_help="auto（默认）判远端可用且同网则用远端，否则本机"):
        p.add_argument("--worker", choices=list(workers), default="auto", help=worker_help)
        p.add_argument("--host", help="Windows SSH 目标，可用 MRT_HOST 设置")
        p.add_argument("--port", help="Windows SSH 端口，可用 MRT_PORT 设置")
        p.add_argument("--key", help="SSH 身份文件路径，可用 MRT_KEY 设置")
        p.add_argument("--ssh-timeout", type=float, default=10, help="SSH 连接超时（秒）")
        p.add_argument("--remote-timeout", type=float, default=None,
                       help="单个转码命令的超时上限（秒），默认 jxl=600 / av1=14400")
        p.add_argument("--transfer-timeout", type=float, default=3600, help="单次传输超时（秒）")
        p.add_argument("--keep-remote-temp", action="store_true", help="调试用：不清理远端临时目录")
        p.add_argument("--upload-cache-limit-gb", type=float, default=CACHE_LIMIT_GB_DEFAULT,
                       help=f"远端上传缓存总量上限（GiB，默认 {CACHE_LIMIT_GB_DEFAULT:g}），"
                            f"超限按最旧优先清理")
        p.add_argument("--upload-cache-dir", default=None,
                       help="覆盖远端上传缓存目录（默认 Windows %%USERPROFILE%%\\.cache\\mrt-uploads、"
                            "WSL $HOME/.cache/mrt-uploads）")

    pj = sub.add_parser("jxl", help="转 JPEG XL")
    pj.add_argument("--input", required=True)
    pj.add_argument("--output", required=True)
    pj.add_argument("--quality", type=float, required=True, help="libjxl 质量 0..100（90 约为无损感知）")
    pj.add_argument("--effort", type=int, default=7, help="编码 effort 1..10（远端上限 9）")
    pj.add_argument("--cjxl", default=DEFAULT_CJXL)
    pj.add_argument("--tt-default", type=float, default=600)
    common(pj)

    pa = sub.add_parser("av1", help="转 AV1（libsvtav1）")
    pa.add_argument("--input", required=True)
    pa.add_argument("--output", required=True)
    pa.add_argument("--preset", type=int, default=6, help="SVT-AV1 preset，默认 6")
    pa.add_argument("--crf", type=int, default=30, help="SVT-AV1 crf，默认 30")
    pa.add_argument("--pix-fmt", default="yuv420p", help="输出像素格式，默认 yuv420p")
    pa.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    common(pa)

    pab = sub.add_parser("ab-av1", help="用 ab-av1 auto-encode 转 AV1（采样 VMAF 搜索 crf）")
    pab.add_argument("--input", required=True)
    pab.add_argument("--output", required=True)
    pab.add_argument("--min-vmaf", type=float, default=95, help="采样 VMAF 下限，默认 95")
    pab.add_argument("--max-encoded-percent", type=float, default=100.0,
                     help="产物体积上限，占输入体积的百分比，透传给 ab-av1 --max-encoded-percent；"
                          "默认 100（产物不超过源），inf 表示不设上限")
    pab.add_argument("--preset", type=int, default=6, help="SVT-AV1 preset，默认 6")
    pab.add_argument("--svt-tune", type=int, default=5,
                     help="SVT-AV1 tune，默认 5（远端 ffmpeg 的 SVT-AV1 上限更低，会被收窄）")
    pab.add_argument("--pix-fmt", default="yuv420p10le", help="输出像素格式，默认 yuv420p10le")
    pab.add_argument("--acodec", default="copy", help="音频编码，默认 copy")
    pab.add_argument("--color-range", default=None, choices=["pc", "tv"],
                     help="色彩范围；等价于 --enc color_range=VALUE，排在其它 --enc 之前")
    pab.add_argument("--enc", action="append", default=[], metavar="ARG",
                     help="额外的 ffmpeg 输出选项，可重复，如 --enc map_metadata=0")
    pab.add_argument("--ab-av1", default=DEFAULT_AB_AV1, help=f"本机 ab-av1 路径（默认 {DEFAULT_AB_AV1}）")
    common(pab)

    pav = sub.add_parser("av1an", help="用 av1an 转 AV1：优先 WSL，WSL 不可达回落本机")
    pav.add_argument("--input", required=True)
    pav.add_argument("--output", required=True)
    pav.add_argument("--arg", action="append", default=[], metavar="ARG",
                     help="逐字透传给 av1an 的参数，可重复；-i/-o/--temp 由传输层补")
    pav.add_argument("--av1an", default=DEFAULT_AV1AN,
                     help=f"本机 av1an 路径（默认 {DEFAULT_AV1AN}）")
    pav.add_argument("--wsl-host", help="WSL SSH 目标，可用 MRT_WSL_HOST 设置")
    pav.add_argument("--wsl-port", help="WSL SSH 端口，可用 MRT_WSL_PORT 设置")
    common(pav, workers=("auto", "wsl", "local"),
           worker_help="auto（默认）WSL 可达则用 WSL，否则本机")

    args = parser.parse_args(argv)
    settings = load_machine_settings()
    resolved = {
        name: configured_value(name, getattr(args, option, None), settings)
        for option, name in SSH_SETTINGS.items()
    }
    for option, name in SSH_SETTINGS.items():
        value = resolved[name]
        if option in ("port", "wsl_port"):
            value = ssh_port(name, value)
        setattr(args, option, value)
    resolved["INSTA360_DEST"] = configured_value("INSTA360_DEST", None, settings)
    args.log_redaction = make_log_redaction(resolved)
    return args


def main(argv=None) -> int:
    global LOG_REDACTION
    args = cfg = parse_args(argv)
    LOG_REDACTION = args.log_redaction

    args.ffprobe = DEFAULT_FFPROBE
    args.djxl = DEFAULT_DJXL
    args.jxlinfo = DEFAULT_JXLINFO
    if args.remote_timeout is None:
        # ab-av1/av1an 在长素材上可能远超四小时，默认不设超时（None）。
        args.remote_timeout = {"jxl": 600, "av1": 14400}.get(args.cmd)

    src = os.path.abspath(args.input)
    if not os.path.exists(src):
        raise TranscodeError(f"输入不存在: {src}")

    t_start = time.time()
    worker = choose_av1an_worker(cfg) if args.cmd == "av1an" else choose_worker(cfg)
    log(f"[run] 子命令={args.cmd} 工作端={worker} 输入={src}")

    tmp_dir = tempfile.mkdtemp(prefix="mrt-")
    try:
        if args.cmd == "jxl":
            tmp_out = os.path.join(tmp_dir, "out.jxl")
            if worker == "remote":
                run_remote_jxl(cfg, args, src, tmp_out)
            else:
                run_local_jxl(cfg, args, src, tmp_out)
            validate_jxl(cfg, tmp_out, src)
        elif args.cmd == "ab-av1":
            tmp_out = os.path.join(tmp_dir, "out" + (Path(args.output).suffix.lower() or ".mp4"))
            if worker == "remote":
                run_remote_ab_av1(cfg, args, src, tmp_out)
            else:
                run_local_ab_av1(cfg, args, src, tmp_out)
            validate_av1(cfg, tmp_out, src)
        elif args.cmd == "av1an":
            tmp_out = os.path.join(tmp_dir, "out" + (Path(args.output).suffix.lower() or ".mkv"))
            if worker == "wsl":
                run_wsl_av1an(cfg, args, src, tmp_out)
            else:
                local_temp = os.path.join(tmp_dir, "av1an-temp")
                run_local_av1an_tool(cfg, args, src, tmp_out, local_temp)
            validate_av1(cfg, tmp_out, src)
        else:
            has_audio = probe_video(args.ffprobe, src)["has_audio"]
            tmp_out = os.path.join(tmp_dir, "out" + (Path(args.output).suffix.lower() or ".mp4"))
            if worker == "remote":
                run_remote_av1(cfg, args, src, tmp_out, has_audio)
            else:
                run_local_av1(cfg, args, src, tmp_out, has_audio)
            validate_av1(cfg, tmp_out, src)

        publish(tmp_out, os.path.abspath(args.output))
        size = os.path.getsize(args.output)
        log(f"[done] 工作端={worker} 输出={args.output} 字节={size} "
            f"总耗时={time.time() - t_start:.2f}s")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except TranscodeError as exc:
        print(safe_message(f"错误: {exc}"), file=sys.stderr, flush=True)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
