# Insta360 Transcode

These Python 3.10+ tools archive Insta360 camera footage as AV1 on macOS.

- `insta360_auto_transcode.py` discovers camera footage, drives encoding, and archives verified outputs.
- `insta360_occlusion_cut.py` detects sustained lens occlusion and supplies the trimming logic used by the entry point.
- `media_remote_transcode.py` stages inputs and runs encoding on an optional SSH worker. Insta360 AV1 exports use its `av1an` command.

## Configure a worker

The default `auto` mode uses the configured worker when it is available and otherwise runs locally. Use `--transcode-worker local` on the entry point to force local encoding, or `--transcode-worker wsl` to require WSL. For the transport's Windows-backed commands, `--worker remote` requires the Windows endpoint and a reachable LAN address.

| Environment variable | Purpose | CLI override |
| --- | --- | --- |
| `MRT_WSL_HOST` | WSL SSH target, such as `encoder@wsl.example.com` | `--wsl-host` or `--transcode-host` on the entry point |
| `MRT_WSL_PORT` | WSL SSH port, default 22 | `--wsl-port` |
| `MRT_HOST` | Windows SSH target, such as `encoder@windows.example.com` | `--host` |
| `MRT_PORT` | Windows SSH port, default 22 | `--port` |
| `MRT_KEY` | Optional path to an SSH identity file | `--key` |
| `INSTA360_DEST` | Archive, staging, and job state directory | `--dest` on the entry point |

CLI arguments override environment variables, which override local settings. Without an archive directory setting, the entry point uses its own directory. SSH uses batch mode and strict host key checking. Register verified host keys for the configured endpoints and ports in the account that runs the job. Configure an identity that works without an interactive prompt, through an explicit identity file or the account's OpenSSH configuration. The tools expect Homebrew binaries under `/opt/homebrew/bin` on the local Mac. The WSL worker checks for `av1an`, `mkvmerge`, and `SvtAv1EncApp`.

## Scheduled runs on macOS

A user LaunchAgent can invoke `/path/to/python3` and `/path/to/project/insta360_auto_transcode.py` with absolute paths. Supply settings through the LaunchAgent's `EnvironmentVariables` or a private JSON file at `~/Library/Application Support/Insta360 Transcode/settings.json`. This file uses the environment variable names above as JSON keys with string values and must be owned by the running user with mode `0600`. It is optional. Keep it and the LaunchAgent deployment outside this repository.

Camera footage, outputs, logs, and job state are excluded from version control.
