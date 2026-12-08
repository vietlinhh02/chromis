#!/usr/bin/env python3
"""Sync DeltaKmer checkpoints & artifacts to/from private Hugging Face Hub repo.

Reads token from `HF_TOKEN` env var or `~/.cache/huggingface/token` (NEVER hardcode tokens).
Default repo: your-hf-account/chromis-checkpoints (private).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_REPO = "your-hf-account/chromis-checkpoints"


def resolve_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise SystemExit("Missing HF token: set HF_TOKEN env var or populate ~/.cache/huggingface/token")


def upload_to_hf(
    local_path: str | Path,
    remote_path: str,
    repo_id: str = DEFAULT_REPO,
    message: str | None = None,
) -> str:
    """Upload a local file or folder to the private HF checkpoint repo."""
    from huggingface_hub import HfApi

    token = resolve_token()
    api = HfApi(token=token)
    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Path not found: {src}")

    if src.is_dir():
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(src),
            path_in_repo=remote_path,
            commit_message=message or f"sync {remote_path}",
        )
    else:
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(src),
            path_in_repo=remote_path,
            commit_message=message or f"upload {remote_path}",
        )
    return f"{repo_id}/{remote_path}"


def download_from_hf(
    local_dir: str | Path = "checkpoints",
    remote_file: str | None = None,
    pattern: str | None = None,
    repo_id: str = DEFAULT_REPO,
) -> str:
    """Download a checkpoint file or folder snapshot from the private HF repo."""
    from huggingface_hub import hf_hub_download, snapshot_download

    token = resolve_token()
    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    if remote_file:
        return hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=remote_file,
            local_dir=str(dst),
            token=token,
        )
    return snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=pattern or "*",
        local_dir=str(dst),
        token=token,
    )


def cmd_upload(args: argparse.Namespace) -> None:
    try:
        dest = upload_to_hf(
            local_path=args.path,
            remote_path=args.remote_path,
            repo_id=args.repo,
            message=args.message,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"[hf_sync] Uploaded {args.path} -> {dest}")


def cmd_download(args: argparse.Namespace) -> None:
    out = download_from_hf(
        local_dir=args.local_dir,
        remote_file=args.remote_file,
        pattern=args.pattern,
        repo_id=args.repo,
    )
    if args.remote_file:
        print(f"[hf_sync] Downloaded {args.repo}/{args.remote_file} -> {out}")
    else:
        print(f"[hf_sync] Snapshot downloaded to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync DeltaKmer checkpoints with Hugging Face Hub.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="HF repo ID (default: private checkpoint repo)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload", help="Upload a checkpoint file or folder")
    p_up.add_argument("--path", required=True, help="Local file or directory path")
    p_up.add_argument("--remote-path", required=True, help="Path inside HF repo (e.g. phase2/deltakmer)")
    p_up.add_argument("--message", default=None, help="Commit message")
    p_up.set_defaults(func=cmd_upload)

    p_dl = sub.add_parser("download", help="Download checkpoint file or folder")
    p_dl.add_argument("--remote-file", default=None, help="Specific file path in repo")
    p_dl.add_argument("--pattern", default=None, help="Glob allow_pattern for snapshot download")
    p_dl.add_argument("--local-dir", default="checkpoints", help="Local destination directory")
    p_dl.set_defaults(func=cmd_download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
