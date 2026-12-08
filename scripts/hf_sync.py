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


def cmd_upload(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    token = resolve_token()
    api = HfApi(token=token)
    src = Path(args.path)
    if not src.exists():
        raise SystemExit(f"Path not found: {src}")

    if src.is_dir():
        api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=str(src),
            path_in_repo=args.remote_path,
            commit_message=args.message or f"sync {args.remote_path}",
        )
    else:
        api.upload_file(
            repo_id=args.repo,
            repo_type="model",
            path_or_fileobj=str(src),
            path_in_repo=args.remote_path,
            commit_message=args.message or f"upload {args.remote_path}",
        )
    print(f"[hf_sync] Uploaded {src} -> {args.repo}/{args.remote_path}")


def cmd_download(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    token = resolve_token()
    dst = Path(args.local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    if args.remote_file:
        out = hf_hub_download(
            repo_id=args.repo,
            repo_type="model",
            filename=args.remote_file,
            local_dir=str(dst),
            token=token,
        )
        print(f"[hf_sync] Downloaded {args.repo}/{args.remote_file} -> {out}")
    else:
        out = snapshot_download(
            repo_id=args.repo,
            repo_type="model",
            allow_patterns=args.pattern or "*",
            local_dir=str(dst),
            token=token,
        )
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
