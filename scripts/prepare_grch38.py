#!/usr/bin/env python3
"""Download and prepare the GRCh38 primary assembly for DeltaKmer pretraining.

Standard split (strictly disjoint chromosomes, zero leakage):
  - train : chr1..chr19, chrX, chrY  (21 chromosomes)
  - val   : chr20, chr21             (2 chromosomes)
  - test  : chr22                    (1 chromosome)

Fast verification mode:
  - --chr22-only : downloads and prepares chr22 only (~12 MB gz, <15 s on Colab).

Outputs under --out-dir (default: /content/data/grch38):
  - <split>.bin    : raw uint8 token IDs matching deltakmer.tokenizer.DNATokenizer
                     (PAD=0, MASK=1, N=2, A=3, C=4, G=5, T=6, BOS=7)
  - <split>.fa     : clean concatenated FASTA for each split (unless --no-fasta)
  - manifest.json  : exact chromosome byte offsets, lengths, non-N counts, GC%
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deltakmer.tokenizer import A_ID, C_ID, G_ID, N_ID, T_ID

UCSC_BASE_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes"

TRAIN_CHROMS: list[str] = [f"chr{i}" for i in range(1, 20)] + ["chrX", "chrY"]
VAL_CHROMS: list[str] = ["chr20", "chr21"]
TEST_CHROMS: list[str] = ["chr22"]

# Fast C-level byte translation table mapping ASCII bases -> DNATokenizer uint8 IDs.
# Everything outside {A,a,C,c,G,g,T,t} (including N, n, IUPAC ambiguity codes) maps to N_ID (2).
_TRANS_BYTES = bytearray([N_ID] * 256)
for _ch, _tid in (
    (ord("A"), A_ID),
    (ord("a"), A_ID),
    (ord("C"), C_ID),
    (ord("c"), C_ID),
    (ord("G"), G_ID),
    (ord("g"), G_ID),
    (ord("T"), T_ID),
    (ord("t"), T_ID),
):
    _TRANS_BYTES[_ch] = _tid
ASCII_TO_TOKEN_TABLE = bytes(_TRANS_BYTES)


def download_chrom_gz(
    chrom: str,
    gz_dir: Path,
    base_url: str = UCSC_BASE_URL,
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download <chrom>.fa.gz with atomic rename and exponential backoff."""
    dest = gz_dir / f"{chrom}.fa.gz"
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = f"{base_url.rstrip('/')}/{chrom}.fa.gz"
    tmp = gz_dir / f"{chrom}.fa.gz.tmp"
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeltaKmer-GRCh38-Prep/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)  # 1 MiB
                    if not chunk:
                        break
                    out_f.write(chunk)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                sleep_s = 2 ** attempt
                print(f"[prepare_grch38] Retry {attempt}/{retries} for {chrom} after error: {exc}", flush=True)
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def process_split(
    split_name: str,
    chroms: list[str],
    gz_paths: dict[str, Path],
    out_dir: Path,
    write_fasta: bool = True,
) -> dict[str, object]:
    """Stream .fa.gz files for a split into <split>.bin (uint8) and optional <split>.fa."""
    bin_path = out_dir / f"{split_name}.bin"
    fa_path = out_dir / f"{split_name}.fa"

    chrom_records: list[dict[str, object]] = []
    offset = 0
    total_bp = 0
    total_non_n = 0
    total_gc = 0

    fa_f = fa_path.open("wb") if write_fasta else None
    try:
        with bin_path.open("wb") as bin_f:
            for chrom in chroms:
                gz_path = gz_paths[chrom]
                chrom_offset = offset
                chrom_len = 0
                chrom_non_n = 0
                chrom_gc = 0

                if fa_f is not None:
                    fa_f.write(f">{chrom}\n".encode("ascii"))

                with gzip.open(gz_path, "rb") as in_f:
                    for raw_line in in_f:
                        if not raw_line or raw_line.startswith(b">"):
                            continue
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        if fa_f is not None:
                            fa_f.write(stripped + b"\n")

                        encoded = stripped.translate(ASCII_TO_TOKEN_TABLE)
                        bin_f.write(encoded)

                        n_line = len(encoded)
                        chrom_len += n_line
                        n_count = encoded.count(N_ID)
                        chrom_non_n += n_line - n_count
                        chrom_gc += encoded.count(C_ID) + encoded.count(G_ID)

                offset += chrom_len
                total_bp += chrom_len
                total_non_n += chrom_non_n
                total_gc += chrom_gc

                chrom_records.append(
                    {
                        "chrom": chrom,
                        "offset": chrom_offset,
                        "length": chrom_len,
                        "non_n_bp": chrom_non_n,
                        "gc_bp": chrom_gc,
                        "gc_frac": round(chrom_gc / max(1, chrom_non_n), 5),
                    }
                )
                print(
                    f"[prepare_grch38] {split_name}:{chrom} "
                    f"len={chrom_len:,} bp non_N={chrom_non_n:,} bp GC={100.0 * chrom_gc / max(1, chrom_non_n):.2f}%",
                    flush=True,
                )
    finally:
        if fa_f is not None:
            fa_f.close()

    return {
        "split": split_name,
        "bin_file": bin_path.name,
        "fasta_file": fa_path.name if write_fasta else None,
        "total_bp": total_bp,
        "non_n_bp": total_non_n,
        "gc_frac": round(total_gc / max(1, total_non_n), 5),
        "chromosomes": chrom_records,
    }


def is_already_prepared(out_dir: Path, mode: str, write_fasta: bool) -> bool:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if manifest.get("mode") != mode:
        return False
    splits = manifest.get("splits", {})
    if not splits:
        return False
    for split_info in splits.values():
        bin_file = out_dir / split_info["bin_file"]
        if not bin_file.exists() or bin_file.stat().st_size != split_info["total_bp"]:
            return False
        if write_fasta:
            fa_name = split_info.get("fasta_file")
            if not fa_name:
                return False
            fa_file = out_dir / fa_name
            if not fa_file.exists() or fa_file.stat().st_size == 0:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & prepare GRCh38 primary assembly for DeltaKmer pretraining."
    )
    parser.add_argument(
        "--out-dir",
        default="/content/data/grch38",
        help="Destination directory on Colab VM or local machine (default: /content/data/grch38)",
    )
    parser.add_argument(
        "--chr22-only",
        action="store_true",
        help="Fast Phase 0 verification mode: download & prepare chr22 only",
    )
    parser.add_argument(
        "--no-fasta",
        action="store_true",
        help="Skip writing uncompressed split .fa files (write uint8 .bin + manifest.json only)",
    )
    parser.add_argument(
        "--keep-gz",
        action="store_true",
        help="Keep raw downloaded .fa.gz files in <out-dir>/raw_gz after processing",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent chromosome downloads (default: 4)",
    )
    parser.add_argument(
        "--base-url",
        default=UCSC_BASE_URL,
        help="Base URL for GRCh38 per-chromosome .fa.gz files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-prepare even if manifest.json and output files already exist",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_fasta = not args.no_fasta
    mode = "chr22_only" if args.chr22_only else "full_grch38"

    if not args.force and is_already_prepared(out_dir, mode=mode, write_fasta=write_fasta):
        print(f"[prepare_grch38] Already prepared ({mode}) at {out_dir}. Pass --force to rebuild.")
        return

    t0 = time.time()
    if args.chr22_only:
        split_plan = {"test": TEST_CHROMS}
    else:
        split_plan = {
            "train": TRAIN_CHROMS,
            "val": VAL_CHROMS,
            "test": TEST_CHROMS,
        }

    all_chroms = [c for chroms in split_plan.values() for c in chroms]
    gz_dir = out_dir / "raw_gz"
    gz_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[prepare_grch38] Downloading {len(all_chroms)} GRCh38 chromosome(s) "
        f"(mode={mode}, workers={args.workers}) to {gz_dir}...",
        flush=True,
    )
    gz_paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(download_chrom_gz, chrom, gz_dir, args.base_url): chrom
            for chrom in all_chroms
        }
        for fut in as_completed(futs):
            chrom = futs[fut]
            path = fut.result()
            gz_paths[chrom] = path
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[prepare_grch38] Downloaded {chrom}.fa.gz ({size_mb:.1f} MiB)", flush=True)

    splits_meta: dict[str, dict[str, object]] = {}
    for split_name, chroms in split_plan.items():
        splits_meta[split_name] = process_split(
            split_name=split_name,
            chroms=chroms,
            gz_paths=gz_paths,
            out_dir=out_dir,
            write_fasta=write_fasta,
        )

    if not args.keep_gz:
        for p in gz_paths.values():
            p.unlink(missing_ok=True)
        try:
            gz_dir.rmdir()
        except OSError:
            pass

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "dataset": "GRCh38_primary_assembly",
        "source": args.base_url,
        "mode": mode,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": elapsed,
        "token_encoding": {
            "PAD": 0,
            "MASK": 1,
            "N": N_ID,
            "A": A_ID,
            "C": C_ID,
            "G": G_ID,
            "T": T_ID,
            "BOS": 7,
        },
        "splits": splits_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_bp = sum(int(s["total_bp"]) for s in splits_meta.values())
    total_non_n = sum(int(s["non_n_bp"]) for s in splits_meta.values())
    print(
        f"[prepare_grch38] Done in {elapsed:.1f}s! "
        f"Total={total_bp:,} bp (non-N={total_non_n:,} bp). Manifest: {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
