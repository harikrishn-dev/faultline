#!/usr/bin/env python3
"""Download RCAEval dataset from HuggingFace Parquet mirror with SHA-256 checksums and resume.

Dataset: https://huggingface.co/datasets/phamquiluan/RCAEval (MIT License)
Citation: Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems" (arXiv:2412.17015)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HF_BASE_URL = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"
USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    rel_path: str,
    dest: Path,
    expected_sha: str | None = None,
    retries: int = 3,
    timeout: int = 60,
) -> tuple[str, str, bool]:
    """Download a single file with resume-by-checksum and retries.

    Returns (rel_path, sha256, downloaded_now).
    """
    def _is_valid_file(fp: Path) -> bool:
        if not fp.exists() or fp.stat().st_size == 0:
            return False
        if fp.suffix == ".parquet":
            if fp.stat().st_size < 8:
                return False
            with fp.open("rb") as fh:
                fh.seek(-4, 2)
                return fh.read(4) == b"PAR1"
        return True

    if _is_valid_file(dest):
        actual = sha256_file(dest)
        if expected_sha is None or actual == expected_sha:
            return rel_path, actual, False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{HF_BASE_URL}/{rel_path}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            if not _is_valid_file(tmp):
                raise ValueError(f"Truncated or invalid file downloaded for {rel_path}")
            actual = sha256_file(tmp)
            if expected_sha and actual != expected_sha:
                raise ValueError(f"Checksum mismatch for {rel_path}: {actual} != {expected_sha}")
            tmp.replace(dest)
            return rel_path, actual, True
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 6.0))
    raise RuntimeError(f"Failed to download {rel_path} after {retries} attempts: {last_err}")


def select_cases(df: pd.DataFrame, suite: str, sample: int | None, seed: int) -> pd.DataFrame:
    if suite != "all":
        df = df[df["suite"] == suite].copy()
    if sample is not None and sample > 0:
        parts = []
        for _, grp in df.groupby(["suite", "system"], sort=True):
            n_take = min(len(grp), max(1, sample // max(1, df["system"].nunique())))
            parts.append(grp.sample(n=n_take, random_state=seed))
        df = pd.concat(parts, ignore_index=True)
    return df.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RCAEval Parquet dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/rcaeval"))
    parser.add_argument("--suite", choices=["RE1", "RE2", "RE3", "all"], default="all")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Stratified sample count per suite (e.g., 15 downloads ~5 per system per suite).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--skip-traces",
        action="store_true",
        help="Skip traces.parquet files (not recommended for full RE2/RE3 runs).",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    checksum_path = out_dir / "checksums.json"
    checksums: dict[str, str] = {}
    if checksum_path.exists():
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))

    # Always fetch cases.parquet first
    cases_path = out_dir / "cases.parquet"
    rel, digest, _ = download_file("cases.parquet", cases_path, checksums.get("cases.parquet"))
    checksums[rel] = digest

    df = pd.read_parquet(cases_path)
    selected = select_cases(df, args.suite, args.sample, args.seed)
    print(
        f"Selected {len(selected)} cases (suite={args.suite}, sample={args.sample}) "
        f"from {len(df)} total RCAEval cases."
    )

    tasks: list[tuple[str, Path]] = []
    for row in selected.itertuples(index=False):
        case_name = str(row.case)
        tasks.append((f"{case_name}/inject_time.txt", out_dir / case_name / "inject_time.txt"))
        tasks.append((f"{case_name}/metrics.parquet", out_dir / case_name / "metrics.parquet"))
        if bool(row.has_logs):
            tasks.append((f"{case_name}/logs.parquet", out_dir / case_name / "logs.parquet"))
        if bool(row.has_traces) and not args.skip_traces:
            tasks.append((f"{case_name}/traces.parquet", out_dir / case_name / "traces.parquet"))

    downloaded = 0
    skipped = 0
    failed: list[tuple[str, str]] = []
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(download_file, rel, dest, checksums.get(rel)): rel
            for rel, dest in tasks
        }
        for i, fut in enumerate(as_completed(futs), 1):
            rel_path = futs[fut]
            try:
                rel_out, digest_out, did_dl = fut.result()
                checksums[rel_out] = digest_out
                if did_dl:
                    downloaded += 1
                else:
                    skipped += 1
            except Exception as exc:
                failed.append((rel_path, str(exc)))
            if i % 100 == 0 or i == len(tasks):
                elapsed = time.monotonic() - t0
                print(
                    f"  [{i}/{len(tasks)}] downloaded={downloaded} skipped={skipped} "
                    f"failed={len(failed)} ({elapsed:.1f}s)",
                    flush=True,
                )

    checksum_path.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
    if failed:
        print(f"WARNING: {len(failed)} files failed:", file=sys.stderr)
        for rel_p, err in failed[:10]:
            print(f"  {rel_p}: {err}", file=sys.stderr)
        return 1
    print(f"Done. Manifest saved to {checksum_path} ({len(checksums)} files verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
