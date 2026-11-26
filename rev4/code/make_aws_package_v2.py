"""Build the upload package for the AWS share of the v2 development run (LOCK_V2_KO.md 8, stage 3).

Contents: the code needed by bench_stage1.py / r4_v2_dev_eval.py / run_v2.py, the AWS scripts, the lock document,
and exactly the data files the loader opens (traced 2026-11-26). Excluded: API-key code (keys.py, download_*.py) and
everything else. A MANIFEST with SHA-256 of every file is written into the zip (input to the B freeze).

  python rev4/code/make_aws_package_v2.py [--out ~/Downloads/KOSPI_v2_aws.zip]
"""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
EXCLUDE = {"keys.py"}
DATA = ["daily_dataset/daily_firms.parquet", "daily_dataset/daily_market.parquet",
        "daily_dataset/audit_daily_index_replication.csv", "inputs/market_indices.csv",
        "rev4/data/processed/firm_daily_extra.parquet", "rev4/data/processed/firm_quarterly.parquet",
        "rev4/data/processed/market_daily_extra.parquet", "rev4/data/processed/relations.parquet"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Downloads" / "KOSPI_v2_aws.zip"))
    args = ap.parse_args()
    files = []
    for folder in ("code", "rev3/code", "rev4/code"):
        files += [p for p in sorted((ROOT / folder).glob("*.py"))
                  if p.name not in EXCLUDE and not p.name.startswith("download_")]
    files += sorted((ROOT / "rev4" / "aws").glob("*"))
    files += [ROOT / "rev4" / "poster" / "LOCK_V2_KO.md"]
    files += [ROOT / d for d in DATA]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    manifest = []
    with zipfile.ZipFile(args.out, "w") as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            comp = zipfile.ZIP_STORED if p.suffix == ".parquet" else zipfile.ZIP_DEFLATED
            z.write(p, f"KOSPI_v2/{rel}", compress_type=comp)
            manifest.append(f"{sha(p)}  {rel}")
        z.writestr("KOSPI_v2/MANIFEST_SHA256.txt", "\n".join(manifest) + "\n")
    size = Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out} ({size:.0f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
