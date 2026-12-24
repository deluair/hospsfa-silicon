#!/usr/bin/env python3
"""Fetch, validate, and pack primary CMS HCRIS Hospital Provider Cost Report data.

Primary source:
  Centers for Medicare & Medicaid Services (CMS), Hospital Provider Cost Report
  (Form CMS-2552-10, FY2024 Final public release, updated 2026-10-05).
  Catalog: https://data.cms.gov/provider-compliance/cost-report/hospital-provider-cost-report

Modes (mutually exclusive):
  --download / --refresh : Download raw CMS CSV (if missing or --refresh), build
                           cleaned estimation sample, waterfall JSON, binary kernel
                           input, and write data/manifest.json.
  --verify               : Strictly read-only, fail-closed verification of the exact
                           expected file set under data/ against data/manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

CMS_FY2024_URL = (
    "https://data.cms.gov/sites/default/files/2026-10/"
    "46b1f5a0-a9dd-4431-beee-2ee7194b4135/CostReport_2024_Final.csv"
)
CMS_DATASET_PAGE = (
    "https://data.cms.gov/provider-compliance/cost-report/hospital-provider-cost-report"
)

RAW_CSV_REL = "raw/CostReport_2024_Final.csv"
CLEAN_CSV_REL = "cms_hcris_fy2024_sth.csv"
WATERFALL_REL = "sample_waterfall.json"
INPUT_BIN_REL = "hospsfa_input.bin"

EXPECTED_DATA_FILES = frozenset({
    RAW_CSV_REL,
    CLEAN_CSV_REL,
    WATERFALL_REL,
    INPUT_BIN_REL,
    "manifest.json",
})

INPUT_MAGIC = 0x41465350534F4801  # "HOSPSFA\x01"
INPUT_VERSION = 1
DEFAULT_B = 500
DEFAULT_SEED = 202405225510
DEFAULT_MAX_ITER = 60
DEFAULT_BOOT_MAX_ITER = 60
DEFAULT_TOL = 1e-10

FEATURE_NAMES = [
    "const",
    "ln_discharges",
    "ln_outpatient_chg",
    "ln_wage_fte",
    "ln_beds",
    "half_ln_discharges_sq",
    "half_ln_outpatient_sq",
    "ln_discharges_x_ln_outpatient",
    "half_ln_wage_sq",
    "half_ln_beds_sq",
    "ln_discharges_x_ln_wage",
    "ln_outpatient_x_ln_wage",
    "ln_alos",
    "rural",
    "teaching",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_days(begin_s: str, end_s: str) -> int:
    try:
        d1 = datetime.strptime(begin_s.strip(), "%m/%d/%Y")
        d2 = datetime.strptime(end_s.strip(), "%m/%d/%Y")
        return (d2 - d1).days + 1
    except ValueError:
        return -1


def parse_float(val: str) -> float:
    try:
        x = float(val.strip())
        return x if math.isfinite(x) else float("nan")
    except (ValueError, AttributeError):
        return float("nan")


def ownership_group(ctrl_code: int) -> int:
    """Map CMS Form 2552-10 Worksheet S-2 Line 21 Type of Control to 3 groups.
    0 = Voluntary Nonprofit (codes 1-2)
    1 = Proprietary / For-Profit (codes 3-6)
    2 = Governmental (codes 7-13)
    """
    if 1 <= ctrl_code <= 2:
        return 0
    if 3 <= ctrl_code <= 6:
        return 1
    if 7 <= ctrl_code <= 13:
        return 2
    raise ValueError(f"Unexpected CMS Type of Control code: {ctrl_code}")


def download_raw_csv(dest: Path, refresh: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not refresh:
        return
    tmp = dest.with_suffix(".csv.tmp")
    cmd = [
        "curl",
        "-sSfL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-o",
        str(tmp),
        CMS_FY2024_URL,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"curl failed (rc={res.returncode}): {res.stderr.strip()}")
    if tmp.stat().st_size < 1_000_000:
        tmp.unlink()
        raise RuntimeError("Downloaded CMS CSV unexpectedly small (<1 MB)")
    os.replace(tmp, dest)


def build_estimation_dataset(raw_csv: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with raw_csv.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    n_raw = len(rows)
    sth_rows = [r for r in rows if r.get("CCN Facility Type", "").strip() == "STH"]
    n_sth = len(sth_rows)

    full_yr_rows = [
        r
        for r in sth_rows
        if 350 <= parse_days(r.get("Fiscal Year Begin Date", ""), r.get("Fiscal Year End Date", "")) <= 380
    ]
    n_full_yr = len(full_yr_rows)

    # Deduplicate by Provider CCN if multiple filings exist (keep highest rpt_rec_num)
    by_ccn: dict[str, dict[str, str]] = {}
    for r in full_yr_rows:
        ccn = r.get("Provider CCN", "").strip()
        if not ccn:
            continue
        prev = by_ccn.get(ccn)
        if prev is None or int(r.get("rpt_rec_num", "0")) > int(prev.get("rpt_rec_num", "0")):
            by_ccn[ccn] = r
    dedup_rows = [by_ccn[k] for k in sorted(by_ccn.keys())]
    n_unique_ccn = len(dedup_rows)

    positive_records: list[dict[str, Any]] = []
    for r in dedup_rows:
        total_costs = parse_float(r.get("Total Costs", ""))
        discharges = parse_float(r.get("Total Discharges (V + XVIII + XIX + Unknown)", ""))
        ip_days = parse_float(r.get("Total Days (V + XVIII + XIX + Unknown)", ""))
        op_charges = parse_float(r.get("Outpatient Total Charges", ""))
        beds = parse_float(r.get("Number of Beds", ""))
        fte = parse_float(r.get("FTE - Employees on Payroll", ""))
        salaries = parse_float(r.get("Total Salaries From Worksheet A", ""))
        interns = parse_float(r.get("Number of Interns and Residents (FTE)", ""))
        ru = r.get("Rural Versus Urban", "").strip()
        ctrl_s = r.get("Type of Control", "").strip()
        state = r.get("State Code", "").strip()

        if not (
            total_costs > 0.0
            and discharges > 0.0
            and ip_days > 0.0
            and op_charges > 0.0
            and beds > 0.0
            and fte > 0.0
            and salaries > 0.0
        ):
            continue
        if ru not in ("U", "R") or not ctrl_s.isdigit() or not state:
            continue
        ctrl_code = int(ctrl_s)
        if not (1 <= ctrl_code <= 13):
            continue

        wage_fte = salaries / fte
        alos = ip_days / discharges
        positive_records.append({
            "rpt_rec_num": r.get("rpt_rec_num", "").strip(),
            "provider_ccn": r.get("Provider CCN", "").strip(),
            "hospital_name": r.get("Hospital Name", "").strip(),
            "state": state,
            "rural": 1 if ru == "R" else 0,
            "teaching": 1 if (math.isfinite(interns) and interns > 0.0) else 0,
            "control_code": ctrl_code,
            "ownership": ownership_group(ctrl_code),
            "total_costs": total_costs,
            "discharges": discharges,
            "ip_days": ip_days,
            "alos": alos,
            "outpatient_charges": op_charges,
            "beds": beds,
            "fte": fte,
            "salaries": salaries,
            "wage_fte": wage_fte,
        })
    n_positive = len(positive_records)

    # Plausibility bounds removing extreme reporting anomalies:
    # annual wage per FTE in [$15k, $350k], discharges >= 10, beds >= 5, FTE >= 5
    clean_records = [
        rec
        for rec in positive_records
        if 15_000.0 <= rec["wage_fte"] <= 350_000.0
        and rec["discharges"] >= 10.0
        and rec["beds"] >= 5.0
        and rec["fte"] >= 5.0
    ]
    n_final = len(clean_records)

    # Sort deterministically by (state, provider_ccn)
    clean_records.sort(key=lambda rec: (rec["state"], rec["provider_ccn"]))

    states_sorted = sorted({rec["state"] for rec in clean_records})
    state_to_id = {st: idx for idx, st in enumerate(states_sorted)}
    for rec in clean_records:
        rec["cluster_id"] = state_to_id[rec["state"]]

    own_counts = Counter(rec["ownership"] for rec in clean_records)
    waterfall = {
        "source": "CMS Hospital Provider Cost Report (Form CMS-2552-10, FY2024 Final)",
        "source_url": CMS_FY2024_URL,
        "dataset_page": CMS_DATASET_PAGE,
        "steps": [
            {"stage": "raw_fy2024_cost_reports", "count": n_raw, "dropped": 0, "rule": "All rows in CostReport_2024_Final.csv"},
            {"stage": "short_term_acute_care_sth", "count": n_sth, "dropped": n_raw - n_sth, "rule": "CCN Facility Type == 'STH'"},
            {"stage": "full_fiscal_year_350_380d", "count": n_full_yr, "dropped": n_sth - n_full_yr, "rule": "Reporting period length in [350, 380] days"},
            {"stage": "unique_provider_ccn", "count": n_unique_ccn, "dropped": n_full_yr - n_unique_ccn, "rule": "One filing per Provider CCN (latest rpt_rec_num)"},
            {"stage": "positive_core_variables", "count": n_positive, "dropped": n_unique_ccn - n_positive, "rule": "Positive Total Costs, Discharges, IP Days, OP Charges, Beds, FTE, Salaries; valid Rural/Urban, Control, State"},
            {"stage": "plausibility_screen_final", "count": n_final, "dropped": n_positive - n_final, "rule": "Wage/FTE in [$15k, $350k], Discharges >= 10, Beds >= 5, FTE >= 5"},
        ],
        "final_n": n_final,
        "num_states_clusters": len(states_sorted),
        "states": states_sorted,
        "ownership_counts": {
            "nonprofit": own_counts[0],
            "for_profit": own_counts[1],
            "government": own_counts[2],
        },
        "rural_count": sum(rec["rural"] for rec in clean_records),
        "teaching_count": sum(rec["teaching"] for rec in clean_records),
        "feature_names": FEATURE_NAMES,
    }
    return waterfall, clean_records


def write_outputs(waterfall: dict[str, Any], records: list[dict[str, Any]]) -> None:
    clean_csv = DATA_DIR / CLEAN_CSV_REL
    fieldnames = [
        "rpt_rec_num",
        "provider_ccn",
        "hospital_name",
        "state",
        "cluster_id",
        "ownership",
        "control_code",
        "rural",
        "teaching",
        "total_costs",
        "discharges",
        "ip_days",
        "alos",
        "outpatient_charges",
        "beds",
        "fte",
        "salaries",
        "wage_fte",
    ]
    with clean_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    # Build centered translog design matrix (P x N column-major)
    n = len(records)
    p = len(FEATURE_NAMES)
    g = waterfall["num_states_clusters"]

    ln_c = [math.log(r["total_costs"]) for r in records]
    raw_ly1 = [math.log(r["discharges"]) for r in records]
    raw_ly2 = [math.log(r["outpatient_charges"]) for r in records]
    raw_lw = [math.log(r["wage_fte"]) for r in records]
    raw_lk = [math.log(r["beds"]) for r in records]
    raw_lalos = [math.log(r["alos"]) for r in records]

    m_ly1 = sum(raw_ly1) / n
    m_ly2 = sum(raw_ly2) / n
    m_lw = sum(raw_lw) / n
    m_lk = sum(raw_lk) / n
    m_lalos = sum(raw_lalos) / n

    waterfall["log_centering_means"] = {
        "ln_discharges": m_ly1,
        "ln_outpatient_chg": m_ly2,
        "ln_wage_fte": m_lw,
        "ln_beds": m_lk,
        "ln_alos": m_lalos,
    }

    ly1 = [v - m_ly1 for v in raw_ly1]
    ly2 = [v - m_ly2 for v in raw_ly2]
    lw = [v - m_lw for v in raw_lw]
    lk = [v - m_lk for v in raw_lk]
    lalos = [v - m_lalos for v in raw_lalos]
    rural = [float(r["rural"]) for r in records]
    teach = [float(r["teaching"]) for r in records]

    cols = [
        [1.0] * n,
        ly1,
        ly2,
        lw,
        lk,
        [0.5 * v * v for v in ly1],
        [0.5 * v * v for v in ly2],
        [a * b for a, b in zip(ly1, ly2)],
        [0.5 * v * v for v in lw],
        [0.5 * v * v for v in lk],
        [a * b for a, b in zip(ly1, lw)],
        [a * b for a, b in zip(ly2, lw)],
        lalos,
        rural,
        teach,
    ]
    assert len(cols) == p

    # Write sample_waterfall.json
    wf_path = DATA_DIR / WATERFALL_REL
    wf_path.write_text(json.dumps(waterfall, indent=2) + "\n", encoding="utf-8")

    # Pack binary input (96-byte header + y + X(col-major) + cluster_id + ownership)
    header = struct.pack(
        "<QIIIIIIQIIIIIIIIII dQ".replace(" ", ""),
        INPUT_MAGIC,
        INPUT_VERSION,
        0,  # flags = 0 (full SFA + cluster bootstrap)
        n,
        p,
        DEFAULT_B,
        g,
        DEFAULT_SEED,
        DEFAULT_MAX_ITER,
        DEFAULT_BOOT_MAX_ITER,
        1,   # y1_col
        2,   # y2_col
        5,   # y1y1_col
        6,   # y2y2_col
        7,   # y1y2_col
        10,  # y1w_col
        11,  # y2w_col
        3,   # w_col
        DEFAULT_TOL,
        0,   # reserved
    )
    assert len(header) == 96

    bin_path = DATA_DIR / INPUT_BIN_REL
    with bin_path.open("wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{n}d", *ln_c))
        for col in cols:
            f.write(struct.pack(f"<{n}d", *col))
        f.write(struct.pack(f"<{n}I", *(r["cluster_id"] for r in records)))
        f.write(struct.pack(f"<{n}I", *(r["ownership"] for r in records)))

    expected_size = 96 + 8 * (p + 2) * n
    actual_size = bin_path.stat().st_size
    assert actual_size == expected_size, f"Size mismatch: {actual_size} != {expected_size}"


def write_manifest() -> None:
    tracked = sorted(EXPECTED_DATA_FILES - {"manifest.json"})
    entries = {}
    for rel in tracked:
        fp = DATA_DIR / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Expected data file missing before manifest write: {rel}")
        entries[rel] = {
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    manifest = {
        "schema_version": 1,
        "dataset": "CMS Hospital Provider Cost Report (Form CMS-2552-10, FY2024 Final)",
        "primary_source_url": CMS_FY2024_URL,
        "dataset_page": CMS_DATASET_PAGE,
        "files": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify_manifest_readonly() -> int:
    """Strictly read-only, fail-closed exact-set verification of data/."""
    if DATA_DIR.is_symlink() or not DATA_DIR.is_dir():
        print("FAIL: data/ directory is missing or is a symlink", file=sys.stderr)
        return 1
    if MANIFEST_PATH.is_symlink() or not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing or is a symlink", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: invalid data/manifest.json: {exc}", file=sys.stderr)
        return 1

    files_spec = manifest.get("files")
    if not isinstance(files_spec, dict):
        print("FAIL: manifest missing 'files' dict", file=sys.stderr)
        return 1

    expected_tracked = EXPECTED_DATA_FILES - {"manifest.json"}
    manifest_keys = set(files_spec.keys())
    if manifest_keys != expected_tracked:
        missing_k = sorted(expected_tracked - manifest_keys)
        extra_k = sorted(manifest_keys - expected_tracked)
        print(
            f"FAIL: manifest file set mismatch (missing={missing_k}, extra={extra_k})",
            file=sys.stderr,
        )
        return 1

    # Enumerate ALL entries under data/ without following symlinks; reject ANY symlink or stray dir
    expected_dirs = {"raw"}
    actual_dirs: set[str] = set()
    actual_files: set[str] = set()
    for root, dirs, filenames in os.walk(DATA_DIR, followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p / d
            rel_d = dp.relative_to(DATA_DIR).as_posix()
            if dp.is_symlink():
                print(f"FAIL: symlinked directory forbidden under data/: {rel_d}", file=sys.stderr)
                return 1
            actual_dirs.add(rel_d)
        for fn in filenames:
            fp = root_p / fn
            rel = fp.relative_to(DATA_DIR).as_posix()
            if fp.is_symlink() or not fp.is_file():
                print(f"FAIL: non-regular or symlinked file forbidden under data/: {rel}", file=sys.stderr)
                return 1
            actual_files.add(rel)

    if actual_dirs != expected_dirs:
        missing_d = sorted(expected_dirs - actual_dirs)
        extra_d = sorted(actual_dirs - expected_dirs)
        print(
            f"FAIL: data/ subdirectory set mismatch (missing={missing_d}, extra={extra_d})",
            file=sys.stderr,
        )
        return 1

    if actual_files != EXPECTED_DATA_FILES:
        missing = sorted(EXPECTED_DATA_FILES - actual_files)
        extra = sorted(actual_files - EXPECTED_DATA_FILES)
        print(
            f"FAIL: data/ exact file set mismatch (missing={missing}, extra={extra})",
            file=sys.stderr,
        )
        return 1

    for rel in sorted(expected_tracked):
        spec = files_spec[rel]
        fp = DATA_DIR / rel
        if not fp.is_file() or fp.is_symlink():
            print(f"FAIL: {rel} is not a regular file", file=sys.stderr)
            return 1
        actual_bytes = fp.stat().st_size
        if actual_bytes != spec.get("bytes"):
            print(
                f"FAIL: {rel} size mismatch (actual={actual_bytes}, expected={spec.get('bytes')})",
                file=sys.stderr,
            )
            return 1
        actual_sha = sha256_file(fp)
        if actual_sha != spec.get("sha256"):
            print(
                f"FAIL: {rel} SHA-256 mismatch (actual={actual_sha}, expected={spec.get('sha256')})",
                file=sys.stderr,
            )
            return 1

    print(f"OK: verified {len(expected_tracked)} pinned CMS data files against data/manifest.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify CMS HCRIS FY2024 Hospital Provider Cost Report data."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download raw CMS CSV if missing, process sample, pack binary, write manifest.",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download of raw CMS CSV, rebuild all derived files, rewrite manifest.",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Strictly read-only exact-set SHA-256 verification against data/manifest.json.",
    )
    args = parser.parse_args()

    if args.verify:
        return verify_manifest_readonly()

    raw_csv = DATA_DIR / RAW_CSV_REL
    download_raw_csv(raw_csv, refresh=args.refresh)
    waterfall, records = build_estimation_dataset(raw_csv)
    write_outputs(waterfall, records)
    write_manifest()
    print(
        f"Built CMS HCRIS FY2024 estimation dataset: N={waterfall['final_n']}, "
        f"P={len(FEATURE_NAMES)}, G={waterfall['num_states_clusters']}, B={DEFAULT_B}"
    )
    return verify_manifest_readonly()


if __name__ == "__main__":
    raise SystemExit(main())
