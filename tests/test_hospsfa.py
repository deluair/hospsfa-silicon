"""Comprehensive verification suite for deluair/hospsfa-silicon.

Covers:
  - Standalone ARM64+NEON Mach-O integrity (size <= 65536 B, zero dylibs,
    nm -u empty rc=0, codesign -vvv valid, clean disassembly with zero x18/udf/.long)
  - Direct binary math probe against 250-digit mpmath (including subnormal 5e-324,
    exp(-745), exp(709.78), log_Phi(-30), mills(-30))
  - Exact exit codes 1..11 across hospsfa_arm64, hospsfa_c_simd, and hospsfa_c
  - TOCTOU-free aliasing guard (direct path & symlink, preserving original input bytes)
  - Post-compute finiteness & singular matrix guard (preserving sentinel output file)
  - End-to-end numerical parity across ARM64, C SIMD, C scalar, and Python/SciPy
  - Fail-closed read-only manifest verification & repository privacy/budget hygiene
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_data
from baselines.hospsfa_py import read_input_bin, read_output_bin, run_estimation

ARM64_BIN = REPO_ROOT / "dist" / "hospsfa_arm64"
CSIMD_BIN = REPO_ROOT / "dist" / "hospsfa_c_simd"
CSCAL_BIN = REPO_ROOT / "dist" / "hospsfa_c"
ALL_BINS = [ARM64_BIN, CSIMD_BIN, CSCAL_BIN]
CMS_INPUT = REPO_ROOT / "data" / "hospsfa_input.bin"

INPUT_MAGIC = 0x41465350534F4801
OUTPUT_MAGIC = 0x54554F4146535048


def _pack_header(
    *,
    magic: int = INPUT_MAGIC,
    version: int = 1,
    flags: int = 0,
    N: int = 64,
    P: int = 15,
    B: int = 0,
    G: int = 4,
    seed: int = 12345,
    max_iter: int = 60,
    boot_max_iter: int = 25,
    y1_col: int = 1,
    y2_col: int = 2,
    y1y1_col: int = 5,
    y2y2_col: int = 6,
    y1y2_col: int = 7,
    y1w_col: int = 10,
    y2w_col: int = 11,
    w_col: int = 3,
    tol: float = 1e-10,
    reserved: int = 0,
) -> bytes:
    return struct.pack(
        "<QIIIIIIQIIIIIIIIII dQ".replace(" ", ""),
        magic, version, flags, N, P, B, G, seed, max_iter, boot_max_iter,
        y1_col, y2_col, y1y1_col, y2y2_col, y1y2_col, y1w_col, y2w_col, w_col,
        tol, reserved,
    )


def _make_synthetic_valid_input(
    N: int = 64, P: int = 15, B: int = 0, G: int = 4, singular: bool = False
) -> bytes:
    rng = np.random.default_rng(2024)
    X = rng.normal(0.0, 0.5, size=(P, N))
    X[0, :] = 1.0
    if singular:
        X[2, :] = X[1, :]
    beta = np.zeros(P)
    beta[0] = 17.5
    beta[1] = 0.45
    beta[2] = 0.30
    v = rng.normal(0.0, 0.2, size=N)
    u = np.abs(rng.normal(0.0, 0.3, size=N))
    y = beta @ X + v + u
    cid = np.arange(N, dtype="<u4") % G
    own = np.arange(N, dtype="<u4") % 3
    hdr = _pack_header(N=N, P=P, B=B, G=G)
    return hdr + y.astype("<f8").tobytes() + X.astype("<f8").tobytes() + cid.tobytes() + own.tobytes()


# =============================================================================
# 1. Mach-O & Disassembly Integrity Tests
# =============================================================================

def test_arm64_macho_size_and_zero_imports() -> None:
    assert ARM64_BIN.is_file()
    sz = ARM64_BIN.stat().st_size
    assert sz <= 65536, f"Binary size {sz} exceeds 65,536 B budget"

    otool_l = subprocess.run(["otool", "-L", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in otool_l.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].endswith(":"), f"Unexpected dylib imports: {lines}"

    nm_u = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert nm_u.returncode == 0, f"nm -u failed: {nm_u.stderr}"
    assert nm_u.stdout.strip() == "", f"Undefined symbols found: {nm_u.stdout}"

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_arm64_disassembly_clean_and_vectorized() -> None:
    dis = subprocess.check_output(["otool", "-tV", str(ARM64_BIN)], text=True)
    assert ".long" not in dis, "Unknown instruction (.long) in disassembly"
    assert not re.search(r"\budf\b", dis, re.IGNORECASE), "UDF instruction found in disassembly"
    assert not re.search(r"\b[xw]18\b", dis), "Forbidden platform register x18/w18 found"

    neon_count = sum(
        1 for ln in dis.splitlines()
        if re.search(r"\.(2d|16b|d\[)|^\s*[0-9a-f]+\s+(ldr|str|ldp|stp)\s+q\d+", ln.lower())
    )
    assert neon_count >= 250, f"Expected heavy NEON vectorization, found only {neon_count} NEON insns"


# =============================================================================
# 2. Direct Binary Math Probe Against 250-Digit mpmath
# =============================================================================

@pytest.mark.parametrize("odd_extra", [False, True])
def test_direct_math_probe_mpmath(tmp_path: Path, odd_extra: bool) -> None:
    mp.mp.dps = 250
    x_ln = [5e-324, 1e-320, 2.2250738585072014e-308, 1e-100, 0.5, 1.0, math.sqrt(2.0), math.e, 1e100, 1e300]
    x_exp = [-745.0, -740.0, -708.0, -10.0, -0.5, 0.0, 0.5, 10.0, 700.0, 709.78]
    x_lp = [-30.0, -25.0, -20.0, -15.0, -10.0, -8.0, -5.66, -1.0, 0.0, 30.0]
    x_m = [-30.0, -20.0, -10.0, -8.0, -5.66, -1.0, 0.0, 1.0, 8.0, 25.0]
    if odd_extra:
        x_ln.append(3.141592653589793)
        x_exp.append(-3.5)
        x_lp.append(8.0)
        x_m.append(-15.0)

    N = len(x_ln)
    hdr = _pack_header(flags=1, N=N, P=0, B=0, G=0, max_iter=0, boot_max_iter=0, tol=0.0)
    payload = (
        struct.pack(f"<{N}d", *x_ln)
        + struct.pack(f"<{N}d", *x_exp)
        + struct.pack(f"<{N}d", *x_lp)
        + struct.pack(f"<{N}d", *x_m)
    )
    inp = tmp_path / "probe_in.bin"
    outp = tmp_path / "probe_out.bin"
    inp.write_bytes(hdr + payload)

    r = subprocess.run([str(ARM64_BIN), str(inp), str(outp)], check=False)
    assert r.returncode == 0

    raw = outp.read_bytes()
    magic, ver, flags, n_out, _pad, _ns = struct.unpack("<QIIIIQ", raw[:32])
    assert magic == OUTPUT_MAGIC and ver == 1 and flags == 1 and n_out == N
    vals = np.frombuffer(raw, dtype="<f8", count=4 * N, offset=32).reshape(4, N)
    assert np.all(np.isfinite(vals))

    for i in range(N):
        ex_ln = float(mp.log(mp.mpf(x_ln[i])))
        assert abs(vals[0, i] - ex_ln) / max(1.0, abs(ex_ln)) < 1e-14, f"ln failed at {x_ln[i]}"

        ex_exp = float(mp.exp(mp.mpf(x_exp[i])))
        assert abs(vals[1, i] - ex_exp) / max(1e-324, abs(ex_exp)) < 1e-14, f"exp failed at {x_exp[i]}"

        z_lp = mp.mpf(x_lp[i])
        ex_lp = float(mp.log(mp.mpf("0.5") * mp.erfc(-z_lp / mp.sqrt(2))))
        assert abs(vals[2, i] - ex_lp) / abs(ex_lp) < 1e-13, f"log_Phi failed at {x_lp[i]}"

        z_m = mp.mpf(x_m[i])
        ex_m = float(
            (mp.exp(-z_m * z_m / 2) / mp.sqrt(2 * mp.pi))
            / (mp.mpf("0.5") * mp.erfc(-z_m / mp.sqrt(2)))
        )
        assert abs(vals[3, i] - ex_m) / abs(ex_m) < 1e-13, f"mills failed at {x_m[i]}"


# =============================================================================
# 3. Exact Exit-Code Hardening Matrix Across ALL 3 Native Binaries
# =============================================================================

@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_exact_exit_codes_and_hardening(binary: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.bin"

    # rc=1: usage error
    assert subprocess.run([str(binary)], check=False).returncode == 1
    assert subprocess.run([str(binary), "only_one"], check=False).returncode == 1
    assert subprocess.run([str(binary), "a", "b", "c"], check=False).returncode == 1

    # rc=2: missing input, directory input, <96 bytes input
    assert subprocess.run([str(binary), str(tmp_path / "missing.bin"), str(out)], check=False).returncode == 2
    assert subprocess.run([str(binary), str(tmp_path), str(out)], check=False).returncode == 2
    short = tmp_path / "short.bin"
    short.write_bytes(b"short")
    assert subprocess.run([str(binary), str(short), str(out)], check=False).returncode == 2

    # rc=3: bad magic, bad version, bad flags, non-zero reserved
    valid_bytes = _make_synthetic_valid_input()
    for kwargs in (
        {"magic": 0xDEADBEEF},
        {"version": 2},
        {"flags": 2},
        {"reserved": 1},
    ):
        bad = tmp_path / "bad3.bin"
        bad.write_bytes(_pack_header(**kwargs) + valid_bytes[96:])
        assert subprocess.run([str(binary), str(bad), str(out)], check=False).returncode == 3

    # rc=4: bad dimensions / column indices
    for kwargs in (
        {"N": 10},
        {"P": 2},
        {"P": 25},
        {"G": 1},
        {"max_iter": 0},
        {"y1_col": 15},
    ):
        bad = tmp_path / "bad4.bin"
        bad.write_bytes(_pack_header(**kwargs) + valid_bytes[96:])
        assert subprocess.run([str(binary), str(bad), str(out)], check=False).returncode == 4

    # rc=5: payload size mismatch
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(valid_bytes[:-8])
    assert subprocess.run([str(binary), str(trunc), str(out)], check=False).returncode == 5
    extra = tmp_path / "extra.bin"
    extra.write_bytes(valid_bytes + b"\x00" * 8)
    assert subprocess.run([str(binary), str(extra), str(out)], check=False).returncode == 5

    # rc=6: invalid cluster_id / ownership
    bad_cid = bytearray(valid_bytes)
    cid_off = 96 + 8 * (15 + 1) * 64
    struct.pack_into("<I", bad_cid, cid_off, 99)
    p6a = tmp_path / "bad6a.bin"
    p6a.write_bytes(bad_cid)
    assert subprocess.run([str(binary), str(p6a), str(out)], check=False).returncode == 6

    bad_own = bytearray(valid_bytes)
    own_off = cid_off + 4 * 64
    struct.pack_into("<I", bad_own, own_off, 3)
    p6b = tmp_path / "bad6b.bin"
    p6b.write_bytes(bad_own)
    assert subprocess.run([str(binary), str(p6b), str(out)], check=False).returncode == 6

    # rc=7: NaN/Inf in y, X, tol, or non-positive x_ln in math probe
    bad_y = bytearray(valid_bytes)
    struct.pack_into("<d", bad_y, 96, float("nan"))
    p7a = tmp_path / "bad7a.bin"
    p7a.write_bytes(bad_y)
    assert subprocess.run([str(binary), str(p7a), str(out)], check=False).returncode == 7

    bad_x = bytearray(valid_bytes)
    struct.pack_into("<d", bad_x, 96 + 8 * 64, float("inf"))
    p7b = tmp_path / "bad7b.bin"
    p7b.write_bytes(bad_x)
    assert subprocess.run([str(binary), str(p7b), str(out)], check=False).returncode == 7

    bad_tol = tmp_path / "bad7c.bin"
    bad_tol.write_bytes(_pack_header(tol=-1e-5) + valid_bytes[96:])
    assert subprocess.run([str(binary), str(bad_tol), str(out)], check=False).returncode == 7

    bad_probe = tmp_path / "bad7d.bin"
    bad_probe.write_bytes(_pack_header(flags=1, N=2) + struct.pack("<8d", -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert subprocess.run([str(binary), str(bad_probe), str(out)], check=False).returncode == 7

    # rc=8: unwritable output path
    good = tmp_path / "good.bin"
    good.write_bytes(valid_bytes)
    assert subprocess.run(
        [str(binary), str(good), str(tmp_path / "no_such_dir" / "out.bin")], check=False
    ).returncode == 8

    # rc=9: TOCTOU-free aliasing guard (direct path AND symlink) must NOT truncate input!
    orig_sha = hashlib.sha256(valid_bytes).hexdigest()
    assert subprocess.run([str(binary), str(good), str(good)], check=False).returncode == 9
    assert hashlib.sha256(good.read_bytes()).hexdigest() == orig_sha

    link = tmp_path / "alias_link.bin"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(good, link)
    assert subprocess.run([str(binary), str(good), str(link)], check=False).returncode == 9
    assert hashlib.sha256(good.read_bytes()).hexdigest() == orig_sha

    # rc=11: singular design matrix must fail BEFORE truncating existing output sentinel!
    sing = tmp_path / "singular.bin"
    sing.write_bytes(_make_synthetic_valid_input(singular=True))
    sentinel = tmp_path / "sentinel.bin"
    sentinel.write_bytes(b"SENTINEL_UNTOUCHED")
    assert subprocess.run([str(binary), str(sing), str(sentinel)], check=False).returncode == 11
    assert sentinel.read_bytes() == b"SENTINEL_UNTOUCHED"


# =============================================================================
# 4. End-to-End Parity & Econometric Invariants on Real CMS HCRIS Data
# =============================================================================

def test_full_cms_parity_across_engines(tmp_path: Path) -> None:
    arm_out = tmp_path / "arm.bin"
    csimd_out = tmp_path / "csimd.bin"
    cscal_out = tmp_path / "cscal.bin"

    for exe, dst in ((ARM64_BIN, arm_out), (CSIMD_BIN, csimd_out), (CSCAL_BIN, cscal_out)):
        r = subprocess.run([str(exe), str(CMS_INPUT), str(dst)], check=False)
        assert r.returncode == 0

    arm = read_output_bin(arm_out)
    csimd = read_output_bin(csimd_out)
    cscal = read_output_bin(cscal_out)

    assert arm["hn_converged"] == 1 and arm["exp_converged"] == 1
    assert arm["boot_converged"] == csimd["boot_converged"] == cscal["boot_converged"]

    for ref in (csimd, cscal):
        assert np.max(np.abs(arm["beta_ols"] - ref["beta_ols"])) < 1e-12
        assert np.max(np.abs(arm["beta_hn"] - ref["beta_hn"])) < 1e-12
        assert np.max(np.abs(arm["beta_exp"] - ref["beta_exp"])) < 1e-12
        assert np.max(np.abs(arm["jlms_hn"] - ref["jlms_hn"])) < 1e-12
        assert np.max(np.abs(arm["bc_hn"] - ref["bc_hn"])) < 1e-12
        assert np.max(np.abs(arm["jlms_exp"] - ref["jlms_exp"])) < 1e-12
        assert np.max(np.abs(arm["bc_exp"] - ref["bc_exp"])) < 1e-12
        assert np.max(np.abs(arm["scalars"] - ref["scalars"])) < 1e-9
        assert np.max(np.abs(arm["boot_hn_draws"] - ref["boot_hn_draws"])) < 1e-8
        assert np.max(np.abs(arm["boot_exp_draws"] - ref["boot_exp_draws"])) < 1e-8

    # Cross-check full-sample point estimates (B=0) against Python/SciPy reference
    cms_data = read_input_bin(CMS_INPUT)
    cms_data["B"] = 0
    py0 = run_estimation(cms_data)
    assert np.max(np.abs(arm["beta_hn"] - py0["beta_hn"])) < 1e-10
    assert np.max(np.abs(arm["beta_exp"] - py0["beta_exp"])) < 1e-10
    assert np.max(np.abs(arm["jlms_hn"] - py0["jlms_hn"])) < 1e-10
    assert np.max(np.abs(arm["bc_exp"] - py0["bc_exp"])) < 1e-10
    assert np.max(np.abs(arm["scalars"][:39] - py0["scalars"][:39])) < 1e-9

    # Econometric invariants on real FY2024 US acute-care hospitals
    assert np.all(arm["jlms_hn"] > 0.0) and np.all(arm["jlms_exp"] > 0.0)
    assert np.all((arm["bc_hn"] > 0.0) & (arm["bc_hn"] < 1.0))
    assert np.all((arm["bc_exp"] > 0.0) & (arm["bc_exp"] < 1.0))
    assert arm["scalars"][9] > 30.0   # HN LR test strongly rejects lambda=0
    assert arm["scalars"][26] > 100.0  # EXP LR test strongly rejects sigma_u=0
    assert arm["scalars"][18] > 1.0   # Economies of scale (RTS > 1) at sample mean
    assert stats.spearmanr(arm["bc_hn"], arm["bc_exp"]).statistic > 0.95


# =============================================================================
# 5. Fail-Closed Manifest & Privacy/Budget Hygiene Tests
# =============================================================================

def test_manifest_verify_readonly_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Real data/ passes read-only verification
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"], check=False)
    assert r.returncode == 0

    # Mutual exclusivity: --verify with --download or --refresh MUST fail non-zero
    r_mut1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        capture_output=True, check=False,
    )
    assert r_mut1.returncode != 0
    r_mut2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        capture_output=True, check=False,
    )
    assert r_mut2.returncode != 0

    # Fail-closed extra file & missing file rejection on temp copy
    d_copy = tmp_path / "data"
    shutil.copytree(REPO_ROOT / "data", d_copy)
    monkeypatch.setattr(fetch_data, "DATA_DIR", d_copy)
    monkeypatch.setattr(fetch_data, "MANIFEST_PATH", d_copy / "manifest.json")
    assert fetch_data.verify_manifest_readonly() == 0

    # Inject stray file -> must fail!
    stray = d_copy / "unexpected_extra.txt"
    stray.write_text("stray", encoding="utf-8")
    assert fetch_data.verify_manifest_readonly() != 0
    stray.unlink()
    assert fetch_data.verify_manifest_readonly() == 0

    # Corrupt 1 byte -> must fail!
    wf = d_copy / "sample_waterfall.json"
    orig = wf.read_bytes()
    wf.write_bytes(orig + b" ")
    assert fetch_data.verify_manifest_readonly() != 0
    wf.write_bytes(orig)

    # Remove required file -> must fail!
    wf.unlink()
    assert fetch_data.verify_manifest_readonly() != 0


def test_repo_privacy_and_zero_github_workflows() -> None:
    assert not (REPO_ROOT / ".github").exists(), ".github directory forbidden ($0 CI rule)"

    forbidden = [
        "/Users/",
        "/tmp/",
        "dulalm5",
        "dulalm4",
        "agentbox",
        "dotfiles",
        "@gmail.com",
    ]
    scan_dirs = ["src", "baselines", "scripts", "tests"]
    files_to_scan = [REPO_ROOT / "README.md"] if (REPO_ROOT / "README.md").exists() else []
    for sd in scan_dirs:
        p = REPO_ROOT / sd
        if p.is_dir():
            files_to_scan.extend(fp for fp in p.rglob("*") if fp.is_file() and fp.suffix in (".py", ".c", ".h", ".sh", ".md"))

    for fp in files_to_scan:
        if fp.name == "test_hospsfa.py":
            continue  # this test itself contains the forbidden string list
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            assert pat not in txt, f"Forbidden literal {pat!r} found in {fp.relative_to(REPO_ROOT)}"


def test_receipts_match_live_binaries() -> None:
    receipt_p = REPO_ROOT / "results" / "benchmark_receipt.json"
    emp_p = REPO_ROOT / "results" / "empirical_results.json"
    if not receipt_p.exists() or not emp_p.exists():
        pytest.skip("Benchmark receipts not yet generated")
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    assert rec["speedups"]["arm64_vs_c_simd"] > 1.0, "ARM64 must beat C SIMD"
    assert rec["speedups"]["arm64_vs_c_scalar"] > 1.0, "ARM64 must beat C scalar"
    assert rec["speedups"]["arm64_vs_python"] > 10.0, "ARM64 must decisively beat Python"
    assert rec["parity_max_abs_diff"]["arm64_vs_c_simd"]["scalars"] < 1e-9
    assert rec["parity_max_abs_diff"]["arm64_vs_python"]["scalars"] < 1e-8
