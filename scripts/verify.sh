#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

# End-to-end verification script for deluair/hospsfa-silicon.
# Rebuilds all 3 binaries, checks Mach-O & disassembly hygiene, verifies pinned
# CMS data manifest (read-only), runs full pytest suite, and records SHA-256 digests.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Budget & Workflow Hygiene ==="
if [ -d ".github" ]; then
  echo "FAIL: .github directory present (violates zero hosted CI rule)" >&2
  exit 1
fi
echo "OK: zero .github directory"

echo "=== 2. Rebuild Raw ARM64+NEON Kernel & Fair C Baselines ==="
python3 src/emit_hospsfa.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -fno-vectorize \
  -Wall -Wextra -Werror baselines/hospsfa_c.c -lm -o dist/hospsfa_c
clang -O3 -mcpu=native -DUSE_NEON \
  -Wall -Wextra -Werror baselines/hospsfa_c.c -lm -o dist/hospsfa_c_simd

echo "=== 3. Binary Integrity, Size Budget & Disassembly Audit ==="
ARM_BYTES="$(wc -c < dist/hospsfa_arm64 | tr -d ' ')"
if [ "$ARM_BYTES" -gt 65536 ]; then
  echo "FAIL: dist/hospsfa_arm64 size $ARM_BYTES B > 65536 B" >&2
  exit 1
fi
echo "OK: dist/hospsfa_arm64 = ${ARM_BYTES} B (<= 65536 B)"

OTOOL_LINES="$(otool -L dist/hospsfa_arm64 | sed '/^[[:space:]]*$/d' | wc -l | tr -d ' ')"
if [ "$OTOOL_LINES" -ne 1 ]; then
  echo "FAIL: dist/hospsfa_arm64 has dynamic library dependencies:" >&2
  otool -L dist/hospsfa_arm64 >&2
  exit 1
fi
echo "OK: otool -L empty (zero libc/libm imports)"

NM_OUT="$(nm -u dist/hospsfa_arm64)"
if [ -n "$NM_OUT" ]; then
  echo "FAIL: nm -u reported undefined symbols: $NM_OUT" >&2
  exit 1
fi
echo "OK: nm -u empty (rc=0)"

codesign -vvv dist/hospsfa_arm64
echo "OK: codesign -vvv valid"

DISASM="$(otool -tV dist/hospsfa_arm64)"
if [ -z "$DISASM" ]; then
  echo "FAIL: otool -tV returned empty disassembly" >&2
  exit 1
fi
if printf '%s\n' "$DISASM" | grep -E '(\.long|\budf\b|\b[xw]18\b)' >/dev/null; then
  echo "FAIL: forbidden instruction or register in disassembly" >&2
  exit 1
fi
echo "OK: clean ARM64 disassembly (zero .long, zero udf, zero x18)"

echo "=== 4. Verify Binary SHA-256 Digests Against Receipt ==="
shasum -a 256 dist/hospsfa_arm64 dist/hospsfa_c_simd dist/hospsfa_c
if [ -f "results/benchmark_receipt.json" ]; then
  python3 - <<'PY'
import hashlib, json, os, sys
from pathlib import Path

rec = json.loads(Path("results/benchmark_receipt.json").read_text(encoding="utf-8"))
receipt_cpu = rec.get("hardware", {}).get("cpu", "receipt host")

# Raw ARM64+NEON emitter has zero SDK/linker metadata and MUST reproduce byte-for-byte.
arm_p = Path("dist/hospsfa_arm64")
arm_sha = hashlib.sha256(arm_p.read_bytes()).hexdigest()
arm_exp_sha = rec["binaries"]["hospsfa_arm64"]["sha256"]
arm_exp_sz = rec["binaries"]["hospsfa_arm64"]["bytes"]
if arm_sha != arm_exp_sha:
    print(f"FAIL: {arm_p} SHA-256 mismatch (live={arm_sha}, receipt={arm_exp_sha})", file=sys.stderr)
    sys.exit(1)
if arm_p.stat().st_size != arm_exp_sz:
    print(f"FAIL: {arm_p} size mismatch (live={arm_p.stat().st_size}, receipt={arm_exp_sz})", file=sys.stderr)
    sys.exit(1)
print("OK: dist/hospsfa_arm64 matches results/benchmark_receipt.json SHA-256 & byte size")

# C baselines built with `clang -O3 -mcpu=native` embed host SDK/LC_UUID/CPU metadata;
# verify executable integrity and report receipt comparison transparently across hosts/SDKs.
for name in ("hospsfa_c_simd", "hospsfa_c"):
    p = Path("dist") / name
    if not p.is_file() or not os.access(p, os.X_OK) or p.stat().st_size == 0:
        print(f"FAIL: {p} missing or not executable", file=sys.stderr)
        sys.exit(1)
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = rec["binaries"][name]["sha256"]
    exp_sz = rec["binaries"][name]["bytes"]
    if actual == expected and p.stat().st_size == exp_sz:
        print(f"OK: {p} matches results/benchmark_receipt.json SHA-256 & byte size")
    else:
        print(
            f"NOTE: {p} rebuilt with local clang -mcpu=native / macOS SDK "
            f"(live={actual[:12]}..., {p.stat().st_size} B vs {receipt_cpu} "
            f"receipt={expected[:12]}..., {exp_sz} B) — expected across Apple Silicon hosts/SDKs"
        )
PY
fi

echo "=== 5. Verify Pinned CMS Data Manifest (Read-Only Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== 6. Run Full Pytest Suite (Math Probe, Exit Codes, Parity, Hygiene) ==="
python3 -m pytest -v tests/test_hospsfa.py

echo "=== ALL VERIFICATION GATES PASSED ==="
