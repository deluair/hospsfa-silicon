#!/usr/bin/env python3
"""Minimal, hardened ARM64 + NEON assembler and standalone Mach-O emitter.

Hardening guarantees enforced at assembly time:
  - Register x18/w18 is strictly forbidden (Apple Silicon platform register).
  - SP (31) vs XZR/WZR (31) roles are validated per instruction.
  - All alignment/code gaps are padded strictly with ARM64 NOP (0xD503201F); zero UDF.
  - Emits zero-dylib standalone Mach-O 64 executable with LC_MAIN + LC_SYMTAB (_main)
    so `otool -L` is empty, `nm -u` is empty with rc=0, and `codesign -vvv` passes.
"""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

NOP_INSN = 0xD503201F
PAGE_SIZE = 0x4000
VM_BASE = 0x100000000

COND_CODES = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}

# Sentinel for SP so callers must explicitly pass SP instead of raw 31
SP = 31
XZR = 31


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Register x18/w18 is forbidden on Apple Silicon")
    if not (0 <= r <= (31 if allow_31 else 30)):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid SIMD/FP register v{v}")
    return v


class Arm64Asm:
    """Two-pass ARM64 + NEON instruction emitter with label resolution and const pool."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.consts: bytearray = bytearray()
        self.const_map: dict[tuple[bytes, int], int] = {}

    @property
    def pc(self) -> int:
        return len(self.insns) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pc

    def emit(self, word: int) -> None:
        self.insns.append(word & 0xFFFFFFFF)

    def align_code(self, align: int = 16) -> None:
        while (len(self.insns) * 4) % align != 0:
            self.emit(NOP_INSN)

    # ---- Constant pool (16-byte aligned entries addressed off x28) ----
    def const_2d(self, a: float, b: float | None = None) -> int:
        """Add a 16-byte FP64 pair to the constant pool; return byte offset from x28."""
        if b is None:
            b = a
        raw = struct.pack("<dd", a, b)
        key = (raw, 16)
        if key not in self.const_map:
            while len(self.consts) % 16 != 0:
                self.consts.append(0)
            off = len(self.consts)
            self.consts.extend(raw)
            self.const_map[key] = off
        return self.const_map[key]

    def const_u64_pair(self, a: int, b: int | None = None) -> int:
        """Add a 16-byte uint64 pair to the constant pool; return byte offset from x28."""
        if b is None:
            b = a
        raw = struct.pack("<QQ", a & 0xFFFFFFFFFFFFFFFF, b & 0xFFFFFFFFFFFFFFFF)
        key = (raw, 16)
        if key not in self.const_map:
            while len(self.consts) % 16 != 0:
                self.consts.append(0)
            off = len(self.consts)
            self.consts.extend(raw)
            self.const_map[key] = off
        return self.const_map[key]

    # ---- Core system / branch instructions ----
    def nop(self) -> None:
        self.emit(NOP_INSN)

    def ret(self, rn: int = 30) -> None:
        _chk_gpr(rn)
        self.emit(0xD65F0000 | (rn << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rt: int) -> None:
        _chk_gpr(rt)
        self.emit(0xD53BE000 | rt)

    def mrs_cntvct(self, rt: int) -> None:
        _chk_gpr(rt)
        self.emit(0xD53BE040 | rt)

    def b(self, target: str) -> None:
        self.fixups.append((len(self.insns), target, "b26"))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.insns), target, "bl26"))
        self.emit(0x94000000)

    def b_cond(self, cond: str, target: str) -> None:
        cc = COND_CODES[cond]
        self.fixups.append((len(self.insns), target, "b19"))
        self.emit(0x54000000 | cc)

    def cbz(self, rt: int, target: str, is64: bool = True) -> None:
        _chk_gpr(rt)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.insns), target, "b19"))
        self.emit((sf << 31) | 0x34000000 | rt)

    def cbnz(self, rt: int, target: str, is64: bool = True) -> None:
        _chk_gpr(rt)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.insns), target, "b19"))
        self.emit((sf << 31) | 0x35000000 | rt)

    def tbz(self, rt: int, bit: int, target: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), target, "tb14"))
        self.emit((b5 << 31) | 0x36000000 | (b40 << 19) | rt)

    def tbnz(self, rt: int, bit: int, target: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), target, "tb14"))
        self.emit((b5 << 31) | 0x37000000 | (b40 << 19) | rt)

    def adr_label(self, rd: int, target: str) -> None:
        _chk_gpr(rd)
        self.fixups.append((len(self.insns), target, "adr"))
        self.emit(0x10000000 | rd)

    # ---- Integer moves & ALU ----
    def mov_r(self, rd: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_31=True)
        sf = 1 if is64 else 0
        # ORR Rd, XZR, Rm
        self.emit((sf << 31) | 0x2A0003E0 | (rm << 16) | rd)

    def mov_sp(self, rd: int, rn: int) -> None:
        # ADD Rd, Rn, #0 (works with SP on rd or rn)
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        self.emit(0x91000000 | (rn << 5) | rd)

    def movz(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        sf = 1 if is64 else 0
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        sf = 1 if is64 else 0
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        sf = 1 if is64 else 0
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x12800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        u = val & 0xFFFFFFFFFFFFFFFF
        if val < 0 and ((-val - 1) <= 0xFFFF):
            self.movn(rd, (-val - 1) & 0xFFFF, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (i == 0 and all(x == 0 for x in chunks)):
                if first:
                    self.movz(rd, c, i * 16)
                    first = False
                else:
                    self.movk(rd, c, i * 16)

    def add_i(self, rd: int, rn: int, imm12: int, shift12: bool = False, is64: bool = True) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x11000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_i(self, rd: int, rn: int, imm12: int, shift12: bool = False, is64: bool = True) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x51000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def subs_i(self, rd: int, rn: int, imm12: int, is64: bool = True) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x71000000 | (imm12 << 10) | (rn << 5) | rd)

    def cmp_i(self, rn: int, imm12: int, is64: bool = True) -> None:
        self.subs_i(XZR, rn, imm12, is64=is64)

    def add_r(self, rd: int, rn: int, rm: int, lsl: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= lsl < (64 if is64 else 32)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_r(self, rd: int, rn: int, rm: int, lsl: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def cmp_r(self, rn: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x6B000000 | (rm << 16) | (rn << 5) | 31)

    def mul(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        # MADD Rd, Rn, Rm, XZR
        self.emit((sf << 31) | 0x1B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        _chk_gpr(ra)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def msub(self, rd: int, rn: int, rm: int, ra: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        _chk_gpr(ra)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def udiv(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1AC00800 | (rm << 16) | (rn << 5) | rd)

    def and_r(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_r(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x2A000000 | (rm << 16) | (rn << 5) | rd)

    def eor_r(self, rd: int, rn: int, rm: int, shift_type: int = 0, shift_amt: int = 0, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4A000000 | (shift_type << 22) | (rm << 16) | (shift_amt << 10) | (rn << 5) | rd)

    def lsl_i(self, rd: int, rn: int, shift: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        if is64:
            assert 1 <= shift <= 63
            immr = (64 - shift) & 63
            imms = 63 - shift
            self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)
        else:
            assert 1 <= shift <= 31
            immr = (32 - shift) & 31
            imms = 31 - shift
            self.emit(0x53000000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_i(self, rd: int, rn: int, shift: int, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        if is64:
            assert 1 <= shift <= 63
            self.emit(0xD340FC00 | (shift << 16) | (rn << 5) | rd)
        else:
            assert 1 <= shift <= 31
            self.emit(0x53007C00 | (shift << 16) | (rn << 5) | rd)

    def csel(self, rd: int, rn: int, rm: int, cond: str, is64: bool = True) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm, allow_31=True)
        sf = 1 if is64 else 0
        cc = COND_CODES[cond]
        self.emit((sf << 31) | 0x1A800000 | (rm << 16) | (cc << 12) | (rn << 5) | rd)

    # ---- Loads & Stores (GPR + FP64 + Q128) ----
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldrh(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 2 == 0 and (off // 2) < 4096
        self.emit(0x79400000 | ((off // 2) << 10) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int, shift3: bool = True) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xF8606800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def ldr_w_reg(self, rt: int, rn: int, rm: int, shift2: bool = True) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        s = 1 if shift2 else 0
        self.emit(0xB8606800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def str_w_reg(self, rt: int, rn: int, rm: int, shift2: bool = True) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        s = 1 if shift2 else 0
        self.emit(0xB8206800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def ldr_x_post(self, rt: int, rn: int, imm9: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0xF8400400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt)

    def str_x_post(self, rt: int, rn: int, imm9: int) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0xF8000400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt)

    def ldp_x(self, rt1: int, rt2: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt1)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def stp_x(self, rt1: int, rt2: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt1, allow_31=True)
        _chk_gpr(rt2, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        _chk_gpr(rt1, allow_31=True)
        _chk_gpr(rt2, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        _chk_gpr(rt1)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xFC606800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xFC206800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def ldr_d_post(self, vt: int, rn: int, imm9: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0xFC400400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def str_d_post(self, vt: int, rn: int, imm9: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0xFC000400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldr_q_post(self, vt: int, rn: int, imm9: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0x3CC00400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def str_q_post(self, vt: int, rn: int, imm9: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= imm9 <= 255
        self.emit(0x3C800400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def ldp_q(self, vt1: int, vt2: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q(self, vt1: int, vt2: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q_post(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q_pre(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD800000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    # ---- Scalar FP64 ----
    def fmov_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd)
        _chk_vec(vn)
        self.emit(0x1E604000 | (vn << 5) | vd)

    def fmov_x_to_d(self, vd: int, xn: int) -> None:
        _chk_vec(vd)
        _chk_gpr(xn, allow_31=True)
        self.emit(0x9E670000 | (xn << 5) | vd)

    def fmov_d_to_x(self, xd: int, vn: int) -> None:
        _chk_gpr(xd)
        _chk_vec(vn)
        self.emit(0x9E660000 | (vn << 5) | xd)

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E603800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E601800 | (vm << 16) | (vn << 5) | vd)

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm); _chk_vec(va)
        self.emit(0x1F400000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm); _chk_vec(va)
        self.emit(0x1F408000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fsqrt_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E61C000 | (vn << 5) | vd)

    def fabs_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E60C000 | (vn << 5) | vd)

    def fneg_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E614000 | (vn << 5) | vd)

    def fcmp_d(self, vn: int, vm: int) -> None:
        _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d0(self, vn: int) -> None:
        _chk_vec(vn)
        self.emit(0x1E602008 | (vn << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        cc = COND_CODES[cond]
        self.emit(0x1E600C00 | (vm << 16) | (cc << 12) | (vn << 5) | vd)

    def ucvtf_d(self, vd: int, xn: int) -> None:
        _chk_vec(vd); _chk_gpr(xn)
        self.emit(0x9E630000 | (xn << 5) | vd)

    def scvtf_d(self, vd: int, xn: int) -> None:
        _chk_vec(vd); _chk_gpr(xn)
        self.emit(0x9E620000 | (xn << 5) | vd)

    # ---- NEON .2D / .16B Vector Instructions ----
    def mov_v(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4EA01C00 | (vn << 16) | (vn << 5) | vd)

    def movi_2d_zero(self, vd: int) -> None:
        """MOVI Vd.2D, #0 (zero-idiom vector clear; avoids eor.16b false dependency on Apple Silicon)."""
        _chk_vec(vd)
        self.emit(0x6F00E400 | vd)

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E201C00 | (vm << 16) | (vn << 5) | vd)

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E201C00 | (vm << 16) | (vn << 5) | vd)

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EA01C00 | (vm << 16) | (vn << 5) | vd)

    def bic_16b(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E601C00 | (vm << 16) | (vn << 5) | vd)

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        """Vd = (Vd & Vn) | (~Vd & Vm)."""
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E601C00 | (vm << 16) | (vn << 5) | vd)

    def bit_16b(self, vd: int, vn: int, vm: int) -> None:
        """Vd = (Vm & Vn) | (~Vm & Vd)."""
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6EA01C00 | (vm << 16) | (vn << 5) | vd)

    def dup_2d(self, vd: int, vn: int, lane: int = 0) -> None:
        """DUP Vd.2D, Vn.D[lane]."""
        _chk_vec(vd); _chk_vec(vn)
        assert lane in (0, 1)
        imm5 = (lane << 4) | 0b01000
        self.emit(0x4E000400 | (imm5 << 16) | (vn << 5) | vd)

    def dup_2d_x(self, vd: int, xn: int) -> None:
        """DUP Vd.2D, Xn."""
        _chk_vec(vd); _chk_gpr(xn, allow_31=True)
        self.emit(0x4E080C00 | (xn << 5) | vd)

    def umov_x(self, xd: int, vn: int, lane: int = 0) -> None:
        """UMOV Xd, Vn.D[lane]."""
        _chk_gpr(xd); _chk_vec(vn)
        assert lane in (0, 1)
        imm5 = (lane << 4) | 0b01000
        self.emit(0x4E003C00 | (imm5 << 16) | (vn << 5) | xd)

    def ins_d(self, vd: int, dst_lane: int, vn: int, src_lane: int) -> None:
        """INS Vd.D[dst_lane], Vn.D[src_lane]."""
        _chk_vec(vd); _chk_vec(vn)
        assert dst_lane in (0, 1) and src_lane in (0, 1)
        imm5 = (dst_lane << 4) | 0b01000
        imm4 = src_lane << 3
        self.emit(0x6E000400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd)

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E60FC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fabs_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4EE0F800 | (vn << 5) | vd)

    def fneg_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x6EE0F800 | (vn << 5) | vd)

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x6EE1F800 | (vn << 5) | vd)

    def frintn_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4E618800 | (vn << 5) | vd)

    def fcvtns_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4E61A800 | (vn << 5) | vd)

    def scvtf_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4E61D800 | (vn << 5) | vd)

    def faddp_d(self, vd: int, vn: int) -> None:
        """FADDP Dd, Vn.2D (horizontal sum of 2 FP64 lanes into Dd)."""
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x7E70D800 | (vn << 5) | vd)

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6EE0E400 | (vm << 16) | (vn << 5) | vd)

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E60E400 | (vm << 16) | (vn << 5) | vd)

    def fcmgt0_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4EE0C800 | (vn << 5) | vd)

    def fcmle0_2d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x6EE0D800 | (vn << 5) | vd)

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE08400 | (vm << 16) | (vn << 5) | vd)

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6EE08400 | (vm << 16) | (vn << 5) | vd)

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        assert 0 <= shift <= 63
        immh_immb = 0x40 | shift
        self.emit(0x4F005400 | (immh_immb << 16) | (vn << 5) | vd)

    def ushr_2d(self, vd: int, vn: int, shift: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        assert 1 <= shift <= 64
        immh_immb = 0x80 - shift
        self.emit(0x6F000400 | (immh_immb << 16) | (vn << 5) | vd)

    def sshr_2d(self, vd: int, vn: int, shift: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        assert 1 <= shift <= 64
        immh_immb = 0x80 - shift
        self.emit(0x4F000400 | (immh_immb << 16) | (vn << 5) | vd)

    # ---- Resolution & Standalone Mach-O Build ----
    def finalize(self) -> tuple[bytes, bytes]:
        self.align_code(16)
        code_bytes_len = len(self.insns) * 4
        # Allow referencing "__const_pool" via adr_label
        self.labels["__const_pool"] = code_bytes_len

        resolved = list(self.insns)
        for idx, target, kind in self.fixups:
            if target not in self.labels:
                raise KeyError(f"Undefined label: {target}")
            delta_bytes = self.labels[target] - (idx * 4)
            word = resolved[idx]
            if kind in ("b26", "bl26"):
                imm26 = delta_bytes >> 2
                if not (-(1 << 25) <= imm26 < (1 << 25)):
                    raise ValueError(f"Branch out of range to {target}: {delta_bytes}")
                resolved[idx] = word | (imm26 & 0x03FFFFFF)
            elif kind == "b19":
                imm19 = delta_bytes >> 2
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"Cond branch out of range to {target}: {delta_bytes}")
                resolved[idx] = word | ((imm19 & 0x7FFFF) << 5)
            elif kind == "tb14":
                imm14 = delta_bytes >> 2
                if not (-(1 << 13) <= imm14 < (1 << 13)):
                    raise ValueError(f"TBZ/TBNZ out of range to {target}: {delta_bytes}")
                resolved[idx] = word | ((imm14 & 0x3FFF) << 5)
            elif kind == "adr":
                if not (-(1 << 20) <= delta_bytes < (1 << 20)):
                    raise ValueError(f"ADR out of range to {target}: {delta_bytes}")
                immlo = delta_bytes & 0x3
                immhi = (delta_bytes >> 2) & 0x7FFFF
                resolved[idx] = word | (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind: {kind}")

        code = struct.pack(f"<{len(resolved)}I", *resolved)
        while len(self.consts) % 16 != 0:
            self.consts.append(0)
        return code, bytes(self.consts)

    def write_macho(self, out_path: Path, entry_label: str = "_main") -> dict[str, int]:
        code, consts = self.finalize()
        if entry_label not in self.labels:
            raise KeyError(f"Entry label {entry_label} not defined")
        entry_rel = self.labels[entry_label]

        # Mach-O header + load commands sit at offset 0..text_off (0x1000)
        text_off = 0x1000
        const_off = text_off + len(code)
        assert const_off % 16 == 0
        text_seg_end = const_off + len(consts)
        text_seg_size = ((text_seg_end + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        if text_seg_size > 0xC000:
            raise ValueError(f"__TEXT segment {text_seg_size} B too large (budget <= 65536 B)")

        # __LINKEDIT holds 1 defined external symbol '_main' so `nm -u` returns empty rc=0
        symoff = text_seg_size
        nlist = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, VM_BASE + text_off + entry_rel)
        stroff = symoff + 16
        strtab = b"\x00_main\x00\x00"
        linkedit_sz = 24

        lc_pagezero = struct.pack(
            "<II16sQQQQIIII",
            0x19, 72, b"__PAGEZERO", 0, VM_BASE, 0, 0, 0, 0, 0, 0,
        )
        sect_text = struct.pack(
            "<16s16sQQIIIIIIII",
            b"__text", b"__TEXT",
            VM_BASE + text_off, len(code), text_off, 4, 0, 0,
            0x80000400, 0, 0, 0,
        )
        sect_const = struct.pack(
            "<16s16sQQIIIIIIII",
            b"__const", b"__TEXT",
            VM_BASE + const_off, len(consts), const_off, 4, 0, 0,
            0x0, 0, 0, 0,
        )
        lc_text = (
            struct.pack(
                "<II16sQQQQIIII",
                0x19, 72 + 160, b"__TEXT",
                VM_BASE, text_seg_size, 0, text_seg_size, 5, 5, 2, 0,
            )
            + sect_text
            + sect_const
        )
        lc_linkedit = struct.pack(
            "<II16sQQQQIIII",
            0x19, 72, b"__LINKEDIT",
            VM_BASE + text_seg_size, PAGE_SIZE, text_seg_size, linkedit_sz, 1, 1, 0, 0,
        )
        dylinker = b"/usr/lib/dyld\x00"
        dl_cmdsize = (12 + len(dylinker) + 7) & ~7
        lc_dylinker = struct.pack("<III", 0xE, dl_cmdsize, 12) + dylinker.ljust(dl_cmdsize - 12, b"\x00")
        lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off + entry_rel, 0)
        lc_bv = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
        lc_symtab = struct.pack("<IIIIII", 0x2, 24, symoff, 1, stroff, len(strtab))
        lc_dysymtab = struct.pack(
            "<20I", 0xB, 80, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        )

        lcs = [
            lc_pagezero, lc_text, lc_linkedit, lc_dylinker,
            lc_main, lc_bv, lc_symtab, lc_dysymtab,
        ]
        lc_bytes = b"".join(lcs)
        hdr = struct.pack(
            "<IIIIIIII",
            0xFEEDFACF, 0x0100000C, 0, 2, len(lcs), len(lc_bytes), 0x200085, 0,
        )
        assert len(hdr) + len(lc_bytes) <= text_off

        buf = bytearray(text_seg_size + linkedit_sz)
        buf[0 : len(hdr)] = hdr
        buf[len(hdr) : len(hdr) + len(lc_bytes)] = lc_bytes
        # Fill code section and pad remainder of __TEXT code space with NOP? No: __text ends at const_off!
        buf[text_off : text_off + len(code)] = code
        buf[const_off : const_off + len(consts)] = consts
        buf[symoff : symoff + 16] = nlist
        buf[stroff : stroff + len(strtab)] = strtab

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(buf)
        os.chmod(out_path, 0o755)
        subprocess.run(["codesign", "-s", "-", "-f", str(out_path)], check=True, capture_output=True)

        final_size = out_path.stat().st_size
        if final_size > 65536:
            raise ValueError(f"Final signed binary size {final_size} B exceeds 65,536 B budget!")
        return {
            "binary_bytes": final_size,
            "text_bytes": len(code),
            "const_bytes": len(consts),
            "insn_count": len(code) // 4,
        }
