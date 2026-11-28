"""Minimal lossless-JPEG (ITU T.81 SOF3) decoder.

Canon CR2 raw strips are stored as a 2-component, 14-bit lossless JPEG
scan, so this is the piece that turns the file into actual pixel data.
"""
from __future__ import annotations

import numpy as np

__all__ = ["LosslessJpeg", "parse", "decode"]


class LosslessJpeg:
    __slots__ = ("precision", "width", "height", "ncomp", "comps", "predictor",
                 "pt", "tables", "scan_start", "scan_end", "restart_interval")

    def __init__(self):
        self.precision = 0
        self.width = 0
        self.height = 0
        self.ncomp = 0
        self.comps = []          # [[id, h, v, tq, td], ...]
        self.predictor = 1
        self.pt = 0
        self.tables = {}         # th -> (counts, symbols)
        self.scan_start = 0
        self.scan_end = 0
        self.restart_interval = 0

    def __repr__(self):
        return (f"LosslessJpeg({self.width}x{self.height} "
                f"x{self.ncomp} {self.precision}bit pred={self.predictor} pt={self.pt})")


def _build_lut(counts, symbols):
    """Return a 65536-entry list of (code_len, nbits, bitmask, half) tuples."""
    codes, lens = [], []
    code = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            codes.append(code)
            lens.append(length)
            code += 1
        code <<= 1
    lut = [None] * (1 << 16)
    table = []
    for s in range(17):
        table.append((1 << s) - 1 if s else 0)
    for c, ln, sym in zip(codes, lens, symbols):
        if sym > 16:
            continue
        m = (1 << sym) - 1
        h = 1 << (sym - 1) if sym else 0
        entry = (ln, sym, m, h)
        start = c << (16 - ln)
        stop = start + (1 << (16 - ln))
        for k in range(start, stop):
            lut[k] = entry
    return lut


def parse(buf: bytes) -> LosslessJpeg:
    j = LosslessJpeg()
    if buf[0:2] != b"\xff\xd8":
        raise ValueError("not a JPEG stream (missing SOI)")
    i = 2
    n = len(buf)
    while i < n - 3:
        if buf[i] != 0xFF:
            i += 1
            continue
        m = buf[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0xD9, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        seglen = (buf[i + 2] << 8) | buf[i + 3]
        seg = buf[i + 4:i + 2 + seglen]
        if m == 0xC4:
            p = 0
            while p + 17 <= len(seg):
                tc, th = seg[p] >> 4, seg[p] & 15
                counts = list(seg[p + 1:p + 17])
                total = sum(counts)
                symbols = list(seg[p + 17:p + 17 + total])
                if tc == 0:
                    j.tables[th] = (counts, symbols)
                p += 17 + total
        elif m == 0xC3:
            j.precision = seg[0]
            j.height = (seg[1] << 8) | seg[2]
            j.width = (seg[3] << 8) | seg[4]
            j.ncomp = seg[5]
            for c in range(j.ncomp):
                j.comps.append([seg[6 + c * 3], seg[7 + c * 3] >> 4,
                                seg[7 + c * 3] & 15, seg[8 + c * 3], 0])
        elif m in (0xC0, 0xC1, 0xC2):
            raise ValueError("lossy JPEG is not supported here (expected SOF3)")
        elif m == 0xDD:
            j.restart_interval = (seg[0] << 8) | seg[1]
        elif m == 0xDA:
            ns = seg[0]
            ids = [seg[1 + k * 2] for k in range(ns)]
            tds = [seg[2 + k * 2] >> 4 for k in range(ns)]
            for k, cid in enumerate(ids):
                for c in range(j.ncomp):
                    if j.comps[c][0] == cid:
                        j.comps[c][4] = tds[k]
            j.predictor = seg[1 + ns * 2]
            j.pt = seg[2 + ns * 2]
            j.scan_start = i + 2 + seglen
            p = buf.find(b"\xff\xd9", j.scan_start)
            if p < 0:
                p = n - 2
            j.scan_end = p
            break
        i += 2 + seglen
    if j.ncomp == 0 or not j.width:
        raise ValueError("no SOF3 (lossless) frame header found")
    return j


def decode(buf: bytes, max_rows: int | None = None, progress=None,
           layout: str = "interleaved", stats: list | None = None) -> np.ndarray:
    """Decode a lossless JPEG stream -> int32 array of shape (h, w, ncomp).

    ``layout`` selects how samples of a multi-component scan are ordered:
    ``interleaved`` (ITU T.81 MCU order, one sample per component per MCU)
    or ``planar`` (each row holds all of component 0, then all of
    component 1), which is what some vendor encoders emit.
    """
    j = parse(buf)
    w, h, nc = j.width, j.height, j.ncomp
    if max_rows:
        h = min(h, max_rows)
    prec = j.precision
    mask = (1 << prec) - 1
    half = 1 << (prec - 1 - j.pt)

    raw_seg = buf[j.scan_start:j.scan_end]
    if any(bytes((0xFF, 0xD0 + k)) in raw_seg for k in range(8)):
        raise NotImplementedError("restart markers in scan are not supported")
    # 末尾补 4 个 0：位缓冲按 4 字节整块补充，若最后一块不足 4 字节会把位数算多
    data = raw_seg.replace(b"\xff\x00", b"\xff") + b"\x00\x00\x00\x00"
    del raw_seg

    tds = [j.comps[c][4] for c in range(nc)]
    luts = {th: _build_lut(*j.tables[th]) for th in set(tds) if th in j.tables}
    missing = [th for th in tds if th not in luts]
    if missing:
        raise ValueError(f"missing Huffman table {missing}")

    pred = j.predictor
    out = np.zeros(h * w * nc, dtype=np.int32)
    if layout == "planar" and pred == 1:
        _decode_planar(data, out, w, h, nc, mask, half, luts, tds, progress)
    elif pred != 1 or nc > 2:
        _decode_general(j, data, out, w, h, nc, mask, half, luts, tds, progress)
    else:
        _decode_pred1(data, out, w, h, nc, mask, half, luts, tds, progress)
    if j.pt:
        out <<= j.pt
    return out.reshape(h, w, nc)


def _decode_pred1(data, out, w, h, nc, mask, half, luts, tds, progress):
    lut0 = luts[tds[0]]
    lut1 = luts[tds[1]] if nc > 1 else None
    ndata = len(data)
    pos = 0
    acc = 0
    nbits = 0
    put = int.from_bytes
    step = max(1, h // 60)

    for row in range(h):
        base = row * w * nc
        if row:
            prev = base - w * nc
            l0 = int(out[prev])
            l1 = int(out[prev + 1]) if nc > 1 else 0
        else:
            l0 = l1 = half
        i = base
        if nc == 1:
            for _ in range(w):
                if nbits < 32:
                    acc = ((acc & ((1 << nbits) - 1)) << 32) | put(data[pos:pos + 4], "big")
                    nbits += 32
                    pos += 4
                ln, s, m, hf = lut0[(acc >> (nbits - 16)) & 0xFFFF]
                nbits -= ln
                if s:
                    v = (acc >> (nbits - s)) & m
                    nbits -= s
                    if v < hf:
                        v -= m
                    l0 = (l0 + v) & mask
                out[i] = l0
                i += 1
        else:
            for _ in range(w):
                if nbits < 32:
                    acc = ((acc & ((1 << nbits) - 1)) << 32) | put(data[pos:pos + 4], "big")
                    nbits += 32
                    pos += 4
                ln, s, m, hf = lut0[(acc >> (nbits - 16)) & 0xFFFF]
                nbits -= ln
                if s:
                    v = (acc >> (nbits - s)) & m
                    nbits -= s
                    if v < hf:
                        v -= m
                    l0 = (l0 + v) & mask
                out[i] = l0
                if nbits < 32:
                    acc = ((acc & ((1 << nbits) - 1)) << 32) | put(data[pos:pos + 4], "big")
                    nbits += 32
                    pos += 4
                ln, s, m, hf = lut1[(acc >> (nbits - 16)) & 0xFFFF]
                nbits -= ln
                if s:
                    v = (acc >> (nbits - s)) & m
                    nbits -= s
                    if v < hf:
                        v -= m
                    l1 = (l1 + v) & mask
                out[i + 1] = l1
                i += 2
        if progress and (row % step == 0 or row == h - 1):
            progress((row + 1) / h)


def _decode_planar(data, out, w, h, nc, mask, half, luts, tds, progress):
    """One sample per component per row, components stored one after another."""
    luts = [luts[td] for td in tds]
    pos = 0
    acc = 0
    nbits = 0
    put = int.from_bytes
    step = max(1, h // 60)
    for row in range(h):
        base = row * w * nc
        for c in range(nc):
            lut = luts[c]
            if row:
                left = int(out[base - w * nc + c])
            else:
                left = half
            i = base + c * w
            for _ in range(w):
                if nbits < 32:
                    acc = ((acc & ((1 << nbits) - 1)) << 32) | put(data[pos:pos + 4], "big")
                    nbits += 32
                    pos += 4
                ln, s, m, hf = lut[(acc >> (nbits - 16)) & 0xFFFF]
                nbits -= ln
                if s:
                    v = (acc >> (nbits - s)) & m
                    nbits -= s
                    if v < hf:
                        v -= m
                    left = (left + v) & mask
                out[i] = left
                i += 1
        if progress and (row % step == 0 or row == h - 1):
            progress((row + 1) / h)


def _decode_general(j, data, out, w, h, nc, mask, half, luts, tds, progress):
    pred = j.predictor
    luts = [luts[td] for td in tds]
    ndata = len(data)
    pos = 0
    acc = 0
    nbits = 0
    put = int.from_bytes
    step = max(1, h // 60)
    for row in range(h):
        base = row * w * nc
        for col in range(w):
            for c in range(nc):
                if nbits < 32:
                    acc = ((acc & ((1 << nbits) - 1)) << 32) | put(data[pos:pos + 4], "big")
                    nbits += 32
                    pos += 4
                ln, s, m, hf = luts[c][(acc >> (nbits - 16)) & 0xFFFF]
                nbits -= ln
                v = 0
                if s:
                    v = (acc >> (nbits - s)) & m
                    nbits -= s
                    if v < hf:
                        v -= m
                if row == 0 and col == 0:
                    val = (half + v) & mask
                elif row == 0:
                    ra = int(out[base + (col - 1) * nc + c])
                    val = (_predict(pred, ra, half, half) + v) & mask
                elif col == 0:
                    rb = int(out[base - w * nc + c])
                    val = (_predict(pred, rb, rb, rb) + v) & mask
                else:
                    ra = int(out[base + (col - 1) * nc + c])
                    rb = int(out[base - w * nc + col * nc + c])
                    rc = int(out[base - w * nc + (col - 1) * nc + c])
                    val = (_predict(pred, ra, rb, rc) + v) & mask
                out[base + col * nc + c] = val
        if progress and (row % step == 0 or row == h - 1):
            progress((row + 1) / h)


def _predict(pred, ra, rb, rc):
    if pred == 1:
        return ra
    if pred == 2:
        return rb
    if pred == 3:
        return rc
    if pred == 4:
        return ra + rb - rc
    if pred == 5:
        return ra + ((rb - rc) >> 1)
    if pred == 6:
        return rb + ((ra - rc) >> 1)
    if pred == 7:
        return (ra + rb) >> 1
    raise ValueError(f"bad predictor {pred}")
