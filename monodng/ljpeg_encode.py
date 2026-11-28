"""ITU T.81 无损 JPEG（SOF3）编码器。

DNG 的 raw 数据几乎都是用这种格式压缩的（Leica/Pentax/Adobe 都一样），
所以它比 ZIP 通用得多。这里只做本工具需要的子集：
单分量或多分量交织、一阶预测（P1）、单个 Huffman 表、无 restart。
"""
from __future__ import annotations

import heapq
import struct

import numpy as np

__all__ = ["encode"]


def _huff_lengths(freqs: list[int], maxlen: int = 16) -> list[int]:
    """由符号频率构造 Huffman 码长（限制最大长度）。"""
    n = len(freqs)
    lengths = [0] * n
    nodes = [(f, (s,)) for s, f in enumerate(freqs) if f > 0]
    if not nodes:
        return lengths
    if len(nodes) == 1:
        lengths[nodes[0][1][0]] = 1
        return lengths
    heapq.heapify(nodes)
    while len(nodes) > 1:
        f1, s1 = heapq.heappop(nodes)
        f2, s2 = heapq.heappop(nodes)
        for s in s1:
            lengths[s] += 1
        for s in s2:
            lengths[s] += 1
        heapq.heappush(nodes, (f1 + f2, s1 + s2))
    # 长度限制：超过 maxlen 时把最深的叶子往上的位置挪
    guard = 0
    while max(lengths) > maxlen and guard < 100:
        guard += 1
        longest = max(lengths)
        idx_long = [i for i, l in enumerate(lengths) if l == longest]
        # 找一个长度 < maxlen 的符号加长、把最长的一个缩短
        short = [i for i, l in enumerate(lengths) if 0 < l < maxlen]
        if not short:
            break
        i_long = max(idx_long, key=lambda i: freqs[i])
        i_short = min(short, key=lambda i: freqs[i])
        lengths[i_short] += 1
        lengths[i_long] -= 1
    return lengths


def _canonical(lengths: list[int]) -> list[tuple[int, int]]:
    """按 JPEG Annex C 从码长生成 (code, length)，顺序与 symbols 一致
    （symbols 必须按 (码长, 符号值) 升序排列）。"""
    maxlen = max(lengths) if lengths else 1
    codes = [(0, 0)] * len(lengths)
    code = 0
    for l in range(1, maxlen + 1):
        for s, sl in enumerate(lengths):
            if sl == l:
                codes[s] = (code, l)
                code += 1
        code <<= 1
    return codes


def _dht_segment(lengths: list[int], symbols: list[int], table_id: int = 0) -> bytes:
    counts = [0] * 16
    for l in lengths:
        if l:
            counts[l - 1] += 1
    body = bytes([table_id]) + bytes(counts) + bytes(symbols)
    return b"\xff\xc4" + struct.pack(">H", len(body) + 2) + body


def _block_stats(a, r0, r1):
    """只算 [r0,r1) 行的预测差 → (sizes, vals)，内存与整图无关。"""
    blk = a[r0:r1]
    hh = r1 - r0
    cur = blk.astype(np.int32)

    diff = np.empty_like(cur)
    # 第一行：列 0 用 2^(P-1)，其余列用左邻
    if r0 == 0:
        diff[0] = cur[0] - (1 << 15)
    else:
        diff[0] = cur[0] - a[r0 - 1].astype(np.int32)
    if a.shape[1] > 1:
        diff[0, 1:, :] = cur[0, 1:, :] - cur[0, :-1, :]
    # 其余行：默认用上方，列 >0 改用左邻
    if hh > 1:
        diff[1:] = cur[1:] - cur[:-1]
        if a.shape[1] > 1:
            diff[1:, 1:, :] = cur[1:, 1:, :] - cur[1:, :-1, :]

    diff = ((diff + 32768) & 0xFFFF) - 32768          # 折叠到有符号 16bit

    cat = np.abs(diff)
    sizes = np.zeros(cat.shape, dtype=np.uint8)
    for s in range(1, 17):
        sizes[cat >= (1 << (s - 1))] = s
    # sizes 是 uint8，必须提升到 int32 再移位，否则 s≥8 时 1<<s 溢出
    lim = np.left_shift(np.int32(1), sizes.astype(np.int32)) - 1
    vals = np.where(diff >= 0, diff, diff + lim).astype(np.uint16)
    return sizes, vals


def encode(planes: np.ndarray) -> bytes:
    """planes: (h, w) 或 (h, w, nc) uint16 → 无损 JPEG 字节流。

    分块进行：先把整图扫一遍统计差值分布建 Huffman 表，再逐块做熵编码。
    这样峰值内存只和「块大小」有关（约 200MB → 20MB），
    批量并行跑多个进程时不会因为 uint64 大数组把内存吃爆。
    """
    a = np.asarray(planes)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, nc = a.shape

    block = max(16, 2_000_000 // max(1, w * nc))

    identical = nc > 1

    # ---- 1) 抽样统计差值分布（只扫约 200 行，避免整图两遍）----
    hist = np.zeros(17, dtype=np.int64)
    step = max(1, h // 200)
    for r0 in range(0, h, step):
        sizes, _ = _block_stats(a, r0, min(h, r0 + 1))
        hist += np.bincount(sizes.ravel(), minlength=17)[:17]
    if identical:
        for c in range(1, nc):
            if not np.array_equal(a[:, :, 0], a[:, :, c]):
                identical = False
                break

    lengths = _huff_lengths([int(v) for v in hist], 16)
    symbols = sorted([s for s in range(17) if lengths[s] > 0],
                     key=lambda s: (lengths[s], s))
    codes = _canonical([lengths[s] for s in symbols])
    code_arr = [0] * 17
    len_arr = [0] * 17
    for s, (c, l) in zip(symbols, codes):
        code_arr[s] = c
        len_arr[s] = l

    # ---- 2) 分块熵编码 ----
    out = bytearray()
    ap = out.append
    acc = 0
    nbits = 0

    for r0 in range(0, h, block):
        r1 = min(h, r0 + block)
        sizes, vals = _block_stats(a, r0, r1)

        if identical:
            # 三个通道完全相同：每个像素把同一段码写 nc 次；
            # 总位宽 ≤ 63 就合成一次写（快），超过就分开写（正确优先）
            s1 = sizes[:, :, 0].ravel().tolist()
            v1 = vals[:, :, 0].ravel().tolist()
            for s, v in zip(s1, v1):
                k1 = len_arr[s] + s
                x1 = ((code_arr[s] << s) | v) if s else code_arr[s]
                total = k1 * nc
                if total <= 63:
                    x = x1
                    for _ in range(nc - 1):
                        x = (x << k1) | x1
                    acc = (acc << total) | x
                    nbits += total
                    while nbits >= 8:
                        nbits -= 8
                        b = (acc >> nbits) & 0xFF
                        ap(b)
                        if b == 0xFF:
                            ap(0)
                    acc &= (1 << nbits) - 1
                else:
                    for _ in range(nc):
                        acc = (acc << k1) | x1
                        nbits += k1
                        while nbits >= 8:
                            nbits -= 8
                            b = (acc >> nbits) & 0xFF
                            ap(b)
                            if b == 0xFF:
                                ap(0)
                        acc &= (1 << nbits) - 1
        else:
            flat_s = sizes.ravel().tolist()
            flat_v = vals.ravel().tolist()
            for s, v in zip(flat_s, flat_v):
                k = len_arr[s] + s
                x = ((code_arr[s] << s) | v) if s else code_arr[s]
                acc = (acc << k) | x
                nbits += k
                while nbits >= 8:
                    nbits -= 8
                    b = (acc >> nbits) & 0xFF
                    ap(b)
                    if b == 0xFF:
                        ap(0)
                acc &= (1 << nbits) - 1

    if nbits:
        k = 8 - nbits
        acc = (acc << k) | ((1 << k) - 1)        # 末尾补 1
        nbits += k
        while nbits >= 8:
            nbits -= 8
            b = (acc >> nbits) & 0xFF
            ap(b)
            if b == 0xFF:
                ap(0)
        acc &= (1 << nbits) - 1

    comps = b"".join(bytes([c + 1, 0x11, 0]) for c in range(nc))
    sof = b"\xff\xc3" + struct.pack(">H", 8 + 3 * nc) + bytes([16]) + \
        struct.pack(">HH", h, w) + bytes([nc]) + comps
    scan = b"".join(bytes([c + 1, 0x00]) for c in range(nc))
    sos = b"\xff\xda" + struct.pack(">H", 6 + 2 * nc) + bytes([nc]) + scan + bytes([1, 0, 0])

    return (b"\xff\xd8" + _dht_segment([lengths[s] for s in symbols], symbols)
            + sof + sos + bytes(out) + b"\xff\xd9")
