"""Magic Lantern MLV 文件读取（只做本工具需要的部分）。

MLV 结构（v2）::

    [52 字节文件头 "MLVI"]
    [块]* ：每块 16 字节头 + 载荷
        type(4) blockSize(4) timestamp(4) 未知(4)
        "RAWI" 原始帧信息（宽高/位深/黑白电平）
        "RMF " 原始帧数据（部分机型）
        "VIDF" 视频帧：12 字节帧头 + 32 字节填充 + 无损 JPEG(SOF3) 流
        "IDNT" 相机型号与序列号
        "RTCI" 拍摄时间（unix 时间戳）
        "EXPO" 曝光参数（本工具暂不解析）
        "VERS" 模块版本、NULL 索引等

本模块只取「一帧」出来：默认最后一帧（多帧视频文件也一样）。
"""

from __future__ import annotations

import datetime as _dt
import mmap
import struct
from dataclasses import dataclass, field

import numpy as np

from . import ljpeg

FILE_HEADER_MIN = 52
BLOCK_HEADER = 16


@dataclass
class MlvInfo:
    path: str = ""
    camera: str = ""
    serial: str = ""
    datetime_str: str = ""
    width: int = 0
    height: int = 0
    bit_depth: int = 14
    black: int = 0
    white: int = 0
    frame_count: int = 0
    frame_index: int = 0
    iso: int = 0
    shutter_us: int = 0
    focal_mm: float = 0.0
    aperture: float = 0.0
    modules: list = field(default_factory=list)

    @property
    def camera_name(self) -> str:
        return self.camera or "Magic Lantern MLV"


def _iter_blocks(mv, end: int):
    """逐个遍历 MLV 块，产出 (类型, 载荷起点, 载荷长度)。"""
    pos = FILE_HEADER_MIN
    while pos + BLOCK_HEADER <= end:
        typ = bytes(mv[pos:pos + 4])
        size = struct.unpack_from("<I", mv, pos + 4)[0]
        if size < BLOCK_HEADER or pos + size > end:
            break
        yield typ, pos + BLOCK_HEADER, size - BLOCK_HEADER
        pos += size


def _parse_rawi(payload: bytes, info: MlvInfo) -> None:
    """RAWI 载荷 = magic lantern 的 raw_info 结构。"""
    if len(payload) < 40:
        return
    (res_x, res_y, _api, _buf, height, width, _pitch, _fsize,
     bits, black, white) = struct.unpack_from("<HHIIIIIiIii", payload, 0)
    # res_x/res_y 是这一帧的实际像素尺寸；width/height 是传感器原始尺寸
    if 0 < res_x < 20000 and 0 < res_y < 20000:
        info.width, info.height = int(res_x), int(res_y)
    elif 0 < width < 20000 and 0 < height < 20000:
        info.width, info.height = int(width), int(height)
    if 8 <= bits <= 16:
        info.bit_depth = int(bits)
    if 0 < black < 16384:
        info.black = int(black)
    if 0 < white <= 65535:
        info.white = int(white)


def _parse_idnt(payload: bytes, info: MlvInfo) -> None:
    txt = payload.split(b"\x00")[0].decode("utf-8", "replace").strip()
    if txt:
        info.camera = txt
    tail = payload[48:].split(b"\x00")[0].decode("utf-8", "replace").strip()
    if tail and tail.isprintable():
        info.serial = tail


def _parse_expo(payload: bytes, info: MlvInfo) -> None:
    """EXPO 载荷：+4 = ISO，+16 = 快门（微秒）。

    这几个偏移是用 MLV-App 导出的同帧 DNG 反推出来的（它写出 ISO 435、
    曝光 29/1000；本文件 EXPO 里对应 435 和 29961µs）。
    """
    if len(payload) >= 20:
        iso = struct.unpack_from("<I", payload, 4)[0]
        if 0 < iso <= 102400:
            info.iso = int(iso)
        sh = struct.unpack_from("<I", payload, 16)[0]
        if 0 < sh <= 60_000_000:
            info.shutter_us = int(sh)


def _parse_lens(payload: bytes, info: MlvInfo) -> None:
    """LENS 载荷：+0 = 焦距（mm），+4 = 光圈（f/0 表示未知）。"""
    if len(payload) >= 8:
        focal = struct.unpack_from("<I", payload, 0)[0]
        if 0 < focal <= 2000:
            info.focal_mm = float(focal)
        ap = struct.unpack_from("<I", payload, 4)[0]
        if 0 < ap <= 6400:
            info.aperture = ap / 100.0


def _parse_rtci(payload: bytes, info: MlvInfo) -> None:
    for off in (0, 4):
        if len(payload) >= off + 8:
            ts = struct.unpack_from("<Q", payload, off)[0]
            if 1_000_000_000 < ts < 4_000_000_000:
                info.datetime_str = _dt.datetime.fromtimestamp(ts).strftime("%Y:%m:%d %H:%M:%S")
                return


def parse_mlv(path: str) -> MlvInfo:
    """只读文件头与元数据块，不进内存整段文件。"""
    info = MlvInfo(path=path)
    with open(path, "rb") as f:
        mv = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if bytes(mv[:4]) != b"MLVI":
                raise ValueError("不是 MLV 文件（缺少 MLVI 标识）")
            end = len(mv)
            for typ, off, ln in _iter_blocks(mv, end):
                if typ == b"RAWI":
                    _parse_rawi(bytes(mv[off:off + min(ln, 164)]), info)
                elif typ == b"IDNT":
                    _parse_idnt(bytes(mv[off:off + min(ln, 128)]), info)
                elif typ == b"EXPO":
                    _parse_expo(bytes(mv[off:off + min(ln, 48)]), info)
                elif typ == b"LENS":
                    _parse_lens(bytes(mv[off:off + min(ln, 32)]), info)
                elif typ == b"RTCI":
                    _parse_rtci(bytes(mv[off:off + min(ln, 32)]), info)
                elif typ == b"VERS":
                    raw = bytes(mv[off:off + min(ln, 96)])
                    txt = "".join(chr(b) if 32 <= b < 127 else " " for b in raw)
                    for tok in txt.split():
                        if tok.replace("_", "").isalnum() and tok.lower() == tok:
                            info.modules.append(tok)
                            break
                elif typ == b"VIDF":
                    info.frame_count += 1
        finally:
            mv.close()
    if not info.frame_count:
        raise ValueError("MLV 里没有视频帧（VIDF）")
    return info


def _find_ljpeg(payload: bytes) -> int:
    """在 VIDF 载荷里定位无损 JPEG 流（跳过多余的帧头/填充）。"""
    i = payload.find(b"\xff\xd8\xff", 0, 4096)
    if i < 0:
        i = payload.find(b"\xff\xd8\xff")
    if i < 0:
        raise ValueError("这一帧里没找到无损 JPEG 数据")
    return i


def load_frame(path: str, index: int = -1, progress=None) -> tuple[np.ndarray, MlvInfo]:
    """解出一帧，返回 (uint16 单色像素, MlvInfo)。index<0 表示最后一帧。"""
    progress = progress or (lambda f, m: None)
    info = parse_mlv(path)
    progress(0.15, f"MLV：{info.frame_count} 帧，读取第 "
                   f"{(info.frame_count if index < 0 else index + 1)} 帧…")

    want = info.frame_count - 1 if index < 0 else max(0, min(index, info.frame_count - 1))
    payload = None
    with open(path, "rb") as f:
        mv = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            k = -1
            for typ, off, ln in _iter_blocks(mv, len(mv)):
                if typ != b"VIDF":
                    continue
                k += 1
                if k == want:
                    payload = bytes(mv[off:off + ln])
                    break
        finally:
            mv.close()
    if payload is None:
        raise ValueError("没有读到指定的视频帧")

    progress(0.35, "解码无损 JPEG（SOF3）…")
    stream = payload[_find_ljpeg(payload):]
    arr = ljpeg.decode(stream)
    if arr.ndim == 3 and arr.shape[2] > 1:
        # 多分量是同一行的交错采样（奇/偶像素），按交错拼回一行
        h, w2, nc = arr.shape
        out = np.empty((h, w2 * nc), dtype=np.uint16)
        for c in range(nc):
            out[:, c::nc] = arr[:, :, c]
        pixels = out
    else:
        pixels = arr.reshape(arr.shape[0], -1).astype(np.uint16)

    info.frame_index = want
    progress(0.9, "整理像素…")
    return pixels, info
