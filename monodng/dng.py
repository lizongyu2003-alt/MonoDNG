"""写出单色（无 CFA、无解拜耳）DNG。

结构照抄真实相机 / Adobe 的 DNG：
  IFD0      = 小缩略图（NewSubfileType=1）+ 文件级 DNG 元数据 + SubIFDs
  SubIFD[0] = 真正的 raw（LinearRaw，R=G=B）
  SubIFD[1] = 较大预览（可选）
这样 Lightroom / ACR / LibRaw 都能按“标准 DNG”解析。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import struct

import numpy as np

BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED, SRATIONAL = 1, 2, 3, 4, 5, 7, 10

TAG_DNG_VERSION = 50706
TAG_DNG_BACKWARD = 50707
TAG_UNIQUE_CAMERA_MODEL = 50708
TAG_BLACK_LEVEL_REPEAT = 50713
TAG_BLACK_LEVEL = 50714
TAG_WHITE_LEVEL = 50717
TAG_DEFAULT_SCALE = 50718
TAG_DEFAULT_CROP_ORIGIN = 50719
TAG_DEFAULT_CROP_SIZE = 50720
TAG_COLOR_MATRIX1 = 50721
TAG_AS_SHOT_NEUTRAL = 50728
TAG_BASELINE_EXPOSURE = 50730
TAG_BASELINE_NOISE = 50731
TAG_BASELINE_SHARPNESS = 50732
TAG_LINEAR_RESPONSE_LIMIT = 50734
TAG_CALIBRATION_ILLUMINANT1 = 50778
TAG_RAW_DATA_UNIQUE_ID = 50781
TAG_ACTIVE_AREA = 50829
TAG_SUB_IFDS = 330
TAG_EXIF_IFD = 34665


def _enc(typ: int, vals, endian: str = "<") -> bytes:
    if typ == ASCII:
        if isinstance(vals, str):
            vals = vals.encode("utf-8")
        if not vals.endswith(b"\x00"):
            vals += b"\x00"
        return bytes(vals)
    if typ in (BYTE, UNDEFINED):
        return bytes(vals)
    if typ == SHORT:
        return struct.pack(endian + "%dH" % len(vals), *[int(v) & 0xFFFF for v in vals])
    if typ == LONG:
        return struct.pack(endian + "%dI" % len(vals), *[int(v) & 0xFFFFFFFF for v in vals])
    if typ == RATIONAL:
        out = []
        for num, den in vals:
            out += [int(num) & 0xFFFFFFFF, max(1, int(den)) & 0xFFFFFFFF]
        return struct.pack(endian + "%dI" % len(out), *out)
    if typ == SRATIONAL:
        out = []
        for num, den in vals:
            out += [int(num), max(1, int(den))]
        return struct.pack(endian + "%di" % len(out), *out)
    raise ValueError(f"unsupported type {typ}")


def _count(typ: int, vals) -> int:
    if typ == ASCII:
        return len(vals.encode("utf-8")) + 1 if isinstance(vals, str) else len(vals)
    if typ in (RATIONAL, SRATIONAL):
        return len(vals)
    return len(vals)


class _Tag:
    __slots__ = ("tag", "typ", "count", "payload")

    def __init__(self, tag, typ, vals):
        self.tag = tag
        self.typ = typ
        self.count = _count(typ, vals)
        self.payload = _enc(typ, vals)


def _build_ifd(tags: list, base: int, next_ifd: int = 0):
    """编码 IFD + 其数据区，返回 (ifd_bytes, data_bytes)。"""
    tags = sorted(tags, key=lambda t: t.tag)
    n = len(tags)
    ifd_size = 2 + 12 * n + 4
    data_start = base + ifd_size
    entries = bytearray()
    data = bytearray()
    for t in tags:
        payload = t.payload
        entries += struct.pack("<HHI", t.tag, t.typ, t.count)
        if len(payload) <= 4:
            entries += payload + b"\x00" * (4 - len(payload))
        else:
            if len(data) % 2:
                data += b"\x00"
            entries += struct.pack("<I", data_start + len(data))
            data += payload
    if len(data) % 2:
        data += b"\x00"
    return struct.pack("<H", n) + bytes(entries) + struct.pack("<I", next_ifd), bytes(data)


def _jpeg_size(data: bytes) -> tuple[int, int]:
    i, n = 2, len(data)
    while i < n - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7 or m == 0xFF:
            i += 2 if m != 0xFF else 1
            continue
        seglen = (data[i + 2] << 8) | data[i + 3]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return (data[i + 7] << 8) | data[i + 8], (data[i + 5] << 8) | data[i + 6]
        i += 2 + seglen
    return 0, 0


def _ratio(v, den=1000):
    """浮点 → EXIF 有理数。快门优先写成 1/x 这种好读的形式。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return (1, 1)
    if v <= 0:
        return (1, 1)
    if v < 1.0:
        inv = 1.0 / v
        if abs(inv - round(inv)) < 0.02:
            return (1, max(1, int(round(inv))))
    from fractions import Fraction
    f = Fraction(v).limit_denominator(100000)
    if f.denominator > 0 and f.numerator > 0:
        return (int(f.numerator), int(f.denominator))
    return (int(round(v * den)), den)


def _make_thumb(pixels: np.ndarray, max_w: int = 256) -> bytes:
    from PIL import Image
    a = np.asarray(pixels)
    step = max(1, int(np.ceil(a.shape[1] / max_w)))
    small = a[::step, ::step]
    lo, hi = np.percentile(small, [0.5, 99.5])
    v = np.clip((small.astype(np.float32) - lo) / max(1e-6, hi - lo), 0, 1)
    v = np.power(v, 1 / 2.2)
    img = Image.fromarray((v * 255).astype(np.uint8), "L").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88, optimize=True, subsampling=0)
    return buf.getvalue()


def write_mono_dng(path: str, pixels: np.ndarray, *, black: int = 0, white: int = 0x3FFF,
                   make: str = "", model: str = "", software: str = "MonoDNG",
                   datetime_str: str = "", exposure=None, f_number=None, iso=None,
                   focal_length=None, lens_model: str = "", unique_id: bytes | None = None,
                   rows_per_strip: int = 0, source_note: str = "",
                   preview_jpeg: bytes = b"", photometric: int = 34892,
                   rgb: bool = True, thumb_jpeg: bytes = b"",
                   compress: bool = True) -> None:
    """把 2D uint16 数组写成标准结构单色 DNG（IFD0=缩略图，raw 在 SubIFD）。"""
    pix = np.ascontiguousarray(pixels, dtype="<u2")
    if pix.ndim != 2:
        raise ValueError("pixels 必须是二维数组")
    h, w = pix.shape
    spp = 3 if rgb else 1
    data3 = np.repeat(pix[:, :, None], 3, axis=2) if rgb else pix
    white = int(white) or int(pix.max())
    black = int(black)

    if not preview_jpeg:
        preview_jpeg = _make_thumb(pix, 1600)
    if not thumb_jpeg:
        thumb_jpeg = _make_thumb(pix, 256)
    tw, th = _jpeg_size(thumb_jpeg)
    pw, ph = _jpeg_size(preview_jpeg)

    if unique_id is None:
        unique_id = hashlib.md5(pix.tobytes()).digest()
    if not datetime_str:
        datetime_str = _dt.datetime.now().strftime("%Y:%m:%d %H:%M:%S")
    cam_model = f"{make} {model}".strip() or "Unknown Camera"
    if make and model.lower().startswith(make.lower()):
        cam_model = model

    from .ljpeg_encode import encode as _encode_ljpeg

    if compress:
        raw_bytes = _encode_ljpeg(data3)          # 无损 JPEG（DNG raw 的标准压缩）
        rps_used = h
        strip_counts = [len(raw_bytes)]
        compression_tag = 7
    else:
        raw_bytes = data3.tobytes(order="C")
        rps_used = h
        strip_counts = [len(raw_bytes)]
        compression_tag = 1

    def raw_offsets(base):
        return [base]

    def thumb_tags(off):
        return [
            _Tag(254, LONG, [1]),                    # 缩减分辨率
            _Tag(256, LONG, [tw]),
            _Tag(257, LONG, [th]),
            _Tag(258, SHORT, [8, 8, 8]),
            _Tag(259, SHORT, [7]),                   # JPEG
            _Tag(262, SHORT, [6]),                   # YCbCr
            _Tag(273, LONG, [off]),
            _Tag(277, SHORT, [3]),
            _Tag(278, LONG, [th]),
            _Tag(279, LONG, [len(thumb_jpeg)]),
            _Tag(284, SHORT, [1]),
            _Tag(529, RATIONAL, [(1, 1), (1, 1)]),   # YCbCrCoefficients
            _Tag(530, SHORT, [1, 1]),                # YCbCrSubSampling 4:4:4
            _Tag(531, SHORT, [1]),                   # YCbCrPositioning
            _Tag(532, LONG, [1, 1, 1]),              # ReferenceBlackWhite
        ]

    def raw_tags(offs):
        tags = [
            _Tag(254, LONG, [0]),
            _Tag(256, LONG, [w]),
            _Tag(257, LONG, [h]),
            _Tag(258, SHORT, [16] * spp),
            _Tag(259, SHORT, [compression_tag]),
            _Tag(262, SHORT, [int(photometric)]),
            _Tag(273, LONG, list(offs)),
            _Tag(277, SHORT, [spp]),
            _Tag(278, LONG, [rps_used]),
            _Tag(279, LONG, list(strip_counts)),
            _Tag(284, SHORT, [1]),
            _Tag(339, SHORT, [1] * spp),
            _Tag(TAG_BLACK_LEVEL_REPEAT, SHORT, [1, 1]),
            _Tag(TAG_BLACK_LEVEL, SHORT, [black] * spp),
            _Tag(TAG_WHITE_LEVEL, LONG, [white] * spp),
            _Tag(TAG_DEFAULT_SCALE, RATIONAL, [(1, 1), (1, 1)]),
            _Tag(TAG_DEFAULT_CROP_ORIGIN, RATIONAL, [(0, 1), (0, 1)]),
            _Tag(TAG_DEFAULT_CROP_SIZE, RATIONAL, [(w, 1), (h, 1)]),
            _Tag(TAG_ACTIVE_AREA, LONG, [0, 0, h, w]),
        ]
        return tags

    def main_tags(thumb_off, raw_off, preview_off, exif_off=0):
        tags = thumb_tags(thumb_off)
        tags += [
            _Tag(271, ASCII, make or "Unknown"),
            _Tag(272, ASCII, model or "Unknown"),
            _Tag(274, SHORT, [1]),                      # Orientation: 正常
            _Tag(305, ASCII, software),
            _Tag(306, ASCII, datetime_str),
            _Tag(TAG_SUB_IFDS, LONG, [raw_off] + ([preview_off] if preview_off else [])),
            _Tag(TAG_DNG_VERSION, BYTE, [1, 4, 0, 0]),
            _Tag(TAG_DNG_BACKWARD, BYTE, [1, 3, 0, 0]),
            _Tag(TAG_UNIQUE_CAMERA_MODEL, ASCII, cam_model),
            _Tag(TAG_CALIBRATION_ILLUMINANT1, SHORT, [21]),
            _Tag(TAG_COLOR_MATRIX1, SRATIONAL, [(1, 1), (0, 1), (0, 1),
                                                (0, 1), (1, 1), (0, 1),
                                                (0, 1), (0, 1), (1, 1)]),
            _Tag(TAG_AS_SHOT_NEUTRAL, RATIONAL, [(1, 1), (1, 1), (1, 1)]),
            _Tag(TAG_BASELINE_EXPOSURE, SRATIONAL, [(0, 100)]),
            _Tag(TAG_BASELINE_NOISE, RATIONAL, [(1, 1)]),
            _Tag(TAG_BASELINE_SHARPNESS, RATIONAL, [(1, 1)]),
            _Tag(TAG_LINEAR_RESPONSE_LIMIT, RATIONAL, [(1, 1)]),
            _Tag(TAG_RAW_DATA_UNIQUE_ID, BYTE, list(unique_id[:16])),
        ]
        if exif_off:
            tags.append(_Tag(TAG_EXIF_IFD, LONG, [exif_off]))
        return tags

    def exif_tags(px, py):
        """Exif 子 IFD：光圈/快门/ISO/焦距/镜头/拍摄时间（EXIF 规定这些必须放这里）。"""
        tags = [
            _Tag(36864, UNDEFINED, b"0232"),            # ExifVersion 2.32
            _Tag(40962, LONG, [int(px)]),               # PixelXDimension
            _Tag(40963, LONG, [int(py)]),               # PixelYDimension
        ]
        if datetime_str:
            tags.append(_Tag(36867, ASCII, datetime_str))   # DateTimeOriginal
            tags.append(_Tag(36868, ASCII, datetime_str))   # DateTimeDigitized
        if exposure:
            tags.append(_Tag(33434, RATIONAL, [_ratio(exposure)]))      # ExposureTime
        if f_number:
            tags.append(_Tag(33437, RATIONAL, [_ratio(f_number)]))      # FNumber
        if iso:
            tags.append(_Tag(34855, SHORT, [int(iso)]))                 # ISOSpeedRatings
        if focal_length:
            tags.append(_Tag(37386, RATIONAL, [_ratio(focal_length)]))  # FocalLength
        if lens_model:
            tags.append(_Tag(42036, ASCII, lens_model))                 # LensModel
        return tags

    def preview_tags(off):
        return [
            _Tag(254, LONG, [1]),
            _Tag(256, LONG, [pw]),
            _Tag(257, LONG, [ph]),
            _Tag(258, SHORT, [8, 8, 8]),
            _Tag(259, SHORT, [7]),
            _Tag(262, SHORT, [6]),
            _Tag(273, LONG, [off]),
            _Tag(277, SHORT, [3]),
            _Tag(278, LONG, [ph]),
            _Tag(279, LONG, [len(preview_jpeg)]),
            _Tag(284, SHORT, [1]),
            _Tag(529, RATIONAL, [(1, 1), (1, 1)]),
            _Tag(530, SHORT, [1, 1]),
            _Tag(531, SHORT, [1]),
            _Tag(532, LONG, [1, 1, 1]),
        ]

    # ---- 第一遍：测量各块大小（offset 占位不影响大小）----
    p_ifd0, p_d0 = _build_ifd(main_tags(0, 0, -1, 1), 8)   # -1 保证 SubIFDs 元素数与真实一致
    p_ifdr, p_dr = _build_ifd(raw_tags(raw_offsets(0)), 0)
    p_ifdp, p_dp = _build_ifd(preview_tags(0), 0)
    p_ifdx, p_dx = _build_ifd(exif_tags(w, h), 0)

    pos = 8
    ifd0_off = pos
    thumb_off = pos + len(p_ifd0) + len(p_d0)
    raw_ifd_off = thumb_off + len(thumb_jpeg)
    if raw_ifd_off % 2:
        raw_ifd_off += 1
    raw_data_off = raw_ifd_off + len(p_ifdr) + len(p_dr)
    raw_total = len(raw_bytes)
    preview_ifd_off = raw_data_off + raw_total
    if preview_ifd_off % 2:
        preview_ifd_off += 1
    preview_off = preview_ifd_off + len(p_ifdp) + len(p_dp)
    exif_ifd_off = preview_off + len(preview_jpeg)
    if exif_ifd_off % 2:
        exif_ifd_off += 1

    ifd0, d0 = _build_ifd(main_tags(thumb_off, raw_ifd_off, preview_ifd_off, exif_ifd_off),
                          ifd0_off)
    ifdr, dr = _build_ifd(raw_tags(raw_offsets(raw_data_off)), raw_ifd_off)
    ifdp, dp = _build_ifd(preview_tags(preview_off), preview_ifd_off)
    ifdx, dx = _build_ifd(exif_tags(w, h), exif_ifd_off)
    if (len(ifd0) != len(p_ifd0) or len(d0) != len(p_d0) or len(ifdr) != len(p_ifdr)
            or len(dr) != len(p_dr) or len(ifdp) != len(p_ifdp) or len(dp) != len(p_dp)
            or len(ifdx) != len(p_ifdx) or len(dx) != len(p_dx)):
        raise RuntimeError("DNG 结构大小不稳定")

    with open(path, "wb") as f:
        f.write(b"II*\x00" + struct.pack("<I", ifd0_off))
        f.write(ifd0)
        f.write(d0)
        f.write(thumb_jpeg)
        if raw_ifd_off > thumb_off + len(thumb_jpeg):
            f.write(b"\x00")
        f.write(ifdr)
        f.write(dr)
        f.write(raw_bytes)
        if preview_ifd_off > raw_data_off + raw_total:
            f.write(b"\x00")
        f.write(ifdp)
        f.write(dp)
        f.write(preview_jpeg)
        if exif_ifd_off > preview_off + len(preview_jpeg):
            f.write(b"\x00")
        f.write(ifdx)
        f.write(dx)


def describe_dng(path: str) -> dict:
    """读回自己写的 DNG，用于自检。"""
    from .cr2 import TiffReader
    with open(path, "rb") as f:
        data = f.read()
    t = TiffReader(data)
    tags, _ = t.read_ifd(t.first_ifd_offset())
    out = {"has_preview": True}
    subs = t.values(tags[TAG_SUB_IFDS]) if TAG_SUB_IFDS in tags else []
    out["sub_ifds"] = len(subs)
    if subs:
        rt, _ = t.read_ifd(subs[0])
        for tag, name in ((256, "width"), (257, "height"), (258, "bits"), (259, "compression"),
                          (262, "photometric"), (277, "samples"),
                          (TAG_BLACK_LEVEL, "black"), (TAG_WHITE_LEVEL, "white"),
                          (33421, "cfa_repeat"), (33422, "cfa_pattern")):
            if tag in rt:
                vals = t.values(rt[tag])
                out[name] = vals[0] if len(vals) == 1 else vals
        out["has_cfa"] = 33421 in rt or 33422 in rt
    if TAG_DNG_VERSION in tags:
        out["dng_version"] = t.values(tags[TAG_DNG_VERSION])
    return out
