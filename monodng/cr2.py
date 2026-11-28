"""Canon CR2 容器解析（TIFF/EP 变体）。

只做本工具需要的事：读 IFD、取 raw 数据条、取相机元数据。
"""
from __future__ import annotations

import struct

TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}

TAG_NAMES = {
    0x0100: "ImageWidth", 0x0101: "ImageLength", 0x0102: "BitsPerSample",
    0x0103: "Compression", 0x0106: "PhotometricInterpretation",
    0x010E: "ImageDescription", 0x010F: "Make", 0x0110: "Model",
    0x0111: "StripOffsets", 0x0112: "Orientation", 0x0115: "SamplesPerPixel",
    0x0116: "RowsPerStrip", 0x0117: "StripByteCounts", 0x011C: "PlanarConfiguration",
    0x0131: "Software", 0x0132: "DateTime", 0x013B: "Artist",
    0x0201: "JPEGInterchangeFormat", 0x0202: "JPEGInterchangeFormatLength",
    0x8298: "Copyright", 0x8769: "ExifIFD", 0x8825: "GPSIFD",
    0xC5D8: "CanonRawIFD", 0xC5D9: "Canon?", 0xC5E0: "Canon?", 0xC6C5: "Canon?",
    0xC640: "CR2Slice", 0xC6DC: "CanonSliceInfo",
    # Exif
    0x829A: "ExposureTime", 0x829D: "FNumber", 0x8827: "ISOSpeedRatings",
    0x9003: "DateTimeOriginal", 0x920A: "FocalLength", 0x9290: "SubSecTime",
    0xA002: "PixelXDimension", 0xA003: "PixelYDimension", 0xA434: "LensModel",
}


class TiffReader:
    def __init__(self, data: bytes):
        self.data = data
        if data[:2] == b"II":
            self.e = "<"
        elif data[:2] == b"MM":
            self.e = ">"
        else:
            raise ValueError("不是 TIFF/CR2 文件（字节序标记无效）")
        self.u16 = struct.Struct(self.e + "H").unpack_from
        self.u32 = struct.Struct(self.e + "I").unpack_from

    def _u16(self, off):
        return self.u16(self.data, off)[0]

    def _u32(self, off):
        return self.u32(self.data, off)[0]

    def first_ifd_offset(self) -> int:
        return self._u32(4)

    def read_ifd(self, offset: int) -> tuple[dict, int]:
        """返回 (tag -> (type, count, value_offset), next_ifd_offset)。"""
        n = self._u16(offset)
        tags = {}
        for i in range(n):
            e = offset + 2 + i * 12
            tag, typ, cnt = struct.unpack_from(self.e + "HHI", self.data, e)
            tags[tag] = (typ, cnt, e + 8)
        nxt = self._u32(offset + 2 + n * 12)
        return tags, nxt

    def value_bytes(self, typ: int, cnt: int, voff: int) -> bytes:
        size = TYPE_SIZES.get(typ, 1) * cnt
        if size <= 4:
            return self.data[voff:voff + size]
        return self.data[self._u32(voff):self._u32(voff) + size]

    def values(self, entry) -> list:
        typ, cnt, voff = entry
        raw = self.value_bytes(typ, cnt, voff)
        out = []
        for i in range(cnt):
            o = i * TYPE_SIZES.get(typ, 1)
            if typ in (1, 2, 6, 7):
                out.append(raw[o])
            elif typ == 3:
                out.append(struct.unpack_from(self.e + "H", raw, o)[0])
            elif typ == 4:
                out.append(struct.unpack_from(self.e + "I", raw, o)[0])
            elif typ == 8:
                out.append(struct.unpack_from(self.e + "h", raw, o)[0])
            elif typ == 9:
                out.append(struct.unpack_from(self.e + "i", raw, o)[0])
            elif typ == 5:
                a, b = struct.unpack_from(self.e + "II", raw, o)
                out.append(a / b if b else 0.0)
            elif typ == 10:
                a, b = struct.unpack_from(self.e + "ii", raw, o)
                out.append(a / b if b else 0.0)
        return out

    def as_text(self, entry) -> str:
        typ, cnt, voff = entry
        return self.value_bytes(typ, cnt, voff).decode("utf-8", "replace").strip("\x00 ")

    def scalar(self, entry, default=None):
        vals = self.values(entry)
        return vals[0] if vals else default


class Cr2Info:
    """一个 CR2 文件解析后的结果。"""

    def __init__(self):
        self.make = ""
        self.model = ""
        self.datetime = ""
        self.artist = ""
        self.software = ""
        self.orientation = 1
        self.compression = 1
        self.raw_strip = b""
        self.raw_strip_offset = 0
        self.raw_dimensions = (0, 0)     # 由无损 JPEG 帧头决定，解析后填
        self.exposure_time = None
        self.f_number = None
        self.iso = None
        self.focal_length = None
        self.lens_model = ""
        self.slices = None
        self.preview_jpeg = b""
        self.preview_size = (0, 0)
        self.raw_ifd_offset = 0
        self.file_size = 0

    def __repr__(self):
        return (f"Cr2Info({self.make} {self.model}, raw={len(self.raw_strip)} bytes, "
                f"compression={self.compression})")

    @property
    def camera_name(self) -> str:
        """'Canon' + 'Canon EOS M' 这种重复组合只保留一份。"""
        make, model = (self.make or "").strip(), (self.model or "").strip()
        if not make:
            return model or "Unknown Camera"
        if not model:
            return make
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}"


def parse_cr2(path: str) -> Cr2Info:
    with open(path, "rb") as f:
        data = f.read()
    t = TiffReader(data)
    info = Cr2Info()
    info.file_size = len(data)

    is_cr2 = data[8:10] == b"CR"
    if is_cr2:
        info.raw_ifd_offset = t._u32(12)
    ifd0_off = t.first_ifd_offset()

    tags0, next0 = t.read_ifd(ifd0_off)
    if 0x010F in tags0:
        info.make = t.as_text(tags0[0x010F])
    if 0x0110 in tags0:
        info.model = t.as_text(tags0[0x0110])
    if 0x0132 in tags0:
        info.datetime = t.as_text(tags0[0x0132])
    if 0x013B in tags0:
        info.artist = t.as_text(tags0[0x013B])
    if 0x0131 in tags0:
        info.software = t.as_text(tags0[0x0131])
    if 0x0112 in tags0:
        info.orientation = int(t.scalar(tags0[0x0112], 1))

    # 缩略图 / 预览 JPEG
    preview = None
    if 0x0201 in tags0 and 0x0202 in tags0:
        off = int(t.scalar(tags0[0x0201]))
        ln = int(t.scalar(tags0[0x0202]))
        preview = data[off:off + ln]
    if preview is None and 0x0111 in tags0 and 0x0103 in tags0 and int(t.scalar(tags0[0x0103])) == 6:
        off = int(t.scalar(tags0[0x0111]))
        ln = int(t.scalar(tags0[0x0117]))
        preview = data[off:off + ln]
    if preview:
        info.preview_jpeg = preview
        if 0x0100 in tags0:
            info.preview_size = (int(t.scalar(tags0[0x0100])), int(t.scalar(tags0[0x0101], 0)))

    # Exif
    if 0x8769 in tags0:
        exif_tags, _ = t.read_ifd(int(t.scalar(tags0[0x8769])))
        for tag, attr in ((0x829A, "exposure_time"), (0x829D, "f_number"),
                          (0x8827, "iso"), (0x920A, "focal_length")):
            if tag in exif_tags:
                val = t.values(exif_tags[tag])
                if val:
                    setattr(info, attr, val[0])
        if 0xA434 in exif_tags:
            info.lens_model = t.as_text(exif_tags[0xA434])

    # 找 raw IFD：优先 CR2 头给出的偏移，否则遍历 IFD 链
    raw_tags = _find_raw_ifd(t, info.raw_ifd_offset, ifd0_off, next0)
    if raw_tags is None:
        raise ValueError("未找到 RAW 数据 IFD（可能不是标准 CR2）")

    comp = int(t.scalar(raw_tags.get(0x0103, (3, 1, 0)), 1)) if 0x0103 in raw_tags else 1
    info.compression = comp
    if 0xC640 in raw_tags:
        info.slices = t.values(raw_tags[0xC640])

    if 0x0111 not in raw_tags:
        raise ValueError("RAW IFD 缺少 StripOffsets")
    offs = t.values(raw_tags[0x0111])
    counts = t.values(raw_tags[0x0117]) if 0x0117 in raw_tags else []
    strip = bytearray()
    for i, o in enumerate(offs):
        n = counts[i] if i < len(counts) else (counts[0] if counts else 0)
        strip += data[o:o + n]
    info.raw_strip = bytes(strip)
    info.raw_strip_offset = offs[0]
    return info


def _find_raw_ifd(t: TiffReader, hint: int, ifd0_off: int, next0: int):
    """定位承载 raw 数据的 IFD。"""
    if hint:
        try:
            tags, _ = t.read_ifd(hint)
            if 0x0111 in tags:
                return tags
        except Exception:
            pass
    # 遍历 IFD 链，挑字节数最大的那条（raw 一定最大）
    best = None
    best_size = -1
    off = ifd0_off
    seen = set()
    while off and off not in seen and off < len(t.data):
        seen.add(off)
        try:
            tags, nxt = t.read_ifd(off)
        except Exception:
            break
        if 0x0111 in tags and 0x0117 in tags:
            total = sum(t.values(tags[0x0117]))
            if 0x0103 in tags and int(t.scalar(tags[0x0103])) in (1, 6, 7) and total > best_size:
                best_size = total
                best = tags
        off = nxt
    return best
