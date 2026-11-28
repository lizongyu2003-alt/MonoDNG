"""从 CR2 到单色 RAW 帧的处理流程。"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, field

import struct

import numpy as np

from . import cr2, ljpeg

__all__ = ["RawImage", "load", "estimate_black_level", "detect_repeats", "prepare_output",
           "CACHE_VERSION"]

CACHE_VERSION = "v1"


@dataclass
class RawImage:
    pixels: np.ndarray            # uint16, (h, w)
    black: int
    white: int
    bit_depth: int
    info: cr2.Cr2Info
    repeat: int = 1
    split_frame: bool = False
    orig_shape: tuple = ()
    notes: list = field(default_factory=list)
    source_kind: str = "RAW"

    @property
    def shape(self):
        return self.pixels.shape

    @property
    def unique_width(self) -> int:
        return self.pixels.shape[1] // max(1, self.repeat)


_cache_root_cache = []


def _cache_root() -> str | None:
    """选一个可写的缓存目录；都不可用就返回 None（不缓存）。"""
    if _cache_root_cache:
        return _cache_root_cache[0]
    cands = []
    env = os.environ.get("MONODNG_CACHE")
    if env:
        cands.append(env)
    if os.environ.get("LOCALAPPDATA"):
        cands.append(os.path.join(os.environ["LOCALAPPDATA"], "MonoDNG", "cache"))
    cands.append(os.path.join(tempfile.gettempdir(), "MonoDNG-cache"))
    for d in cands:
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_test")
            with open(probe, "wb"):
                pass
            os.remove(probe)
            _cache_root_cache.append(d)
            return d
        except Exception:
            continue
    _cache_root_cache.append(None)
    return None


def _cache_path(path: str) -> str | None:
    root = _cache_root()
    if not root:
        return None
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{CACHE_VERSION}"
    h = hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:20]
    return os.path.join(root, h + ".npy")


def _noop(frac, msg):
    pass


def load(path: str, progress=None, use_cache: bool = True, layout: str = "interleaved",
         reconstruct: bool = True, interp: str = "libraw") -> RawImage:
    """解析并解码 CR2 / MLV，返回单色 RAW 帧。"""
    progress = progress or _noop
    if str(path).lower().endswith(".mlv"):
        return _load_mlv(path, progress)
    progress(0.02, "解析 CR2 容器…")
    info = cr2.parse_cr2(path)
    if not info.raw_strip:
        raise ValueError("文件里没有找到 RAW 数据条")

    progress(0.06, "解析无损 JPEG（SOF3）帧头…")
    j = ljpeg.parse(info.raw_strip)
    info.raw_dimensions = (j.width, j.height)

    notes = []
    cpath = _cache_path(path) if use_cache else None
    pixels = None
    if cpath and os.path.exists(cpath):
        try:
            arr = np.load(cpath)
            if arr.ndim == 2:
                pixels = arr.astype(np.uint16, copy=False)
                progress(0.85, "使用解码缓存")
        except Exception:
            pixels = None

    if pixels is None:
        def dec_progress(f):
            progress(0.10 + 0.78 * f, f"解码无损 JPEG … {f * 100:5.1f}%")

        arr = ljpeg.decode(info.raw_strip, progress=dec_progress, layout=layout)
        progress(0.90, "组装像素阵列…")
        h, w, nc = arr.shape
        if nc == 1:
            pixels = np.clip(arr, 0, 0xFFFF).astype(np.uint16)
        elif nc == 2:
            # 两个分量按同一条扫描行交替排布：x = 2*col + comp
            out = np.empty((h, w * 2), dtype=np.uint16)
            out[:, 0::2] = np.clip(arr[:, :, 0], 0, 0xFFFF)
            out[:, 1::2] = np.clip(arr[:, :, 1], 0, 0xFFFF)
            pixels = out
        else:
            raise ValueError(f"不支持 {nc} 个分量的无损 JPEG")
        del arr
        if cpath:
            try:
                np.save(cpath, pixels)      # 缓存的是原始帧，与是否还原无关
            except Exception:
                pass

    frame_shape = pixels.shape
    # 优先信任 CR2 头里的 RawImageSegmentation：它描述的正是切片布局，
    # 只要 slices[1]+slices[2] 刚好等于帧宽，就一定是这种排布。
    # （之前只看左右两半的差值，遇到偏亮/噪声大的图会漏判，导致输出成四块）
    sl = list(getattr(info, "slices", None) or [])
    meta_split = (len(sl) >= 3 and sl[0] >= 1 and sl[1] > 0 and sl[2] > 0
                  and (sl[1] + sl[2]) == frame_shape[1])
    split = meta_split or detect_split_frame(pixels)
    if split and reconstruct:
        progress(0.92, "检测到分块排布，还原成单幅画面…")
        pixels = reconstruct_split_frame(pixels, interp=interp, slices=info.slices)
    px_black = estimate_black_level(pixels, int(pixels.max()))
    # 1) 先按数据把传感器四周的遮光黑边 / 无效行裁掉
    pixels, crop = trim_borders(pixels, px_black)
    if any(crop):
        notes.append(f"裁掉传感器遮光/无效边：左{crop[0]} 上{crop[1]} 右{crop[2]} 下{crop[3]}")
    # 2) 再按机内 JPEG 的尺寸居中取有效成像区（相机自己就是这么裁的）
    oh, ow = pixels.shape
    pw, ph = getattr(info, "preview_size", (0, 0)) or (0, 0)
    if pw and ph and pw <= ow and ph <= oh and (pw < ow or ph < oh):
        x0 = (ow - pw) // 2
        y0 = (oh - ph) // 2
        pixels = pixels[y0:y0 + ph, x0:x0 + pw]
        notes.append(f"按机内 JPEG 有效区裁切到 {pw}×{ph}")

    progress(0.94, "估计黑电平 / 白电平…")
    black = px_black
    white = estimate_white_level(pixels, black, j.precision)

    img = RawImage(pixels=pixels, black=black, white=white, bit_depth=j.precision, info=info)
    img.split_frame = split
    img.orig_shape = frame_shape
    img.notes = notes
    notes.append(f"无损 JPEG: {j.width}×{j.height}×{j.ncomp} 分量, {j.precision}bit, "
                 f"预测器 P{j.predictor}")
    notes.append(f"传感器帧: {frame_shape[1]}×{frame_shape[0]}")
    if split:
        if reconstruct:
            notes.append("检测到分块排布 [左|左]/[右|右]，已还原成单幅画面 "
                         f"{pixels.shape[1]}×{pixels.shape[0]}")
        else:
            notes.append("⚠ 像素数据为分块排布（未还原）")
    progress(1.0, "完成")
    return img


def _load_mlv(path: str, progress) -> RawImage:
    """MLV（魔灯视频）里取一帧，转成和 CR2 一样的单色 RAW 帧。"""
    import datetime as _dt
    import os as _os

    from . import mlv as _mlv

    progress(0.05, "解析 MLV 容器…")
    pixels, mi = _mlv.load_frame(path, index=-1, progress=progress)

    # 去掉首尾整行饱和的无效行（MLV 帧底部常有填充）
    pixels, trimmed = trim_invalid_rows(pixels, max_rows=8)

    info = cr2.Cr2Info()
    info.file_size = _os.path.getsize(path)
    cam = (mi.camera or "").strip()
    info.model = cam
    info.make = "Canon" if cam.lower().startswith("canon") else ""
    info.datetime = mi.datetime_str or _dt.datetime.fromtimestamp(
        _os.path.getmtime(path)).strftime("%Y:%m:%d %H:%M:%S")
    info.raw_strip = b""
    # MLV 的曝光信息（EXPO/LENS 块），反推自 MLV-App 导出的同帧 DNG
    if mi.iso:
        info.iso = mi.iso
    if mi.shutter_us:
        info.exposure_time = round(mi.shutter_us / 1000.0) / 1000.0
    if mi.focal_mm:
        info.focal_length = mi.focal_mm
    if mi.aperture:
        info.f_number = mi.aperture

    black = int(mi.black) or 2048
    white = (1 << int(mi.bit_depth)) - 1
    notes = [f"MLV：共 {mi.frame_count} 帧，取第 {mi.frame_index + 1} 帧",
             f"帧尺寸 {pixels.shape[1]}×{pixels.shape[0]} · {mi.bit_depth}bit · 黑电平 {black}"]
    if trimmed:
        notes.append(f"去掉 {trimmed} 行无效（饱和）行")
    if mi.modules:
        notes.append("MLV 模块: " + ", ".join(dict.fromkeys(mi.modules)))

    img = RawImage(pixels=pixels, black=black, white=white,
                   bit_depth=int(mi.bit_depth), info=info)
    img.orig_shape = pixels.shape
    img.notes = notes
    img.source_kind = "MLV"
    progress(1.0, "完成")
    return img


def trim_invalid_rows(pixels: np.ndarray, max_rows: int = 6, frac: float = 0.45):
    """去掉首尾整行饱和的无效行（Canon raw 最上面常有一行全白）。"""
    h = pixels.shape[0]
    vmax = int(pixels.max())
    lo, hi = 0, h
    while lo < max_rows and hi - lo > 16:
        row = pixels[lo]
        if np.count_nonzero(row >= vmax - 2) >= frac * row.size:
            lo += 1
        else:
            break
    while (h - hi) < max_rows and hi - lo > 16:
        row = pixels[hi - 1]
        if np.count_nonzero(row >= vmax - 2) >= frac * row.size:
            hi -= 1
        else:
            break
    if lo or hi < h:
        return pixels[lo:hi], lo + (h - hi)
    return pixels, 0


def trim_borders(pixels: np.ndarray, black: int, max_px: int = 128,
                 dark_frac: float = 0.95) -> tuple[np.ndarray, tuple]:
    """裁掉传感器四周的遮光（光学黑）边和饱和无效行。

    遮光边的特征：整行/整列几乎全是黑电平（或全饱和），和正常画面明显不同。
    """
    h, w = pixels.shape
    vmax = int(pixels.max())
    dark = pixels <= black + 24
    sat = pixels >= vmax - 4

    col_d = dark.mean(axis=0); col_s = sat.mean(axis=0)
    row_d = dark.mean(axis=1); row_s = sat.mean(axis=1)

    def flags_row(i):
        return row_d[i] > dark_frac or row_s[i] > 0.45

    def flags_col(i):
        return col_d[i] > dark_frac or col_s[i] > 0.45

    def edge_count(get_flag, n):
        """取最长的“边界前缀”：允许中间夹杂个别过渡行/列。"""
        best = 0
        bad = 0
        for i in range(min(max_px, n)):
            bad += 1 if get_flag(i) else 0
            if bad / (i + 1) >= 0.9:
                best = i + 1
        return best

    top = edge_count(flags_row, h)
    bot = edge_count(lambda i: flags_row(h - 1 - i), h)
    left = edge_count(flags_col, w)
    right = edge_count(lambda i: flags_col(w - 1 - i), w)
    if h - top - bot < 32 or w - left - right < 32:
        return pixels, (0, 0, 0, 0)
    if not (top or bot or left or right):
        return pixels, (0, 0, 0, 0)
    return pixels[top:h - bot, left:w - right], (left, top, right, bot)


def detect_split_frame(pixels: np.ndarray, tol_ratio: float = 0.004) -> bool:
    """检测「左右分块 + 整幅重复」的排布：``[左|左] / [右|右]``。

    判据：帧的左右两半逐像素几乎相同（正常照片不会出现）。
    """
    h, w = pixels.shape
    if h % 4 or w % 4:
        return False
    half = w // 2
    rng = max(1, int(pixels.max()) - int(pixels.min()))
    diff = np.abs(pixels[:, :half].astype(np.int32) - pixels[:, half:].astype(np.int32)).mean()
    return float(diff) < rng * tol_ratio


def reconstruct_split_frame(pixels: np.ndarray, interp: str = "libraw",
                            slices=None) -> np.ndarray:
    """把切片存储的帧还原成一张完整画面。

    这个文件在 CR2 头里声明 ``RawImageSegmentation = (1, 2640, 2640)``，
    即无损 JPEG 的宽度（2640）只有真实宽度的一半——它把 2 个分量算作一个采样。
    按 LibRaw ``lossless_jpeg_load_raw()`` 的映射，采样流的前半段是画面左 2640 列、
    后半段是右 2640 列，各自行优先排列，横向拼起来就是 5280×3528 的完整画面。

    `interp`:
      - ``"libraw"``（默认）按 LibRaw 的切片映射直接重排，**不做任何插值**；
      - ``"cubic"`` / ``"linear"`` 旧做法：取上下两带的左块左右拼接，再纵向插值 2 倍。
    """
    h, w = pixels.shape
    if interp == "libraw":
        s = list(slices) if slices else [1, w // 2, w // 2]
        if s[0] >= 1 and len(s) >= 3 and s[1] > 0 and s[2] > 0:
            stream = pixels.reshape(-1)
            need = (s[0] * s[1] + s[2]) * h
            if stream.size >= need:
                blocks = []
                pos = 0
                for k in range(s[0] + 1):
                    cw = s[1] if k < s[0] else s[2]
                    take = cw * h
                    blocks.append(stream[pos:pos + take].reshape(h, cw))
                    pos += take
                return np.hstack(blocks)
        interp = "cubic"        # 切片参数异常就退回旧做法

    half_h, half_w = h // 2, w // 2
    img = np.concatenate([pixels[:half_h, :half_w], pixels[half_h:, :half_w]], axis=1)
    out = np.empty((half_h * 2, img.shape[1]), dtype=np.uint16)
    out[0::2] = img
    if interp == "linear":
        if half_h > 1:
            mids = (img[:-1].astype(np.uint32) + img[1:].astype(np.uint32)) // 2
            out[1:-1:2] = mids.astype(np.uint16)
    elif half_h > 2:
        s = img.astype(np.float32)
        # 上下各补一行（边界复制），便于取 i-1 / i / i+1 / i+2 四个抽头
        pad = np.vstack([s[:1], s, s[-1:], s[-1:]])
        p0 = pad[0:half_h]
        p1 = pad[1:half_h + 1]
        p2 = pad[2:half_h + 2]
        p3 = pad[3:half_h + 3]
        # Catmull-Rom 在 t=0.5 处的权重：(-1, 9, 9, -1)/16
        mids = (-p0 + 9.0 * p1 + 9.0 * p2 - p3) * (1.0 / 16.0)
        np.clip(mids, 0, 65535, out=mids)
        out[1:-1:2] = mids[:half_h - 1].astype(np.uint16)
    elif half_h > 1:
        mids = (img[:-1].astype(np.uint32) + img[1:].astype(np.uint32)) // 2
        out[1:-1:2] = mids.astype(np.uint16)
    out[-1] = img[-1]
    return out


def estimate_black_level(pixels: np.ndarray, white: int) -> int:
    """估计光学黑电平。

    优先看画面左边缘 / 上边缘：传感器的光学黑（masked）像素通常就在这里，
    它们的均值非常稳定，是最可靠的零点。边缘不可用时退回低亮度直方图峰。
    """
    rng = max(1, int(white) - int(pixels.min()))
    h, w = pixels.shape
    edge_tiles = []
    r0 = min(8, max(0, h // 32))          # 跳过最上面几行（常是无效行）
    c0 = min(4, max(0, w // 64))
    if w >= 64 and h - r0 > 16:
        edge_tiles.append(pixels[r0: r0 + max(16, h // 8), c0:c0 + 16].ravel())
    if h >= 64 and w - c0 > 16:
        edge_tiles.append(pixels[r0:r0 + 8, c0: c0 + max(16, w // 8)].ravel())
    if edge_tiles:
        edge = np.concatenate(edge_tiles).astype(np.int32)
        med = float(np.median(edge))
        p5, p95 = np.percentile(edge, [5, 95])
        spread = float(p95 - p5)
        if spread < rng * 0.02 and med < pixels.min() + rng * 0.06:
            return int(round(med / 8.0) * 8)

    # 退路：低亮度区直方图峰
    lo = int(pixels.min())
    hi = lo + max(64, rng // 16)
    sub = pixels[(pixels >= lo) & (pixels <= hi)]
    if sub.size < 1000:
        return lo
    bins = 64
    hist, edges = np.histogram(sub, bins=bins, range=(lo, hi))
    k = int(np.argmax(hist))
    sel = sub[(sub >= edges[k]) & (sub <= edges[k + 1])]
    val = float(np.median(sel)) if sel.size else (edges[k] + edges[k + 1]) / 2
    return int(round(val / 8.0) * 8)


def estimate_white_level(pixels: np.ndarray, black: int, bit_depth: int = 14) -> int:
    """白电平 = 传感器满量程（14bit 就是 16383），**不是**画面里的最亮值。

    这是唯一"不改动画面亮度"的写法：BlackLevel / WhiteLevel 描述的是传感器，
    而不是这一张图的内容。用分位数或画面最大值当白电平，等于对每张图自动提亮，
    亮部被整体抬高、高光被顶掉——这正是之前两次"比原 RAW 亮、高光溢出"的原因。
    """
    return (1 << int(bit_depth)) - 1


def _detect_once(pixels: np.ndarray, rng: int) -> int:
    h, w = pixels.shape
    tol = max(3.0, rng * 0.005)
    for k in (8, 4, 2):
        if w % k:
            continue
        bw = w // k
        diff = np.abs(pixels[:, :bw].astype(np.int32) - pixels[:, bw:2 * bw]).mean()
        if diff < tol:
            return k
    return 1


def detect_repeats(pixels: np.ndarray, white: int, max_factor: int = 16) -> int:
    """检测像素数据里整块重复的次数（某些合成/异常文件会出现）。返回最小重复周期数。"""
    rng = max(1, int(white) - int(pixels.min()))
    total = 1
    block = pixels
    while total * 2 <= max_factor:
        k = _detect_once(block, rng)
        if k == 1:
            break
        total *= k
        block = block[:, : block.shape[1] // k]
    return total


def apply_tone_curve(lin: np.ndarray, gamma: float = 1 / 2.2, s_curve: float = 1.12) -> np.ndarray:
    """和预览用同一条曲线：gamma + 轻微 S 形，让线性 RAW 看起来像正常照片。"""
    t = np.clip(lin, 0, 1)
    if gamma != 1.0:
        t = np.power(t, gamma)
    if s_curve != 1.0:
        t = np.clip((t - 0.5) * s_curve + 0.5, 0, 1)
    return t


def prepare_output(img: RawImage, *, bin2x2: bool = False, normalize: bool = False,
                   tone_curve: bool = True, black: int | None = None, white: int | None = None,
                   cols: int | None = None, scale: int = 1) -> tuple[np.ndarray, int, int]:
    """生成最终要写进 DNG 的像素与黑/白电平。

    ``tone_curve=True``（默认）会把线性数据按预览同款曲线编码后写进 0–16383，
    这样把 DNG 当普通 16bit 灰度图看的软件也能得到正确亮度（不再发黑）。
    ``normalize=True`` 时再线性拉伸到 16bit 满量程。
    """
    data = img.pixels
    b = img.black if black is None else int(black)
    w = img.white if white is None else int(white)
    if cols and 0 < cols < data.shape[1]:
        data = data[:, :cols]
    if scale and scale > 1:
        k = int(scale)
        hh, ww = data.shape[0] // k * k, data.shape[1] // k * k
        blk = data[:hh, :ww].astype(np.uint32).reshape(hh // k, k, ww // k, k)
        data = (blk.sum(axis=(1, 3)) // (k * k)).astype(np.uint16)
    if bin2x2:
        hh, ww = data.shape[0] // 2 * 2, data.shape[1] // 2 * 2
        d = data[:hh, :ww].astype(np.uint32)
        data = ((d[0::2, 0::2] + d[0::2, 1::2] + d[1::2, 0::2] + d[1::2, 1::2]) // 4).astype(np.uint16)
    if not tone_curve and not normalize:
        return np.ascontiguousarray(data), b, w
    span = max(1, w - b)
    lin = np.clip((np.asarray(data, np.float32) - b) / span, 0, 1)
    if tone_curve:
        # 曲线编码后填满 16bit 容器：任何把它们当普通灰度图/16bit TIFF 看的软件，
        # 亮度都会和预览一致，不会再发黑。
        lin = apply_tone_curve(lin)
        out = lin * 65535.0
        return np.clip(out, 0, 65535).astype(np.uint16), 0, 65535
    out = lin * 65535.0
    return np.clip(out, 0, 65535).astype(np.uint16), 0, 65535


def make_preview_jpeg(pixels: np.ndarray, black: int = 0, white: int = 65535,
                      max_w: int = 1600, gamma: float = 1 / 2.2, s_curve: float = 1.12,
                      quality: int = 90) -> bytes:
    """给 DNG 生成一张内嵌 JPEG 预览（查看器靠它显示缩略图/预览）。"""
    import io

    from PIL import Image

    a = np.asarray(pixels)
    if a.dtype != np.uint16:
        a = np.clip(a, 0, 65535).astype(np.uint16)
    h, w = a.shape
    step = max(1, int(np.ceil(w / max_w)))
    if step > 1:
        hh, ww = h // step * step, w // step * step
        blk = a[:hh, :ww].astype(np.uint32).reshape(hh // step, step, ww // step, step)
        small = (blk.sum(axis=(1, 3)) // (step * step)).astype(np.uint16)
    else:
        small = a
    span = max(1, int(white) - int(black))
    lin = np.clip((small.astype(np.float32) - float(black)) / span, 0, 1)
    # 轻微 S 曲线，贴近普通照片的观感
    if gamma != 1.0:
        lin = np.power(lin, gamma)
    if s_curve != 1.0:
        lin = np.clip((lin - 0.5) * s_curve + 0.5, 0, 1)
    img = Image.fromarray((lin * 255).astype(np.uint8), "L").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, optimize=True, progressive=False,
             subsampling=0)
    return buf.getvalue()


def build_exif(info, software: str = "MonoDNG", image_desc: str = "",
               pixel_size: tuple[int, int] | None = None) -> bytes:
    """构造 JPEG 用的 EXIF 数据块（TIFF 结构字节，Pillow 会自己加 Exif 头）。

    关键点：光圈/快门/ISO/焦距/拍摄时间必须放在 **Exif 子 IFD**（0x8769 指向），
    只写进 IFD0 的话 Windows 属性、多数看图软件都读不到。
    """
    from .dng import (ASCII, LONG, RATIONAL, SHORT, UNDEFINED, _Tag, _build_ifd,
                      _ratio)

    dt = (getattr(info, "datetime", "") or "").strip()
    make = getattr(info, "make", "") or ""
    model = getattr(info, "model", "") or ""
    lens = getattr(info, "lens_model", "") or ""

    def ifd0(exif_off):
        tags = [
            _Tag(0x0112, SHORT, [1]),               # Orientation
            _Tag(0x8769, LONG, [exif_off]),         # 指向 Exif 子 IFD
        ]
        if make:
            tags.append(_Tag(0x010F, ASCII, make))
        if model:
            tags.append(_Tag(0x0110, ASCII, model))
        if software:
            tags.append(_Tag(0x0131, ASCII, software))
        if image_desc:
            tags.append(_Tag(0x010E, ASCII, image_desc))
        if dt:
            tags.append(_Tag(0x0132, ASCII, dt))    # DateTime
        return tags

    def exif_ifd():
        tags = [_Tag(0x9000, UNDEFINED, b"0232")]  # ExifVersion 2.32
        if dt:
            tags.append(_Tag(0x9003, ASCII, dt))    # DateTimeOriginal
            tags.append(_Tag(0x9004, ASCII, dt))    # DateTimeDigitized
        for tag, attr in ((0x829A, "exposure_time"), (0x829D, "f_number"),
                          (0x920A, "focal_length")):
            v = getattr(info, attr, None)
            if v:
                tags.append(_Tag(tag, RATIONAL, [_ratio(v)]))
        iso = getattr(info, "iso", None)
        if iso:
            tags.append(_Tag(0x8827, SHORT, [int(iso)]))   # ISOSpeedRatings
        if lens:
            tags.append(_Tag(0xA434, ASCII, lens))         # LensModel
        if pixel_size:
            tags.append(_Tag(0xA002, LONG, [int(pixel_size[0])]))
            tags.append(_Tag(0xA003, LONG, [int(pixel_size[1])]))
        return tags

    # 两遍：先量出 IFD0 大小，才能算出 Exif 子 IFD 的偏移
    p_ifd0, p_d0 = _build_ifd(ifd0(1), 8)
    exif_off = 8 + len(p_ifd0) + len(p_d0)
    if exif_off % 2:
        exif_off += 1
    ifd0_b, d0_b = _build_ifd(ifd0(exif_off), 8)
    exif_b, exif_d = _build_ifd(exif_ifd(), exif_off)
    body = bytearray(b"II*\x00" + (8).to_bytes(4, "little"))
    body += ifd0_b + d0_b
    if exif_off > 8 + len(ifd0_b) + len(d0_b):
        body += b"\x00"
    body += exif_b + exif_d
    return bytes(body)


def write_jpeg(path: str, pixels: np.ndarray, black: int = 0, white: int = 65535,
               gamma: float = 1 / 2.2, s_curve: float = 1.12,
               quality: int = 92, ev: float = 0.0, shadow: float = 0.0,
               highlight: float = 0.0, contrast: float = 0.0,
               exif=None) -> str:
    """把单色像素直接存成一张全尺寸 JPEG（供「输出 JPEG」选项用）。"""
    from PIL import Image

    a = np.asarray(pixels)
    if a.dtype != np.uint16:
        a = np.clip(a, 0, 65535).astype(np.uint16)
    span = max(1, int(white) - int(black))
    lin = np.clip((a.astype(np.float32) - float(black)) / span, 0, 1)
    if ev:
        lin = np.clip(lin * (2.0 ** float(ev)), 0, 1)
    out = np.power(lin, gamma) if gamma != 1.0 else lin
    if shadow or highlight or contrast:
        out = apply_tone(out, shadow, highlight, contrast)
    if s_curve != 1.0:
        out = np.clip((out - 0.5) * s_curve + 0.5, 0, 1)
    img = Image.fromarray((out * 255).astype(np.uint8), "L").convert("RGB")
    img.save(path, "JPEG", quality=quality, optimize=True, subsampling=0)
    if exif:
        _inject_app1(path, exif)
    return path


def _inject_app1(path: str, tiff_blob: bytes) -> None:
    """把 EXIF(APP1) 段直接插到 SOI 之后。

    Pillow 对 bytes 形式的 exif 支持因版本而异（有的版本会静默丢弃），
    自己插段最稳：SOI + APP1 + 原有其它段。
    """
    payload = b"Exif\x00\x00" + bytes(tiff_blob)
    if len(payload) + 2 > 0xFFFF:
        return
    seg = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    with open(path, "rb+") as f:
        data = f.read()
        if not data.startswith(b"\xff\xd8"):
            return
        if data[2:4] == b"\xff\xe1" and data[6:10] == b"Exif":
            return
        f.seek(0)
        f.write(data[:2] + seg + data[2:])
        f.truncate()


def _smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / max(1e-6, (e1 - e0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_tone(disp, shadow: float = 0.0, highlight: float = 0.0, contrast: float = 0.0):
    """显示域（0..1）上的阴影 / 高光 / 对比调整。

    做法参照 Lightroom 基本面板：**逐像素的平滑色调曲线**，
    不按空间区域判断，所以不会出现光晕、也没有区块断裂——
    曲线本身连续可导，任何渐变都是无缝过渡。

      阴影：在 0 … 0.55 的范围内把权重从 1 平滑降到 0（中灰以上完全不受影响）
      高光：只在 0.70 … 1.0 的范围内生效，0.70 以下（含大部分中灰/亮中调）完全不动
      幅度上限 ±0.18，±100 是明显但不粗暴，不是把画面推平
    """
    d = np.clip(np.asarray(disp, dtype=np.float32), 0.0, 1.0)
    s = float(shadow) / 100.0
    h = float(highlight) / 100.0
    c = float(contrast) / 100.0
    out = d
    if s:
        w_s = 1.0 - _smoothstep(0.00, 0.50, d)
        out = out + s * 0.20 * w_s
    if h:
        # 高光：在 0.68…1.0 这段上做「单调曲线」——归一化后同时调 gamma 和增益，
        # 两个因子都随 t 单调，所以整条曲线严格单调（不会出现亮部反相/断层），
        # 也不会像加法那样把 0.8–1.0 压成一团灰（层次全部保留）。
        lo = 0.58
        t = np.clip((d - lo) / (1.0 - lo), 0.0, 1.0)
        if h < 0:                    # 压高光：以整体降增益为主，gamma 只轻微加陡
            e, ga = 1.0 - h * 0.15, 1.0 + h * 0.30
        else:                        # 提高光：温和一些，避免在 0.68 处形成硬拐点
            e, ga = 1.0 - h * 0.25, 1.0 + h * 0.20
        hi_part = lo + np.power(t, e) * (1.0 - lo) * ga
        # 注意用 out（已经叠加了阴影）而不是 d，否则一调高光就会把阴影的改动丢掉
        out = np.where(d <= lo, out, hi_part)
    if c:
        out = (out - 0.5) * (1.0 + 0.8 * c) + 0.5
    return np.clip(out, 0.0, 1.0)
