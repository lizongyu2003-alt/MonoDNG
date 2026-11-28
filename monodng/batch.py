"""批处理：把多张 RAW 并行转换。每个任务在一个独立进程里跑，吃满多核。

进程池的 worker 必须是模块级函数、参数必须可 pickle，所以这里不碰任何 GUI 对象。
"""
from __future__ import annotations

import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

__all__ = ["convert_one", "run_batch", "default_workers"]

_SOFTWARE = None


def default_workers() -> int:
    """并行进程数：按 CPU 和「可用物理内存」双重限制。

    一张全尺寸 DNG 单进程峰值约 350MB，这里按每进程 600MB 预留，
    避免核数多但内存小的机器同时开一堆进程把内存吃爆。
    """
    n = max(1, (os.cpu_count() or 2) - 1)
    n = min(n, 8)
    try:
        import ctypes

        class _MemStat(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemStat()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            avail_mb = st.ullAvailPhys / (1024 * 1024)
            n = max(1, min(n, int(avail_mb // 600)))
    except Exception:
        pass
    return max(1, n)


def convert_one(job: dict) -> dict:
    """转换单张 RAW。job 的键：src / dst / 以及下面这些选项。"""
    from . import dng, pipeline

    src = job["src"]
    dst = job["dst"]
    t0 = time.time()
    try:
        img = pipeline.load(src, use_cache=job.get("cache", True),
                            interp=job.get("interp", "libraw"))
        opts = dict(bin2x2=job.get("bin2x2", False),
                    tone_curve=job.get("tone_curve", False),
                    black=job.get("black") or img.black,
                    white=job.get("white") or img.white,
                    cols=None,
                    scale=max(1, int(job.get("scale", 1))))
        pix, black, white = pipeline.prepare_output(img, **opts)
        use_curve = job.get("tone_curve", False)
        fmt = job.get("fmt", "dng")
        jpg = os.path.splitext(dst)[0] + ".jpg"
        if fmt in ("both", "jpeg"):
            import numpy as _np
            # 和界面预览一致：把白电平压到画面高光处再输出，否则 JPEG 会明显偏暗
            mode = job.get("jpg_bright", "safe")
            sub = pix[::8, ::8]
            if mode == "safe":
                lo, hi = black, int(_np.max(pix))
            elif mode == "shadow":
                lo, hi = int(_np.min(pix)), int(_np.max(pix))
            elif mode == "balanced":
                lo = int(_np.percentile(sub, 0.5))
                hi = int(_np.percentile(sub, 99.5))
            else:
                lo = black
                hi = int(min(white, max(float(_np.percentile(img.pixels[::8, ::8], 99.8)),
                                        black + 1)))
            hi = max(hi, lo + 1)
            pipeline.write_jpeg(jpg, pix, max(0, lo), min(hi, white),
                                gamma=1.0 if use_curve else job.get("jpg_gamma", 0.45),
                                s_curve=1.0, quality=int(job.get("jpg_quality", 95)),
                                exif=pipeline.build_exif(img.info,
                                                         software=job.get("software", "MonoDNG"),
                                                         image_desc=os.path.basename(src)),
                                **(job.get("jpg_tone") or {}))
        if fmt == "jpeg":
            return {"src": src, "dst": jpg, "shape": pix.shape,
                    "secs": time.time() - t0, "error": None}
        prev = pipeline.make_preview_jpeg(
            pix, black, white,
            gamma=1.0 if use_curve else 1 / 2.2,
            s_curve=1.0 if use_curve else 1.12)
        dng.write_mono_dng(
            dst, pix, black=black, white=white, preview_jpeg=prev,
            make=img.info.make, model=img.info.model, datetime_str=img.info.datetime,
            software=job.get("software", "MonoDNG"),
            exposure=img.info.exposure_time, f_number=img.info.f_number,
            iso=img.info.iso, focal_length=img.info.focal_length,
            lens_model=img.info.lens_model,
            source_note="CFA-less RAW, no demosaic",
            photometric=34892, rgb=True,
            compress=job.get("compress", True))
        return {"src": src, "dst": dst, "shape": pix.shape,
                "secs": time.time() - t0, "error": None}
    except Exception as exc:                      # 单张失败不影响整批
        return {"src": src, "dst": dst, "shape": None,
                "secs": time.time() - t0,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()}


def run_batch(jobs: list[dict], workers: int | None = None, on_done=None):
    """并行跑一批任务，每完成一个就回调 on_done(result)。返回结果列表。"""
    if not jobs:
        return []
    workers = max(1, min(workers or default_workers(), len(jobs)))
    results = []

    def run_serial(reason: str = ""):
        if reason:
            print(f"（多进程不可用：{reason}，退回串行）")
        for job in jobs:
            res = convert_one(job)
            results.append(res)
            if on_done:
                on_done(res)
        return results

    if workers == 1:
        return run_serial()
    try:
        pool = ProcessPoolExecutor(max_workers=workers)
    except Exception as exc:                       # 受限环境（无命名管道等）
        return run_serial(f"{type(exc).__name__}: {exc}")
    with pool:
        futures = [pool.submit(convert_one, job) for job in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if on_done:
                on_done(res)
    return results
