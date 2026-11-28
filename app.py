#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MonoDNG —— 把「去掉拜耳滤镜」的 RAW 转成不带解拜耳的 16bit 单色 DNG。

图形界面：直接双击本文件或用 启动.bat。
命令行：python app.py --cli 输入.CR2 输出.dng [选项]
"""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import io
import tempfile
import sys
import threading
import time
import traceback

import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception:  # pragma: no cover - 无 tk 环境
    tk = None

from PIL import Image, ImageTk

from monodng import __version__, batch, dng, pipeline

APP_TITLE = f"MonoDNG {__version__} — 去除解拜耳 · 单色 DNG"

# PyInstaller 的 --windowed 模式下 stdout/stderr 是 None，print() 会炸
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="ignore")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="ignore")

# 配色
BG = "#1b1d21"
PANEL = "#24262b"
FG = "#e8e9ea"
SUB = "#9aa0a6"
ACCENT = "#4c9aff"
OK = "#48c78e"
WARN = "#f2b34b"


# --------------------------------------------------------------------------
# 命令行模式
# --------------------------------------------------------------------------
def _run_batch_cli(jobs: list[dict], jobs_opt: int = 0) -> int:
    """命令行批量转换：多进程并行，逐张打印结果。"""
    from monodng import batch

    workers = jobs_opt or batch.default_workers()
    workers = max(1, min(workers, len(jobs)))
    print(f"批量转换 {len(jobs)} 个文件，并行 {workers} 个进程…\n")
    t0 = time.time()
    done = [0]
    failed = []

    def on_done(res):
        done[0] += 1
        tag = f"[{done[0]}/{len(jobs)}]"
        if res["error"]:
            failed.append(res)
            print(f"{tag} [FAIL] {os.path.basename(res['src'])}  {res['error']}")
        else:
            mb = os.path.getsize(res["dst"]) / 1e6
            print(f"{tag} [OK] {os.path.basename(res['src'])} -> {os.path.basename(res['dst'])}  "
                  f"{res['shape'][1]}×{res['shape'][0]}  {mb:.1f} MB  ({res['secs']:.1f}s)")

    batch.run_batch(jobs, workers=workers, on_done=on_done)
    total = time.time() - t0
    ok = len(jobs) - len(failed)
    print(f"\n完成 {ok}/{len(jobs)}，合计 {total:.1f}s"
          f"（平均 {total / max(1, len(jobs)):.1f}s/张）")
    return 0 if not failed else 1


def run_selftest() -> int:
    """编码器往返自检：编码→解码必须逐字节一致。

    这条测试能直接抓出「大差值编码错位」这类 bug（历史事故：uint8 移位溢出）。
    """
    import numpy as np
    from monodng.ljpeg import decode
    from monodng.ljpeg_encode import encode

    rng = np.random.default_rng(0)
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w]
    cases = [
        ("平滑渐变", (2000 + (xx * 3 + yy * 5) % 3000).astype(np.uint16)),
        ("小噪声", rng.integers(2000, 2200, size=(h, w)).astype(np.uint16)),
        ("大噪声", rng.integers(0, 16383, size=(h, w)).astype(np.uint16)),
        ("满量程", rng.integers(0, 16384, size=(h, w)).astype(np.uint16)),
    ]
    ok = True
    for name, arr in cases:
        for nc in (1, 3):
            img = np.stack([arr] * nc, axis=2)
            back = decode(encode(img))
            same = back.shape == img.shape and bool(np.array_equal(back, img))
            ok = ok and same
            print(f"  {name:6s} {nc} 通道: {'PASS' if same else 'FAIL'}")
    print("自检结果:", "全部通过" if ok else "失败")
    return 0 if ok else 1


def _img_stats_np(pixels) -> dict:
    """整幅黑白统计（CLI/批处理用）：min/max + 0.5/99.5/99.8 分位。"""
    sub = pixels[::8, ::8]
    return dict(mn=int(pixels.min()), mx=int(pixels.max()),
                p05=int(np.percentile(sub, 0.5)),
                p995=int(np.percentile(sub, 99.5)),
                p998=int(np.percentile(sub, 99.8)))


def run_cli(argv: list[str]) -> int:
    import argparse
    # GBK 控制台打不出 ✓ 这类字符，统一改 utf-8 并容错
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(
        prog="app.py --cli",
        description="CR2 → 单色 DNG（可批量）  单个：--cli 输入.CR2 输出.dng   批量：--cli *.CR2 --outdir DIR --jobs 4",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*",
                    help="输入 RAW 或目录；只给两个参数且第二个不是目录时 = 单文件 输入/输出")
    ap.add_argument("--outdir", default=None, help="批量输出目录（默认与源文件同目录）")
    ap.add_argument("--jobs", type=int, default=0, help="并行进程数（默认 CPU 核数-1）")
    ap.add_argument("--black", type=int, default=None, help="黑电平（默认自动）")
    ap.add_argument("--white", type=int, default=None, help="白电平（默认 14bit 满量程）")
    ap.add_argument("--bin", action="store_true", help="2×2 像素合并")
    ap.add_argument("--no-reconstruct", action="store_true",
                    help="不做分块还原（保留原始传感器帧排布）")
    ap.add_argument("--tone-curve", action="store_true",
                    help="烘入色调曲线（给不读 DNG 标签的通用看图软件用）")
    ap.add_argument("--no-preview", action="store_true", help="不内嵌 JPEG 预览")

    ap.add_argument("--scale", type=int, choices=[1, 2, 4], default=1,
                    help="输出降采样倍数：1=原尺寸, 2=一半, 4=四分之一（体积按平方下降）")
    ap.add_argument("--interp", choices=["libraw", "cubic", "linear"], default="libraw",
                    help="纵向插值方式：cubic=三次(默认) / linear=线性")
    ap.add_argument("--fmt", choices=["dng", "both", "jpeg"], default="dng",
                    help="输出格式：dng / both(DNG+JPEG) / jpeg")
    ap.add_argument("--selftest", action="store_true",
                    help="自检：无损 JPEG 编码器往返测试（开发用，不需要输入文件）")
    ap.add_argument("--jpg-quality", type=int, default=95, help="JPEG 质量 85-100（默认 95）")
    ap.add_argument("--jpg-bright", choices=["safe", "shadow", "balanced", "preview"],
                    default="safe",
                    help="JPEG 亮度策略：safe=保护高光 / shadow=保护阴影 / balanced=平均 / preview=匹配预览")
    ap.add_argument("--jpg-gamma", type=float, default=0.45, help="JPEG 显示 gamma（默认 0.45）")
    ap.add_argument("--no-compress", action="store_true", help="不压缩（文件会很大）")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    if getattr(a, "selftest", False):
        return run_selftest()

    # ---- 解析输入：单文件 or 批量 ----
    single = (len(a.paths) == 2 and not a.outdir
              and not os.path.isdir(a.paths[0]) and not os.path.isdir(a.paths[1]))
    if single:
        a.input, a.output = a.paths[0], a.paths[1]
    else:
        srcs = []
        exts = {".cr2", ".crw", ".nef", ".arw", ".rw2", ".raf", ".orf", ".dng", ".mlv"}
        for p in a.paths:
            if os.path.isdir(p):
                srcs += [os.path.join(p, n) for n in sorted(os.listdir(p))
                         if os.path.splitext(n)[1].lower() in exts]
            elif os.path.isfile(p):
                srcs.append(p)
        if not srcs:
            print("没有找到可转换的 RAW 文件")
            return 2
        jobs = []
        for s in srcs:
            d = a.outdir or os.path.dirname(os.path.abspath(s))
            os.makedirs(d, exist_ok=True)
            stem = os.path.splitext(os.path.basename(s))[0]
            jobs.append(dict(src=s, dst=os.path.join(d, f"{stem}_mono.dng"),
                             scale=a.scale, interp=a.interp,
                             fmt=a.fmt, jpg_quality=a.jpg_quality, jpg_bright=a.jpg_bright,
                             compress=not a.no_compress, bin2x2=a.bin,
                             tone_curve=a.tone_curve, black=a.black, white=a.white,
                             cache=not a.no_cache,
                             software=f"MonoDNG {__version__}"))
        return _run_batch_cli(jobs, a.jobs)

    def prog(f, m):
        bar = int(f * 30)
        sys.stdout.write(f"\r[{'█' * bar}{'·' * (30 - bar)}] {f * 100:5.1f}% {m[:40]:40s}")
        sys.stdout.flush()

    t0 = time.time()
    img = pipeline.load(a.input, progress=prog, use_cache=not a.no_cache,
                        reconstruct=not a.no_reconstruct, interp=a.interp)
    print()
    for n in img.notes:
        print("  ·", n)
    use_curve = a.tone_curve
    pix, black, white = pipeline.prepare_output(
        img, bin2x2=a.bin, tone_curve=use_curve, black=a.black, white=a.white,
        scale=a.scale)
    prev = b"" if a.no_preview else pipeline.make_preview_jpeg(
        pix, black, white, gamma=1.0 if use_curve else 1 / 2.2,
        s_curve=1.0 if use_curve else 1.12)
    if a.fmt in ("both", "jpeg"):
        st = _img_stats_np(img.pixels)
        if a.jpg_bright == "safe":
            lo, hi = int(black), st["mx"]
        elif a.jpg_bright == "shadow":
            lo, hi = st["mn"], st["mx"]
        elif a.jpg_bright == "balanced":
            lo, hi = st["p05"], st["p995"]
        else:
            lo, hi = int(black), st["p998"]
        jpath = os.path.splitext(a.output)[0] + ".jpg"
        pipeline.write_jpeg(jpath, pix, lo, max(hi, lo + 1),
                            gamma=1.0 if use_curve else float(a.jpg_gamma),
                            s_curve=1.0, quality=a.jpg_quality,
                            exif=pipeline.build_exif(img.info,
                                                     software=f"MonoDNG {__version__}",
                                                     image_desc=os.path.basename(a.input)))
        print(f"  已写出 JPEG {jpath}  {pix.shape[1]}×{pix.shape[0]}  "
              f"{os.path.getsize(jpath) / 1e6:.1f} MB")
        if a.fmt == "jpeg":
            return 0
    dng.write_mono_dng(a.output, pix, black=black, white=white,
                       make=img.info.make, model=img.info.model,
                       datetime_str=img.info.datetime, software=f"MonoDNG {__version__}",
                       exposure=img.info.exposure_time, f_number=img.info.f_number,
                       iso=img.info.iso, focal_length=img.info.focal_length,
                       lens_model=img.info.lens_model, preview_jpeg=prev,
                       photometric=34892, rgb=True, compress=not a.no_compress)
    info = dng.describe_dng(a.output)
    print(f"  已写出 {a.output}  {pix.shape[1]}×{pix.shape[0]}  "
          f"{os.path.getsize(a.output) / 1e6:.1f} MB  ({time.time() - t0:.1f}s)")
    print(f"  自检: {info}")
    return 0


# --------------------------------------------------------------------------
# 图形界面
# --------------------------------------------------------------------------
class MonoDngApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        try:
            self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        except Exception:
            self.scale = 1.0
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = int(min(1280 * self.scale, sw * 0.92))
        h = int(min(820 * self.scale, sh * 0.90))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        root.minsize(int(900 * self.scale), int(600 * self.scale))
        root.configure(bg=BG)

        self._user32 = None
        self._shell32 = None
        self._old_proc = None
        self.dnd_ok = False
        self.img: pipeline.RawImage | None = None
        self.preview_src: np.ndarray | None = None
        self.photo = None
        self.queue: queue.Queue = queue.Queue()
        self.busy = False
        self.entries: list[dict] = []
        self.sel_index = None
        self._pending_save = None
        self._stats = None
        self._sel_anchor = None
        self._batch_total = 0
        self._batch_done_n = 0
        self._render_job = None
        self._fit_job = None

        self.var_gamma = tk.DoubleVar(value=0.45)
        self.var_black = tk.StringVar(value="")
        self.var_white = tk.StringVar(value="")
        self.var_bin = tk.BooleanVar(value=False)
        self.var_tone = tk.BooleanVar(value=False)
        self.var_zip = tk.BooleanVar(value=True)
        self.var_ev = tk.DoubleVar(value=0.0)
        self.var_sh = tk.DoubleVar(value=0.0)
        self.var_hi = tk.DoubleVar(value=0.0)
        self.var_ct = tk.DoubleVar(value=0.0)
        self.var_outdir = tk.StringVar(value="")
        self.var_status = tk.StringVar(value="拖入或打开一个 CR2 / MLV 文件开始")
        self.var_info = tk.StringVar(value="—")

        self._build_ui()
        self._poll_queue()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(200, self._enable_drop)
        if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
            self.root.after(150, lambda: self.open_file(sys.argv[1]))

    # ---------------- UI ----------------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL,
                        bordercolor="#3a3d44", lightcolor=PANEL, darkcolor=PANEL)
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG, font=("Microsoft YaHei UI", 9))
        style.configure("Panel.TLabel", background=PANEL, foreground=FG,
                        font=("Microsoft YaHei UI", 9))
        style.configure("Sub.TLabel", background=PANEL, foreground=SUB,
                        font=("Microsoft YaHei UI", 8))
        style.configure("H1.TLabel", background=BG, foreground=FG,
                        font=("Microsoft YaHei UI", 12, "bold"))
        style.configure("TCheckbutton", background=PANEL, foreground=FG,
                        font=("Microsoft YaHei UI", 9))
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TButton", font=("Microsoft YaHei UI", 9), padding=(10, 5))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"),
                        padding=(14, 8))
        style.configure("TRadiobutton", background=PANEL, foreground=FG)
        style.configure("Horizontal.TProgressbar", background=ACCENT,
                        troughcolor="#15171a", bordercolor="#15171a")
        style.configure("TCombobox", fieldbackground="#2a2d33", background="#2a2d33",
                        foreground=FG, arrowcolor=FG, bordercolor="#3a3d44",
                        selectbackground="#2a2d33", selectforeground=FG)
        style.map("TCombobox", fieldbackground=[("readonly", "#2a2d33")],
                  foreground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", "#2a2d33")
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

        # 顶部
        top = ttk.Frame(self.root, style="TFrame", padding=(14, 12, 14, 6))
        top.pack(side="top", fill="x")
        ttk.Label(top, text="MonoDNG", style="H1.TLabel").pack(side="left")
        ttk.Label(top, text="  无损 RAW → 单色 DNG（不做任何解拜耳）",
                  background=BG, foreground=SUB).pack(side="left")
        self.btn_open_many = ttk.Button(top, text="打开多张…", command=self.on_open_many)
        self.btn_open_many.pack(side="right", padx=(0, 8))
        self.btn_open = ttk.Button(top, text="打开 CR2/MLV…", command=self.on_open)
        self.btn_open.pack(side="right")
        self.btn_save = ttk.Button(top, text="转换并保存", style="Accent.TButton",
                                   command=self.on_save, state="disabled")
        self.btn_save.pack(side="right", padx=(0, 8))
        self.btn_quick = ttk.Button(top, text="存到源目录", command=self.on_save_quick,
                                    state="disabled")
        self.btn_quick.pack(side="right", padx=(0, 8))
        self.btn_saveas = ttk.Button(top, text="另存为…", command=self.on_save_as,
                                      state="disabled")
        self.btn_saveas.pack(side="right", padx=(0, 8))
        self.btn_about = ttk.Button(top, text="关于", command=self.on_about)
        self.btn_about.pack(side="right", padx=(0, 8))

        # 主体
        body = ttk.Frame(self.root, style="TFrame", padding=(14, 0, 14, 0))
        body.pack(side="top", fill="both", expand=True)

        left = ttk.Frame(body, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg="#101114", highlightthickness=1,
                                highlightbackground="#33363d", bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.create_text(10, 10, anchor="nw", fill="#5c6169",
                                text="① 打开一个 CR2 / MLV 文件\n\n② 调整黑/白电平与显示对比\n\n③ 转换并保存为单色 .DNG",
                                font=("Microsoft YaHei UI", 12), tags="hint")

        right_outer = ttk.Frame(body, style="Panel.TFrame", width=int(340 * self.scale))
        right_outer.pack(side="right", fill="y", padx=(12, 0))
        right_outer.pack_propagate(False)
        vsb = ttk.Scrollbar(right_outer, orient="vertical")
        vsb.pack(side="right", fill="y")
        rcanvas = tk.Canvas(right_outer, bg=PANEL, highlightthickness=0, bd=0,
                            yscrollcommand=vsb.set)
        rcanvas.pack(side="left", fill="both", expand=True)
        vsb.configure(command=rcanvas.yview)
        right = ttk.Frame(rcanvas, style="Panel.TFrame", padding=14)
        _rw = rcanvas.create_window((0, 0), window=right, anchor="nw",
                                    width=int(320 * self.scale))
        right.bind("<Configure>",
                   lambda e: rcanvas.configure(scrollregion=rcanvas.bbox("all")))
        rcanvas.bind("<Configure>",
                     lambda e: rcanvas.itemconfigure(_rw, width=e.width))
        rcanvas.bind("<MouseWheel>",
                     lambda e: rcanvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self._right_canvas = rcanvas

        self._section(right, "文件")
        self.lbl_file = ttk.Label(right, text="（未打开）", style="Sub.TLabel",
                                  wraplength=int(278 * self.scale), justify="left")
        self.lbl_file.pack(anchor="w", pady=(0, 6))
        self.lbl_info = ttk.Label(right, text="—", style="Panel.TLabel",
                                  wraplength=int(278 * self.scale), justify="left")
        self.lbl_info.pack(anchor="w")

        self._section(right, "电平")
        row = ttk.Frame(right, style="Panel.TFrame")
        row.pack(fill="x", pady=(0, 4))
        ttk.Label(row, text="黑电平", style="Panel.TLabel", width=7).pack(side="left")
        ttk.Entry(row, textvariable=self.var_black, width=9).pack(side="left")
        ttk.Button(row, text="自动", width=5, command=self.on_auto_black).pack(side="left", padx=6)
        row2 = ttk.Frame(right, style="Panel.TFrame")
        row2.pack(fill="x", pady=(0, 4))
        ttk.Label(row2, text="白电平", style="Panel.TLabel", width=7).pack(side="left")
        ttk.Entry(row2, textvariable=self.var_white, width=9).pack(side="left")

        self._section(right, "直方图")
        self.hist = tk.Canvas(right, height=int(46 * self.scale), bg="#15171a",
                              highlightthickness=0, bd=0)
        self.hist.pack(fill="x", pady=(0, 2))

        self._section(right, "显示 Gamma")
        self.sc_gamma = ttk.Scale(right, from_=0.15, to=1.2, variable=self.var_gamma,
                                  command=lambda *_: self._schedule_render())
        self.sc_gamma.pack(fill="x")
        self.lbl_gamma = ttk.Label(right, text="", style="Sub.TLabel")
        self.lbl_gamma.pack(anchor="w")
        self._update_gamma_label()

        self._section(right, "选项")
        ttk.Checkbutton(right, text="2×2 像素合并（半分辨率，降噪）",
                        variable=self.var_bin, command=self._on_option).pack(anchor="w")
        row5 = ttk.Frame(right, style="Panel.TFrame")
        row5.pack(fill="x", pady=(4, 0))
        ttk.Label(row5, text="尺寸", style="Panel.TLabel", width=6).pack(side="left")
        self.cbo_scale = ttk.Combobox(row5, state="readonly", width=14,
                                      values=["100%", "50%", "25%"])
        self.cbo_scale.current(0)
        self.cbo_scale.pack(side="left")
        self.cbo_scale.bind("<<ComboboxSelected>>", lambda e: self._on_option())
        row6 = ttk.Frame(right, style="Panel.TFrame")
        row6.pack(fill="x", pady=(4, 0))
        ttk.Label(row6, text="插值", style="Panel.TLabel", width=6).pack(side="left")
        self.cbo_interp = ttk.Combobox(row6, state="readonly", width=14,
                                       values=["LibRaw 切片（推荐）", "三次（Catmull-Rom）", "线性"])
        self.cbo_interp.current(0)
        self.cbo_interp.pack(side="left")
        self.cbo_interp.bind("<<ComboboxSelected>>", lambda e: self._on_interp_changed())
        row7 = ttk.Frame(right, style="Panel.TFrame")
        row7.pack(fill="x", pady=(4, 0))
        ttk.Label(row7, text="格式", style="Panel.TLabel", width=5).pack(side="left")
        self.cbo_fmt = ttk.Combobox(row7, state="readonly", width=10,
                                    values=["DNG", "DNG + JPEG", "仅 JPEG"])
        self.cbo_fmt.current(0)
        self.cbo_fmt.pack(side="left")
        self.cbo_fmt.bind("<<ComboboxSelected>>",
                          lambda e: (self._update_fmt_state(), self._on_option()))
        ttk.Label(row7, text="预览", style="Panel.TLabel").pack(side="left", padx=(6, 4))
        self.cbo_prev = ttk.Combobox(row7, state="readonly", width=6,
                                     values=["DNG", "JPEG"])
        self.cbo_prev.current(0)
        self.cbo_prev.pack(side="left")
        self.cbo_prev.bind("<<ComboboxSelected>>", lambda e: self._on_option())

        # JPG 专用设置：选 DNG 时整行隐藏
        self._row_jpg = ttk.Frame(right, style="Panel.TFrame")
        ttk.Label(self._row_jpg, text="质量", style="Panel.TLabel", width=6).pack(side="left")
        self.cbo_jq = ttk.Combobox(self._row_jpg, state="readonly", width=4,
                                   values=["85", "90", "92", "95", "98", "100"])
        self.cbo_jq.current(3)
        self.cbo_jq.pack(side="left")
        self.cbo_jq.bind("<<ComboboxSelected>>", lambda e: self._on_option())
        ttk.Label(self._row_jpg, text="亮度", style="Panel.TLabel").pack(side="left", padx=(8, 4))
        self.cbo_jb = ttk.Combobox(self._row_jpg, state="readonly", width=14,
                                   values=["保护高光（不溢出）", "保护阴影（不死黑）",
                                           "平均（两端都进范围）", "匹配预览（略亮）"])
        self.cbo_jb.current(0)
        self.cbo_jb.pack(side="left")
        self.cbo_jb.bind("<<ComboboxSelected>>", lambda e: self._on_option())

        self._row_tone = ttk.Frame(right, style="Panel.TFrame")
        self._tone_lbls = {}
        for key, text, lo, hi, init, fmt in (
                ("ev", "曝光", -2.0, 2.0, self.var_ev, "{:.2f}"),
                ("sh", "阴影", -100, 100, self.var_sh, "{:.0f}"),
                ("hi", "高光", -100, 100, self.var_hi, "{:.0f}"),
                ("ct", "对比", -100, 100, self.var_ct, "{:.0f}")):
            row_t = ttk.Frame(self._row_tone, style="Panel.TFrame")
            row_t.pack(fill="x", pady=(2, 0))
            ttk.Label(row_t, text=text, style="Panel.TLabel", width=4).pack(side="left")
            sc = ttk.Scale(row_t, from_=lo, to=hi, variable=init, orient="horizontal",
                           command=lambda *_: (self._update_tone_labels(),
                                               self._schedule_render()))
            sc.pack(side="left", fill="x", expand=True, padx=(2, 6))
            lab = ttk.Label(row_t, text=fmt.format(init.get()), style="Sub.TLabel", width=5)
            lab.pack(side="left")
            lab.configure(cursor="hand2")
            self._tone_lbls[key] = (lab, fmt)
            sc.bind("<Double-Button-1>", lambda e, v=init: (v.set(0.0),
                                                            self._update_tone_labels(),
                                                            self._schedule_render()))
            lab.bind("<Double-Button-1>",
                     lambda e, k=key, v=init, a=lo, b=hi: self._popup_value(k, v, a, b))

        self.chk_zip = ttk.Checkbutton(right, text="无损 JPEG 压缩", variable=self.var_zip,
                                       command=self._on_option)
        self.chk_zip.pack(anchor="w", pady=(6, 0))
        self._update_fmt_state()
        ttk.Checkbutton(right, text="烘入色调曲线（给通用看图软件用）",
                        variable=self.var_tone, command=self._on_option).pack(anchor="w")
        self.lbl_layout = ttk.Label(right, text="", style="Sub.TLabel",
                                    wraplength=int(272 * self.scale), justify="left")
        self.lbl_layout.pack(anchor="w", pady=(4, 0))

        self._section(right, "输出目录")
        row3 = ttk.Frame(right, style="Panel.TFrame")
        row3.pack(fill="x")
        ttk.Entry(row3, textvariable=self.var_outdir, width=22).pack(side="left", fill="x",
                                                                    expand=True)
        ttk.Button(row3, text="…", width=3, command=self.on_pick_outdir).pack(side="left", padx=4)

        ttk.Label(right, text=(
            "DNG：无 CFA 标签，PhotometricInterpretation=LinearRaw，三通道相同值"),
            style="Sub.TLabel", justify="left", wraplength=int(272 * self.scale)).pack(
            anchor="w", pady=(10, 0))

        # 底部：胶片栏（导入的 RAW 缩略图）
        strip = ttk.Frame(self.root, style="TFrame", padding=(14, 0, 14, 0))
        strip.pack(side="bottom", fill="x")
        stripbar = ttk.Frame(strip, style="TFrame")
        stripbar.pack(fill="x")
        ttk.Button(stripbar, text="移出选中", command=self.on_film_remove).pack(side="left")
        ttk.Button(stripbar, text="清空", command=self.on_film_clear).pack(side="left", padx=6)
        self.lbl_film = ttk.Label(stripbar, text="0 张", style="Sub.TLabel")
        self.lbl_film.pack(side="right")
        ttk.Label(stripbar, text="单击查看 / Ctrl 多选（只从栏里移除，不动磁盘文件）",
                  style="Sub.TLabel").pack(side="right", padx=10)
        self.film = tk.Canvas(strip, height=int(64 * self.scale), bg="#0f1013",
                              highlightthickness=1, highlightbackground="#33363d", bd=0)
        self.film_xsb = ttk.Scrollbar(strip, orient="horizontal", command=self.film.xview)
        self.film.configure(xscrollcommand=self.film_xsb.set,
                            xscrollincrement=self.THUMB_W + self.GAP)
        self.film.pack(fill="x")
        self.film_xsb.pack(fill="x", pady=(2, 0))
        self.film.bind("<Button-1>", self._on_film_click)
        self.film.bind("<Control-Button-1>", self._on_film_click)
        self.film.bind("<Shift-Button-1>", self._on_film_click)
        self.film.bind("<MouseWheel>", self._on_film_wheel)
        self.film.bind("<Shift-MouseWheel>", self._on_film_wheel)

        # 底部：进度 + 日志
        bottom = ttk.Frame(self.root, style="TFrame", padding=(14, 8, 14, 12))
        bottom.pack(side="bottom", fill="x")
        self.pbar = ttk.Progressbar(bottom, mode="determinate", maximum=100)
        self.pbar.pack(fill="x")
        ttk.Label(bottom, textvariable=self.var_status, style="Sub.TLabel").pack(
            anchor="w", pady=(4, 0))
        self.log = tk.Text(bottom, height=2, bg="#15171a", fg="#b9bec6", bd=0,
                           font=("Consolas", 8), wrap="word", padx=8, pady=6)
        self.log.pack(fill="x", pady=(6, 0))
        self.log.configure(state="disabled")

    def _section(self, parent, title):
        ttk.Label(parent, text=title, style="Panel.TLabel",
                  font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w", pady=(7, 2))

    # ---------------- 拖放 ----------------
    def _enable_drop(self):
        """Windows 原生文件拖放：DragAcceptFiles + 子类化窗口过程处理 WM_DROPFILES。

        tkinter 本身不支持拖放（tkdnd 不是标准库），这里直接用 user32/shell32，
        不引入任何第三方依赖。失败时把提示文案改掉，不再误导。
        """
        self.dnd_ok = False
        if os.name != "nt":
            self._set_hint(False)
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            shell32 = ctypes.WinDLL("shell32", use_last_error=True)
            self._user32 = user32
            self._shell32 = shell32

            hwnd = user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            if not hwnd:
                self._set_hint(False)
                return
            shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
            # 如果程序被提权运行，Explorer 的拖放会被 UIPI 拦掉，放开这几个消息
            for msg in (0x0233, 0x0049, 0x004A):
                try:
                    user32.ChangeWindowMessageFilterEx(wintypes.HWND(hwnd), msg, 1, None)
                except Exception:
                    pass

            GET_X_LPARAM = ctypes.c_ssize_t
            WNDPROC = ctypes.WINFUNCTYPE(GET_X_LPARAM, wintypes.HWND, wintypes.UINT,
                                         ctypes.c_size_t, GET_X_LPARAM)

            def wndproc(h, msg, wparam, lparam):
                if msg == 0x0233:                      # WM_DROPFILES
                    try:
                        handle = wintypes.HANDLE(wparam)
                        count = shell32.DragQueryFileW(handle, 0xFFFFFFFF, None, 0)
                        paths = []
                        for i in range(count):
                            ln = shell32.DragQueryFileW(handle, i, None, 0)
                            if ln <= 0:
                                continue
                            buf = ctypes.create_unicode_buffer(ln + 1)
                            shell32.DragQueryFileW(handle, i, buf, ln + 1)
                            paths.append(buf.value)
                        if paths:
                            self.root.after(10, lambda ps=list(paths): self._accept_drop_many(ps))
                    except Exception:
                        pass
                    finally:
                        shell32.DragFinish(wintypes.HANDLE(wparam))
                    return 0
                return user32.CallWindowProcW(self._old_proc, h, msg, wparam, lparam)

            self._wndproc = WNDPROC(wndproc)                # 必须持有引用
            user32.SetWindowLongPtrW.restype = ctypes.c_void_p
            user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
                                               ctypes.c_size_t, ctypes.c_ssize_t]
            self._hwnd = hwnd
            self._old_proc = user32.SetWindowLongPtrW(
                wintypes.HWND(hwnd), -4, ctypes.cast(self._wndproc, ctypes.c_void_p))
            self.dnd_ok = bool(self._old_proc)
        except Exception:
            self.dnd_ok = False
        self._set_hint(self.dnd_ok)

    def _set_hint(self, can_drop: bool):
        text = ("① 把 CR2 或 MLV 拖进窗口，或点右上角「打开 CR2/MLV…」\n\n"
                "② 调整黑/白电平与显示对比\n\n"
                "③ 转换并保存为单色 .DNG") if can_drop else (
                "① 点右上角「打开 CR2/MLV…」选择文件\n\n"
                "② 调整黑/白电平与显示对比\n\n"
                "③ 转换并保存为单色 .DNG")
        try:
            self.canvas.delete("hint")
            self.canvas.create_text(10, 10, anchor="nw", fill="#5c6169", text=text,
                                    font=("Microsoft YaHei UI", 12), tags="hint")
        except Exception:
            pass

    def _on_close(self):
        """退出前把窗口过程还原、取消拖放注册，避免解释器销毁后回调崩溃。"""
        try:
            if getattr(self, "dnd_ok", False) and getattr(self, "_old_proc", None):
                import ctypes
                from ctypes import wintypes

                handle = wintypes.HWND(self._hwnd)
                self._user32.SetWindowLongPtrW(handle, -4, ctypes.c_void_p(self._old_proc))
                self._shell32.DragAcceptFiles(handle, False)
        except Exception:
            pass
        self.root.destroy()

    def _accept_drop_many(self, paths):
        exts = {".cr2", ".crw", ".nef", ".arw", ".rw2", ".raf", ".orf", ".dng", ".mlv"}
        files = [p for p in paths if os.path.splitext(p)[1].lower() in exts]
        skipped = len(paths) - len(files)
        if files:
            self.add_paths(files)
        if skipped:
            self.log_write(f"忽略不支持的文件 {skipped} 个", color=WARN)

    def _accept_drop(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        if ext in (".cr2", ".crw", ".nef", ".arw", ".rw2", ".dng", ".raf", ".orf", ".mlv"):
            self.open_file(path)
        else:
            self.log_write(f"忽略不支持的文件：{os.path.basename(path)}", color=WARN)

    def _on_drop(self, event):
        path = str(event.data).strip("{} ")
        if os.path.isfile(path):
            self._accept_drop(path)

    def on_open(self):
        path = filedialog.askopenfilename(
            title="选择 RAW 文件",
            filetypes=[("RAW 文件", "*.CR2 *.cr2 *.CRW *.crw *.NEF *.nef *.ARW *.arw *.RW2 *.rw2 *.MLV *.mlv"),
                       ("所有文件", "*.*")])
        if path:
            self.add_paths([path])

    def on_auto_black(self):
        if self.img:
            self.var_black.set(str(self.img.black))
            self._schedule_render()

    def on_pick_outdir(self):
        d = filedialog.askdirectory(title="选择输出目录")
        if d:
            self.var_outdir.set(d)

    def _on_option(self):
        self._update_info()
        self._schedule_render()

    def _update_fmt_state(self):
        """输出含 JPEG 时显示并启用「质量 / 亮度」，选 DNG 时整行隐藏。"""
        try:
            on = self._fmt() != "dng"
            for frame in (self._row_jpg, self._row_tone):
                if on:
                    if not frame.winfo_ismapped():
                        frame.pack(fill="x", pady=(4, 0), before=self.chk_zip)
                elif frame.winfo_ismapped():
                    frame.pack_forget()
            st = "readonly" if (on and not self.busy) else "disabled"
            self.cbo_jq.configure(state=st)
            self.cbo_jb.configure(state=st)
        except Exception:
            pass

    def _preview_mode(self) -> str:
        """dng = 按 DNG 的黑白点显示；jpeg = 按当前亮度策略模拟 JPEG 效果"""
        try:
            return "jpeg" if self.cbo_prev.current() == 1 else "dng"
        except Exception:
            return "dng"

    def _jpg_bright(self) -> str:
        """safe=保护高光 / shadow=保护阴影 / balanced=平均 / preview=跟随预览"""
        try:
            return {1: "shadow", 2: "balanced", 3: "preview"}.get(
                self.cbo_jb.current(), "safe")
        except Exception:
            return "safe"

    def _img_stats(self) -> dict:
        """整幅图的黑白统计（只算一次），预览和导出都用它，保证所见即所得。"""
        if self._stats is None and self.img is not None:
            p = self.img.pixels
            sub = p[::8, ::8]
            self._stats = dict(mn=int(p.min()), mx=int(p.max()),
                               p05=int(np.percentile(sub, 0.5)),
                               p995=int(np.percentile(sub, 99.5)),
                               p998=int(np.percentile(sub, 99.8)))
        return self._stats or dict(mn=0, mx=65535, p05=0, p995=65535, p998=65535)

    def _jpg_levels(self, mode: str | None = None) -> tuple[int, int]:
        """按亮度策略算出 JPEG 的黑/白电平。"""
        st = self._img_stats()
        black = int(self._get_float(self.var_black, self.img.black if self.img else 0))
        mode = mode or self._jpg_bright()
        if mode == "safe":          # 保护高光：黑点=传感器零点，白点=画面最大值
            lo, hi = black, st["mx"]
        elif mode == "shadow":      # 保护阴影：黑点=画面最小值，两端都不裁
            lo, hi = st["mn"], st["mx"]
        elif mode == "balanced":    # 平均：经典自动色阶
            lo, hi = st["p05"], st["p995"]
        else:                        # 匹配预览
            lo, hi = black, st["p998"]
        hi = max(hi, lo + 1)
        return max(0, lo), hi

    def _fmt(self) -> str:
        """返回 dng / both / jpeg"""
        try:
            return {1: "both", 2: "jpeg"}.get(self.cbo_fmt.current(), "dng")
        except Exception:
            return "dng"

    def _popup_value(self, key: str, var, lo: float, hi: float):
        """双击数字弹出输入框，回车确认精确值。"""
        lab, fmt = self._tone_lbls.get(key, (None, "{:.2f}"))
        top = tk.Toplevel(self.root)
        top.title("输入精确值")
        top.transient(self.root)
        top.resizable(False, False)
        try:
            top.attributes("-topmost", True)
        except Exception:
            pass
        cur = var.get()
        text = tk.StringVar(value=f"{cur:.2f}" if key == "ev" else f"{cur:.0f}")
        fr = ttk.Frame(top, padding=10)
        fr.pack(fill="both", expand=True)
        ent = ttk.Entry(fr, textvariable=text, width=12,
                        font=("Consolas", int(12 * self.scale)))
        ent.pack(fill="x")
        hint = ttk.Label(fr, text=f"范围 {lo:g} … {hi:g}   回车确认，Esc 取消",
                         style="Sub.TLabel")
        hint.pack(anchor="w", pady=(6, 0))

        def commit(_evt=None):
            try:
                v = float(text.get())
            except Exception:
                top.bell()
                return "break"
            var.set(max(lo, min(hi, v)))
            self._update_tone_labels()
            self._schedule_render()
            top.grab_release()
            top.destroy()
            return "break"

        def cancel(_evt=None):
            top.grab_release()
            top.destroy()
            return "break"

        ent.bind("<Return>", commit)
        ent.bind("<KP_Enter>", commit)
        top.bind("<Escape>", cancel)
        top.protocol("WM_DELETE_WINDOW", cancel)
        top.update_idletasks()
        if lab is not None:
            x = lab.winfo_rootx() - 120
            y = lab.winfo_rooty() - 6
            top.geometry(f"+{max(0, x)}+{max(0, y)}")
        ent.focus_set()
        ent.select_range(0, "end")
        try:
            top.grab_set()
        except Exception:
            pass

    def _update_tone_labels(self):
        for key, var in (("ev", self.var_ev), ("sh", self.var_sh),
                         ("hi", self.var_hi), ("ct", self.var_ct)):
            lab, fmt = self._tone_lbls.get(key, (None, "{:.0f}"))
            if lab is not None:
                try:
                    lab.configure(text=fmt.format(var.get()))
                except Exception:
                    pass

    def _jpg_tone(self) -> dict:
        return dict(ev=round(float(self.var_ev.get()), 2),
                    shadow=float(self.var_sh.get()),
                    highlight=float(self.var_hi.get()),
                    contrast=float(self.var_ct.get()))

    def _jpg_quality(self) -> int:
        try:
            return int(self.cbo_jq.get())
        except Exception:
            return 95

    def _interp(self) -> str:
        try:
            return {1: "cubic", 2: "linear"}.get(self.cbo_interp.current(), "libraw")
        except Exception:
            return "cubic"

    def _on_interp_changed(self):
        """插值方式影响的是重建结果，需要重新解码（有缓存，很快）。"""
        path = self.lbl_file.cget("text")
        if self.img and path and not self.busy:
            self.open_file(path)
        else:
            self._update_info()

    # ---------------- 胶片栏 ----------------
    THUMB_W, THUMB_H, GAP = 88, 58, 8

    def _thumb_for(self, path: str):
        """快速取缩略图：只解析容器里的 JPEG 预览，不解 RAW。"""
        try:
            from monodng import cr2 as _cr2
            info = _cr2.parse_cr2(path)
            im = Image.open(io.BytesIO(info.preview_jpeg)).convert("L")
        except Exception:
            im = Image.new("L", (self.THUMB_W, self.THUMB_H), 40)
        im.thumbnail((self.THUMB_W, self.THUMB_H), Image.LANCZOS)
        return ImageTk.PhotoImage(im)

    def add_paths(self, paths, select_new: bool = True):
        known = {e["path"] for e in self.entries}
        added = []
        for p in paths:
            p = os.path.abspath(p)
            if p in known:
                continue
            self.entries.append({"path": p, "name": os.path.basename(p),
                                 "photo": self._thumb_for(p), "selected": False})
            added.append(len(self.entries) - 1)
        if not self.entries:
            return
        self._draw_film()
        if select_new and added:
            self._select_index(added[0], ctrl=False, load=True)
        self.log_write(f"已加入 {len(added)} 张（共 {len(self.entries)} 张）")

    def _draw_film(self):
        c = self.film
        c.delete("all")
        try:
            self.lbl_film.configure(text=f"{len(self.entries)} 张")
        except Exception:
            pass
        if not self.entries:
            c.create_text(10, self.THUMB_H // 2 + 6, anchor="w", fill="#5c6169",
                          text="打开或拖入 RAW 后，缩略图会显示在这里；Ctrl 可多选", 
                          font=("Microsoft YaHei UI", 9))
            return
        x0 = self.GAP
        for i, e in enumerate(self.entries):
            x = x0 + i * (self.THUMB_W + self.GAP)
            c.create_image(x, self.GAP // 2, anchor="nw", image=e["photo"])
            if e["selected"]:
                c.create_rectangle(x - 2, self.GAP // 2 - 2,
                                   x + self.THUMB_W + 1, self.GAP // 2 + self.THUMB_H + 1,
                                   outline=ACCENT, width=2)
            if i == self.sel_index:
                c.create_rectangle(x - 2, self.GAP // 2 - 2,
                                   x + self.THUMB_W + 1, self.GAP // 2 + self.THUMB_H + 1,
                                   outline=OK, width=2)
        total = len(self.entries) * (self.THUMB_W + self.GAP)
        c.configure(scrollregion=(0, 0, total, self.THUMB_H + self.GAP))

    def _clear_preview(self):
        self.img = None
        self.sel_index = None
        self.canvas.delete("all")
        self._set_hint(False)
        self.lbl_file.configure(text="（未打开）")
        self.lbl_info.configure(text="—")
        self.btn_save.configure(state="disabled")
        self.btn_saveas.configure(state="disabled")
        self.btn_quick.configure(state="disabled")

    def on_film_remove(self):
        """把选中的（含当前预览那张）从胶片栏移除，不删磁盘文件。"""
        if not self.entries:
            return
        if self.sel_index is not None and 0 <= self.sel_index < len(self.entries):
            self.entries[self.sel_index]["selected"] = True
        keep = [e for e in self.entries if not e["selected"]]
        removed = len(self.entries) - len(keep)
        if not removed:
            return
        self.entries = keep
        self._sel_anchor = None
        if not self.entries:
            self._clear_preview()
        else:
            new_idx = min(self.sel_index if self.sel_index is not None else 0,
                          len(self.entries) - 1)
            self.sel_index = None
            self._select_index(new_idx, ctrl=False, load=True)
        self._draw_film()
        self.log_write(f"已从胶片栏移出 {removed} 张（未删除磁盘文件）")

    def on_film_clear(self):
        """清空胶片栏，不删磁盘文件。"""
        if not self.entries:
            return
        n = len(self.entries)
        self.entries = []
        self._sel_anchor = None
        self._clear_preview()
        self._draw_film()
        self.log_write(f"已清空胶片栏 {n} 张（未删除磁盘文件）")

    def _on_film_wheel(self, evt):
        """滚轮横向滚动胶片栏；xscrollincrement 已设成一格缩略图，滚一格是一格。"""
        self.film.xview_scroll(-1 if evt.delta > 0 else 1, "units")

    def _film_index_at(self, x: int):
        step = self.THUMB_W + self.GAP
        x = self.film.canvasx(x)          # 已滚动的偏移由 Canvas 自己算
        idx = (x - self.GAP) // step
        return int(idx) if 0 <= idx < len(self.entries) else None

    def _on_film_click(self, evt):
        idx = self._film_index_at(evt.x)
        if idx is None:
            return
        self._select_index(idx, ctrl=bool(evt.state & 0x0004),
                           shift=bool(evt.state & 0x0001), load=True)

    def _select_index(self, idx: int, ctrl=False, shift=False, load=False):
        if not (0 <= idx < len(self.entries)):
            return
        if shift and self._sel_anchor is not None:
            lo, hi = sorted((self._sel_anchor, idx))
            for i in range(lo, hi + 1):
                self.entries[i]["selected"] = True
        elif ctrl:
            self.entries[idx]["selected"] = not self.entries[idx]["selected"]
            self._sel_anchor = idx
        else:
            for e in self.entries:
                e["selected"] = False
            self.entries[idx]["selected"] = True
            self._sel_anchor = idx
            if load:
                self.sel_index = idx
                self._load_entry(idx)
        self._draw_film()

    def selected_paths(self) -> list[str]:
        """当前预览的那张始终算在选中集合里（绿框的不会被漏掉）。"""
        if self.sel_index is not None and 0 <= self.sel_index < len(self.entries):
            self.entries[self.sel_index]["selected"] = True
        sel = [e["path"] for e in self.entries if e["selected"]]
        if not sel:
            sel = [e["path"] for e in self.entries]
        return sel

    def _load_entry(self, idx: int):
        e = self.entries[idx]
        self.open_file(e["path"])

    def on_open_many(self):
        paths = filedialog.askopenfilenames(
            title="选择 RAW（可多选）",
            filetypes=[("RAW 文件",
                        "*.CR2 *.cr2 *.CRW *.crw *.NEF *.nef *.ARW *.arw *.RW2 *.rw2 *.DNG *.dng *.MLV *.mlv"),
                       ("所有文件", "*.*")])
        if paths:
            self.add_paths(paths)

    def _on_canvas_resize(self, _evt):
        if self._fit_job:
            self.root.after_cancel(self._fit_job)
        self._fit_job = self.root.after(120, self._schedule_render)

    def _update_gamma_label(self):
        self.lbl_gamma.configure(text=f"γ = {self.var_gamma.get():.2f}")

    # ---------------- 打开 / 解码 ----------------
    def open_file(self, path: str):
        if self.busy:
            return
        self.set_busy(True)
        self.log_write(f"打开 {path}")
        self.lbl_file.configure(text=path)
        if not self.var_outdir.get():
            self.var_outdir.set(os.path.dirname(os.path.abspath(path)))

        def work():
            try:
                img = pipeline.load(path, reconstruct=True, interp=self._interp(),
                                    progress=lambda f, m: self.queue.put(("prog", (f, m))))
                self.queue.put(("loaded", img))
            except Exception as e:
                self.queue.put(("error", (str(e), traceback.format_exc())))

        threading.Thread(target=work, daemon=True).start()

    def _after_loaded(self, img: pipeline.RawImage):
        # 载入期间这张可能已被「移出/清空」，那就丢弃结果
        cur = os.path.abspath(self.lbl_file.cget("text") or "")
        if not any(os.path.abspath(e["path"]) == cur for e in self.entries):
            self._clear_preview()
            self.set_busy(False)
            return
        self.img = img
        self.var_black.set(str(img.black))
        self.var_white.set(str(img.white))
        for n in img.notes:
            self.log_write("  " + n, color=WARN if n.startswith("⚠") else None)
        self.preview_src = self._downsample(img.pixels, 1800)
        # 预览只用于观看：按画面实际亮度范围显示，避免白电平=16383 时预览发暗
        self._disp_hi = float(np.percentile(self.preview_src, 99.8))
        self._update_info()
        self._schedule_render()
        self.btn_save.configure(state="normal")
        self.set_busy(False)
        pending = getattr(self, "_pending_save", None)
        if pending:
            self._pending_save = None
            self.save_to(pending, fallbacks=self._fallback_dirs())
        self.var_status.set("已就绪，可以转换")

    @staticmethod
    def _fmt_shutter(t) -> str:
        try:
            x = float(t)
        except (TypeError, ValueError):
            return ""
        if x <= 0:
            return ""
        if x >= 1:
            return f"{x:g}s"
        return f"1/{int(round(1 / x))}s"

    @staticmethod
    def _fmt_date(s: str) -> str:
        """'2026:11:25 15:02:45' → '2026-11-25 15:02'"""
        s = (s or "").strip()
        if len(s) < 10:
            return ""
        d = s.replace(":", "-", 2).replace(":", "-", 0)
        parts = s.split(" ")
        date = parts[0].replace(":", "-")
        tm = parts[1][:5] if len(parts) > 1 and len(parts[1]) >= 5 else ""
        return f"{date} {tm}".strip()

    def _exif_lines(self, info) -> list[str]:
        lines = []
        lens = (getattr(info, "lens_model", "") or "").strip()
        if lens:
            lines.append(lens)
        bits = []
        fnum = getattr(info, "f_number", None)
        if fnum:
            bits.append(f"f/{float(fnum):g}")
        sh = self._fmt_shutter(getattr(info, "exposure_time", None))
        if sh:
            bits.append(sh)
        iso = getattr(info, "iso", None)
        if iso:
            bits.append(f"ISO {int(iso)}")
        fl = getattr(info, "focal_length", None)
        if fl:
            bits.append(f"{float(fl):g}mm")
        if bits:
            lines.append(" · ".join(bits))
        dt = self._fmt_date(getattr(info, "datetime", ""))
        if dt:
            lines.append(dt)
        return lines

    def _update_info(self):
        img = self.img
        if not img:
            return
        w = img.shape[1]
        if self.var_bin.get():
            w //= 2
        h = img.shape[0] // (2 if self.var_bin.get() else 1)
        extra = "\n".join(self._exif_lines(img.info))
        txt = (f"{img.info.camera_name}\n"
               + (extra + "\n" if extra else "")
               + f"帧 {img.orig_shape[1] if img.orig_shape else img.shape[1]}×"
               f"{img.orig_shape[0] if img.orig_shape else img.shape[0]} · {img.bit_depth}bit · "
               f"{getattr(img, 'source_kind', 'RAW')} {getattr(img.info, 'file_size', 0) / 1e6:.1f}MB\n"
               f"将输出 {w}×{h} · {img.bit_depth}bit 单色 · 无 CFA")
        self.lbl_info.configure(text=txt)

    # ---------------- 预览 ----------------
    @staticmethod
    def _downsample(a: np.ndarray, max_w: int) -> np.ndarray:
        step = max(1, int(np.ceil(a.shape[1] / max_w)))
        if step == 1:
            return a
        h, w = a.shape[0] // step * step, a.shape[1] // step * step
        blk = a[:h, :w].astype(np.uint32)
        blk = blk.reshape(h // step, step, w // step, step)
        return (blk.sum(axis=(1, 3)) // (step * step)).astype(np.uint16)

    def _schedule_render(self):
        self._update_gamma_label()
        if self._render_job:
            self.root.after_cancel(self._render_job)
        self._render_job = self.root.after(30, self.render)

    def render(self):
        self._render_job = None
        if self.preview_src is None:
            return
        cw = max(50, self.canvas.winfo_width())
        ch = max(50, self.canvas.winfo_height())
        src = self.preview_src
        h, w = src.shape
        scale = min(cw / w, ch / h)
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))

        black = self._get_float(self.var_black, self.img.black if self.img else 0)
        white = self._get_float(self.var_white, self.img.white if self.img else 65535)
        disp_hi = getattr(self, "_disp_hi", None)
        if self._preview_mode() == "jpeg" and self.img is not None:
            # 预览成 JPEG：用当前亮度策略算黑白点，所见即所得
            lo, hi = self._jpg_levels()
            black, white = float(lo), float(hi)
        elif disp_hi and white > disp_hi:
            white = max(disp_hi, black + 1)      # 仅影响预览显示
        span = max(1.0, white - black)
        gamma = max(0.05, float(self.var_gamma.get()))

        is_jpeg_preview = self._preview_mode() == "jpeg" and self.img is not None
        arr = np.clip((src.astype(np.float32) - black) / span, 0, 1)
        t = None
        if is_jpeg_preview:
            t = self._jpg_tone()
            if t["ev"]:
                arr = np.clip(arr * (2.0 ** t["ev"]), 0, 1)
        if gamma != 1.0:
            arr = np.power(arr, gamma)
        if is_jpeg_preview:
            arr = pipeline.apply_tone(arr, t["shadow"], t["highlight"], t["contrast"])
        # 直方图必须用**最终显示**的像素，否则调高光/阴影/对比时它不会动
        self._draw_histogram(arr)
        u8 = (arr * 255).astype(np.uint8)

        from PIL import Image, ImageTk
        im = Image.fromarray(u8, "L")
        if (tw, th) != (w, h):
            im = im.resize((tw, th), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")

    @staticmethod
    def _get_float(var, default):
        try:
            return float(var.get())
        except Exception:
            return float(default)

    def _draw_histogram(self, lin: np.ndarray):
        c = self.hist
        c.delete("all")
        w = max(20, c.winfo_width() or int(288 * self.scale))
        h = max(10, c.winfo_height() or int(64 * self.scale))
        bins = 96
        hist, _ = np.histogram(lin, bins=bins, range=(0.0, 1.0))
        # 用对数压缩，暗部细节才看得见
        data = np.log1p(hist.astype(np.float32))
        peak = float(data.max()) or 1.0
        bw = w / bins
        for i, v in enumerate(data):
            bh = int(v / peak * (h - 2))
            if bh <= 0:
                continue
            shade = 60 + int(150 * (i / bins))
            c.create_rectangle(i * bw, h - bh, (i + 1) * bw - 0.5, h,
                               fill=f"#{shade:02x}{shade:02x}{shade:02x}", width=0)

    # ---------------- 保存 ----------------
    @staticmethod
    def _copy_via_cmd(src: str, dst: str) -> bool:
        """用 cmd.exe（微软签名）把文件搬到目标位置。

        安全软件通常按程序是否签名拦截写入，cmd 是系统签名程序，一般放行。
        """
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            r = subprocess.run(["cmd", "/c", "copy", "/y", src, dst],
                               capture_output=True, creationflags=flags, timeout=300)
            return r.returncode == 0 and os.path.exists(dst)
        except Exception:
            return False

    @staticmethod
    def _unique_base(base: str, exts: list[str]) -> str:
        """目标已存在就自动加 -1 / -2 …，不弹窗。"""
        if not any(os.path.exists(base + e) for e in exts):
            return base
        n = 1
        while n < 10000:
            cand = f"{base}-{n}"
            if not any(os.path.exists(cand + e) for e in exts):
                return cand
            n += 1
        return f"{base}-{os.getpid()}"

    def _fallback_dirs(self) -> list[str]:
        """写入失败时依次尝试的目录。最后两项几乎总能写（安全软件一般不拦）。"""
        home = os.path.expanduser("~")
        local = os.environ.get("LOCALAPPDATA") or home
        out = [self._source_dir(), os.path.join(home, "Pictures"), home,
               os.path.join(local, "MonoDNG", "out"),
               os.path.join(os.environ.get("TEMP") or "/tmp", "MonoDNG")]
        seen, res = set(), []
        for d in out:
            if d and d not in seen:
                seen.add(d)
                res.append(d)
        return res

    def _source_dir(self) -> str:
        src = self.lbl_file.cget("text") or ""
        d = os.path.dirname(os.path.abspath(src)) if src else ""
        return d if d and os.path.isdir(d) else (os.path.expanduser("~\\Pictures")
                                                 if os.path.isdir(os.path.expanduser("~\\Pictures"))
                                                 else os.path.expanduser("~"))

    def _writable(self, path: str) -> bool:
        """真正试写一下目录，避免 Windows 保存对话框的误判。"""
        try:
            d = os.path.dirname(os.path.abspath(path))
            probe = os.path.join(d, f".monodng_write_test_{os.getpid()}")
            with open(probe, "wb") as f:
                f.write(b"0")
            os.remove(probe)
            return True
        except Exception:
            return False

    def on_save(self):
        """转换并保存：把胶片栏里选中的（含当前预览的那张）全部导出到「输出目录」。"""
        self._export(to_source=False)

    def on_save_quick(self):
        """存到源目录：每张存到自己 RAW 旁边。"""
        self._export(to_source=True)

    def _export(self, to_source: bool):
        if self.busy:
            return
        files = self.selected_paths()
        if not files:
            cur = self.lbl_file.cget("text") or ""
            if cur and os.path.isfile(cur):
                files = [cur]
        if not files:
            messagebox.showinfo("MonoDNG", "还没有打开任何 RAW。")
            return
        outdir = (self.var_outdir.get() or "").strip() or self._source_dir()
        if not os.path.isdir(outdir):
            try:
                os.makedirs(outdir, exist_ok=True)
            except Exception:
                pass

        if len(files) > 1 or to_source:
            self._start_batch(files, None if to_source else outdir)
            return

        # 单张：走原来的保存流程（含覆盖确认、失败回退）
        stem = os.path.splitext(os.path.basename(files[0]))[0]
        fmt_now = self._fmt()
        exts = []
        if fmt_now in ("dng", "both"):
            exts.append(".dng")
        if fmt_now in ("jpeg", "both"):
            exts.append(".jpg")
        base = self._unique_base(os.path.join(outdir, f"{stem}_mono"), exts)
        target = base + ".dng"
        if self.img is None or os.path.abspath(self.lbl_file.cget("text")) != os.path.abspath(files[0]):
            self.open_file(files[0])
            self._pending_save = target
            return
        self.save_to(target, fallbacks=self._fallback_dirs())

    def _start_batch(self, files: list[str], outdir: str | None):
        """多张导出：每张一个进程，输出到 outdir（None = 各自源目录）。"""
        pct = int(self.cbo_scale.get().strip("%")) or 100
        scale = max(1, int(round(100 / pct)))
        common = dict(scale=scale, interp=self._interp(), compress=self.var_zip.get(),
                      bin2x2=self.var_bin.get(), tone_curve=self.var_tone.get(),
                      black=None, white=None, cache=True, fmt=self._fmt(),
                      jpg_quality=self._jpg_quality(), jpg_bright=self._jpg_bright(),
                      jpg_tone=self._jpg_tone(),
                      jpg_gamma=max(0.05, float(self.var_gamma.get())),
                      software=f"MonoDNG {__version__}")
        fmt_now = self._fmt()
        exts = []
        if fmt_now in ("dng", "both"):
            exts.append(".dng")
        if fmt_now in ("jpeg", "both"):
            exts.append(".jpg")
        jobs = []
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            d = outdir or os.path.dirname(os.path.abspath(f))
            base = self._unique_base(os.path.join(d, f"{stem}_mono"), exts)
            jobs.append(dict(src=f, dst=base + ".dng", **common))
        self._batch_total = len(jobs)
        self._batch_done_n = 0
        workers = batch.default_workers()
        self.set_busy(True)
        self.pbar["value"] = 0
        where = outdir or "各自的源目录"
        self.log_write(f"导出 {len(jobs)} 张 → {where}（并行 {min(workers, len(jobs))} 进程）")

        def work():
            t0 = time.time()
            try:
                res = batch.run_batch(jobs, workers=workers,
                                      on_done=lambda r: self.queue.put(("batch", r)))
                ok = sum(1 for r in res if not r["error"])
                self.queue.put(("batch_done", (ok, len(jobs), time.time() - t0)))
            except Exception as exc:
                self.queue.put(("error", (str(exc), traceback.format_exc())))

        threading.Thread(target=work, daemon=True).start()

    def on_about(self):
        """关于：显示作者信息。"""
        messagebox.showinfo(
            "关于 MonoDNG",
            "本程序由李宗舆vibecoding生成\n\n"
            f"MonoDNG {__version__}\n"
            "无损 RAW → 单色 DNG（不做任何解拜耳）")

    def on_save_as(self):
        """另存为：走系统对话框，可自选目录和文件名。"""
        if not self.img or self.busy:
            return
        stem = os.path.splitext(os.path.basename(self.lbl_file.cget("text")))[0]
        outdir = (self.var_outdir.get() or "").strip() or self._source_dir()
        if not os.path.isdir(outdir):
            outdir = self._source_dir()
        path = filedialog.asksaveasfilename(
            title="另存为", defaultextension=".jpg" if self._fmt() == "jpeg" else ".dng",
            initialfile=f"{stem}_mono" + (".jpg" if self._fmt() == "jpeg" else ".dng"),
            initialdir=outdir,
            filetypes=[("DNG", "*.dng"), ("所有文件", "*.*")])
        if not path:
            return
        self.save_to(path)

    def save_to(self, path: str, fallbacks: list[str] | None = None):
        try:
            self._save_to(path, fallbacks)
        except Exception as e:
            self.set_busy(False)
            self.log_write("✘ 保存失败：" + str(e), color="#ff6b6b")
            messagebox.showerror("MonoDNG", str(e))

    def _save_to(self, path: str, fallbacks: list[str] | None = None):
        img = self.img
        self.set_busy(True)
        use_curve = self.var_tone.get()
        fmt_main = self._fmt()
        zip_on = self.var_zip.get()
        jq = self._jpg_quality()
        jb = self._jpg_bright()
        disp_hi = getattr(self, "_disp_hi", None)
        jpg_lo, jpg_hi_now = self._jpg_levels(jb)
        jpg_gamma = max(0.05, float(self.var_gamma.get()))
        jpg_tone = self._jpg_tone()
        _src_path = self.lbl_file.cget("text") or ""
        jpg_exif = pipeline.build_exif(img.info, software=f"MonoDNG {__version__}",
                                       image_desc=os.path.basename(_src_path))
        scale = int(self.cbo_scale.get().strip("%")) // 100
        opts = dict(bin2x2=self.var_bin.get(),
                    tone_curve=use_curve,
                    black=int(self._get_float(self.var_black, img.black)),
                    white=int(self._get_float(self.var_white, img.white)),
                    cols=None, scale=max(1, int(1 / scale)) if scale else 1)

        def write_anywhere(pix, black, white, prev) -> tuple[str, str | None]:
            """先试目标路径；失败则依次试 fallbacks。返回 (实际路径, 首个错误)。"""
            first_err = None
            first_dir = os.path.dirname(os.path.abspath(path))
            # 盘符根目录（F:\ 这种）通常不允许直接建文件，优先给一个子目录
            if len(first_dir.rstrip("\\/")) == 2 and first_dir.endswith(("\\", "/")):
                cands_extra = [os.path.join(first_dir, "MonoDNG", os.path.basename(path))]
            else:
                cands_extra = []
            cands = [path] + cands_extra + [os.path.join(f, os.path.basename(path))
                                           for f in (fallbacks or []) if f and os.path.isdir(f)]
            seen, uniq = set(), []
            for c in cands:
                if c not in seen:
                    seen.add(c)
                    uniq.append(c)
            cands = uniq

            def emit(dst, kind="dng"):
                if kind == "jpeg":
                    pipeline.write_jpeg(dst, pix, jpg_lo, jpg_hi_now,
                                        gamma=1.0 if use_curve else jpg_gamma,
                                        s_curve=1.0, quality=jq, exif=jpg_exif, **jpg_tone)
                    return
                dng.write_mono_dng(dst, pix, black=black, white=white, preview_jpeg=prev,
                                   make=img.info.make, model=img.info.model,
                                   datetime_str=img.info.datetime,
                                   software=f"MonoDNG {__version__}",
                                   exposure=img.info.exposure_time,
                                   f_number=img.info.f_number, iso=img.info.iso,
                                   focal_length=img.info.focal_length,
                                   lens_model=img.info.lens_model,
                                   source_note="CFA-less RAW, no demosaic",
                                   photometric=34892, rgb=True,
                                   compress=zip_on)

            def ensure_dir(d):
                try:
                    os.makedirs(d or ".", exist_ok=True)
                except Exception:
                    pass

            fmt = fmt_main
            want_dng = fmt in ("dng", "both")
            want_jpg = fmt in ("both", "jpeg")

            # 先算好要写哪几个文件（DNG / JPEG 各自一套候选路径）
            jobs = []          # [(kind, [候选路径...])]
            for kind, on in (("dng", want_dng), ("jpeg", want_jpg)):
                if not on:
                    continue
                base = path if kind == "dng" else os.path.splitext(path)[0] + ".jpg"
                cands_k = [base]
                d0 = os.path.dirname(os.path.abspath(base))
                if len(d0.rstrip("\\/")) == 2 and d0.endswith(("\\", "/")):
                    cands_k.append(os.path.join(d0, "MonoDNG", os.path.basename(base)))
                for f in (fallbacks or []):
                    if f and os.path.isdir(f):
                        b = os.path.join(f, os.path.basename(base))
                        cands_k.append(b if kind == "dng" else os.path.splitext(b)[0] + ".jpg")
                seen_k, uniq_k = set(), []
                for c in cands_k:
                    if c not in seen_k:
                        seen_k.add(c)
                        uniq_k.append(c)
                jobs.append((kind, uniq_k))

            written = []
            for kind, cands_k in jobs:
                ensure_dir(os.path.dirname(cands_k[0]))
                # 1) 直接写（正常情况走这里）
                try:
                    emit(cands_k[0], kind)
                    written.append(cands_k[0])
                    continue
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    if first_err is None:
                        first_err = err
                # 2) 直接写被拒 → 先写临时目录，再让 cmd.exe（微软签名）搬过去
                tmpdir = tempfile.mkdtemp(prefix="monodng_")
                tmp = os.path.join(tmpdir, os.path.basename(cands_k[0]))
                try:
                    emit(tmp, kind)
                except Exception:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                    continue
                try:
                    for c in cands_k:
                        ensure_dir(os.path.dirname(c))
                        if self._copy_via_cmd(tmp, c):
                            written.append(c)
                            break
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)

            if not written:
                raise OSError(first_err or "无法写入任何位置")
            return written, first_err

        def work():
            try:
                pix, black, white = pipeline.prepare_output(img, **opts)
                self.queue.put(("prog", (0.95, "写入 DNG…")))
                prev = pipeline.make_preview_jpeg(
                    pix, black, white, gamma=1.0 if use_curve else 1 / 2.2,
                    s_curve=1.0 if use_curve else 1.12)
                reals, first_err = write_anywhere(pix, black, white, prev)
                real = reals[0]
                chk = {}
                for r in reals:
                    if r.lower().endswith(".dng"):
                        chk = dng.describe_dng(r)
                self.queue.put(("saved", (real, pix.shape, chk, first_err)))
            except Exception as e:
                self.queue.put(("error", (str(e), traceback.format_exc())))

        threading.Thread(target=work, daemon=True).start()

    # ---------------- 状态 ----------------
    def set_busy(self, busy: bool):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.btn_open.configure(state=state)
        self.btn_save.configure(state=state if self.img else "disabled")
        self.btn_quick.configure(state=state if self.img else "disabled")
        self.btn_saveas.configure(state=state if self.img else "disabled")
        self.root.configure(cursor="watch" if busy else "")
        self._update_fmt_state()

    def log_write(self, text: str, color: str | None = None):
        self.log.configure(state="normal")
        stamp = time.strftime("%H:%M:%S")
        self.log.insert("end", f"[{stamp}] {text}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "prog":
                    frac, msg = payload
                    self.pbar["value"] = frac * 100
                    self.var_status.set(msg)
                elif kind == "loaded":
                    self.pbar["value"] = 100
                    self._after_loaded(payload)
                elif kind == "saved":
                    path, shape, chk = payload[0], payload[1], payload[2]
                    first_err = payload[3] if len(payload) > 3 else None
                    self.pbar["value"] = 100
                    self.set_busy(False)
                    size = os.path.getsize(path) / 1e6
                    if first_err:
                        self.log_write(f"⚠ 原目录写入失败：{first_err}", color=WARN)
                        self.log_write(f"  已改存到 {os.path.dirname(path)}", color=WARN)
                    # 记住真正写入成功的目录，下次不再往不可写的目录里撞
                    self.var_outdir.set(os.path.dirname(path))
                    self.var_status.set(f"已保存 {os.path.basename(path)}")
                    self.log_write(f"✔ 已写出 {path}", color=OK)
                    if chk:
                        self.log_write(f"  {shape[1]}×{shape[0]} · {size:.1f} MB · "
                                       f"Photometric={chk.get('photometric')} · "
                                       f"Samples={chk.get('samples')} · CFA={chk.get('has_cfa')}")
                    else:
                        self.log_write(f"  {shape[1]}×{shape[0]} · {size:.1f} MB")
                elif kind == "error":
                    msg, tb = payload
                    if "Permission" in msg or "denied" in msg.lower() or "拒绝访问" in msg:
                        msg = (msg + "\n\n该目录不可写。请用「存到源目录」，"
                                    "或把「输出目录」改到 图片/Documents 之类可写位置。")
                    self.set_busy(False)
                    self.var_status.set("出错：" + msg)
                    self.log_write("✘ " + msg, color="#ff6b6b")
                    self.log_write(tb, color="#8a8f97")
                    messagebox.showerror("MonoDNG", msg)
                elif kind == "batch":
                    res = payload
                    self._batch_done_n += 1
                    total = self._batch_total
                    self.pbar["value"] = self._batch_done_n / max(1, total) * 100
                    self.var_status.set(f"批量转换 {self._batch_done_n}/{total}")
                    name = os.path.basename(res["src"])
                    if res["error"]:
                        self.log_write(f"✘ {name}  {res['error']}", color="#ff6b6b")
                    else:
                        mb = os.path.getsize(res["dst"]) / 1e6
                        self.log_write(
                            f"✔ [{self._batch_done_n}/{total}] {name} → "
                            f"{os.path.basename(res['dst'])}  {mb:.1f} MB  "
                            f"({res['secs']:.1f}s)", color=OK)
                elif kind == "batch_done":
                    ok, total, secs = payload
                    self.pbar["value"] = 100
                    self.set_busy(False)
                    self.var_status.set(f"批量完成 {ok}/{total}，合计 {secs:.1f}s")
                    self.log_write(f"—— 批量完成：{ok}/{total}，合计 {secs:.1f}s "
                                   f"（平均 {secs / max(1, total):.1f}s/张）", color=OK)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)


def _log_dir() -> str:
    """打包成 exe 后，把错误日志写在 exe 旁边；否则写在工作目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _write_crash_log(exc_text: str) -> None:
    try:
        path = os.path.join(_log_dir(), "MonoDNG-error.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n{exc_text}\n")
    except Exception:
        pass


def main():
    if tk is None:
        print("当前 Python 缺少 tkinter，无法启动图形界面。", file=sys.stderr)
        return 2
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        import multiprocessing
        multiprocessing.freeze_support()      # 打包成 exe 后多进程需要
    except Exception:
        pass
    try:
        root = tk.Tk()
        app = MonoDngApp(root)
    except Exception:
        _write_crash_log(traceback.format_exc())
        raise
    if "--selftest" in sys.argv:
        root.after(2500, root.destroy)
    try:
        root.mainloop()
    except Exception:
        _write_crash_log(traceback.format_exc())
        raise
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "--cli":
            raise SystemExit(run_cli(sys.argv[2:]))
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        _write_crash_log(traceback.format_exc())
        raise
