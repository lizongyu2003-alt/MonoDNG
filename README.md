# MonoDNG

把**拆掉拜耳滤镜**的相机拍出来的 RAW，转成**不带任何解拜耳算法**的 16bit 单色 DNG。

```
CR2  ──►  无损 JPEG 解码  ──►  单色像素阵  ──►  Monochrome DNG
        （不做插值、不做色彩矩阵）      （SamplesPerPixel=1，无 CFA）
```

---

## 一、先说清楚"去除解拜耳"到底在做什么

RAW 文件里**从来没有**做过解拜耳——解拜耳是把马赛克数据变成彩色图像的那一步插值，
它发生在软件里（相机生成 JPEG 时、Lightroom 打开时）。所以"去掉解拜耳"不是去改一段算法，
而是**不让下游软件再对这帧数据做彩色插值**：

| | 普通彩色 RAW | 本工具输出 |
|---|---|---|
| 每个像素 | 只有一个颜色分量（R/G/B 之一） | 一个完整的亮度值 |
| 元数据 | `CFARepeatPatternDim` = 2×2，`CFAPattern` | **没有 CFA 标签** |
| 色彩 | 需要解拜耳 + 色彩矩阵 | 不需要 |
| 打开时的处理 | 插值出 3 个通道 | 直接当灰度图，零插值 |

关键就在最后那张表的第二行和第四行：只要 DNG 里**不写 CFA 图案**，并且声明
`PhotometricInterpretation = 1 (BlackIsZero)`、`SamplesPerPixel = 1`，
任何 RAW 软件都会把它当成一帧单色图像，**不再有任何解拜耳**。

这带来两个实际好处：

1. **不会再有假彩色** —— 拆掉滤镜后 2×2 里的四个像素其实测的是同一个亮度，
   可解拜耳仍然会把它们当成 R、G、G、B 去插值，在高频细节上留下彩色镶边和摩尔纹。
2. **分辨率不被浪费** —— 解拜耳会拿掉 3/4 的信息；当成单色帧处理，18MP 就是实打实的 18MP。

---

## 二、怎么用

![界面](screenshot.png)

### 图形界面

双击 `启动.bat`（或直接 `python app.py`）。

1. **打开 CR2…** —— 也可以直接把文件**拖进窗口**（Windows 原生拖放，不依赖 tkdnd）
2. 左键拖动 **Gamma** 滑块调整观看对比（只影响预览，不影响写出的数据）
3. 必要时调整**黑电平 / 白电平**（默认自动，白电平取数据最大值）
4. **转换并保存 DNG**

预览的亮度按画面实际范围自适应，只影响观看；写进 DNG 的 BlackLevel/WhiteLevel
仍然是 2048/16383（传感器量程），所以预览看着正常、文件也不会被提亮。

右侧会实时显示将要输出的尺寸，日志区会说明解析过程（分量数、位深、帧尺寸、
黑电平、是否检测到异常）。

### 命令行

```bat
python app.py --cli 输入.CR2 输出.dng [--scale 2] [--interp libraw] [--no-compress]
```

### 输出格式

右侧「格式」下拉框三选一：

| 选项 | 输出 |
|---|---|
| **DNG**（默认） | 只出 .dng（无损、可继续在 Lightroom 里调整） |
| **DNG + JPEG** | 同时出 .dng 和全尺寸 .jpg（JPEG 用和预览相同的色调映射，quality 92） |
| **仅 JPEG** | 只出 .jpg，最快（跳过熵编码） |

右侧还有 **「质量」** 下拉框（85 / 90 / 92 / 95 / 98 / 100，默认 **95**），只影响 JPEG。

实测同一张 18MP：DNG **51.4 MB**；JPEG 在 q85 约 **1.9 MB**、q95 约 **4.3 MB**、q100 约 **7.9 MB**。

**「预览」下拉框**（格式右边）：

- DNG —— 按 DNG 的黑白点显示（默认，看的是线性原始数据）
- JPEG —— **按当前亮度策略渲染预览**，切策略立刻重画，所见即所得

预览和导出用的是同一套整幅统计（整幅 min/max + 0.5/99.5/99.8 分位，只算一次并缓存），
所以预览的平均亮度与导出的 JPEG 基本一致（实测 143.9 / 143.9）。

**四个色调滑条**（只在输出含 JPEG 时显示，可拖动也可点滑块两端细调，双击归零）：

| 控件 | 范围 | 作用 |
|---|---|---|
| 曝光 | -2.0 … +2.0 EV | 线性域增益，±1 就是一档 |
| 阴影 | -100 … +100 | 提亮/压暗暗部（按 (1-d)² 加权，只动暗部） |
| 高光 | -100 … +100 | 提亮/压回高光（按 d² 加权，负值可压住溢出） |
| 对比 | -100 … +100 | 围绕中灰的 S 型对比 |

**「亮度」下拉框**（只对 JPEG 有效，选 DNG 时整行隐藏）：

| 选项 | 黑点 | 白点 | 效果 |
|---|---|---|---|
| **保护高光（默认）** | 传感器黑电平 | 画面最大值 | 高光一个像素都不裁 |
| 保护阴影 | 画面最小值 | 画面最大值 | 两端都不裁，暗部不死黑 |
| 平均 | 0.5% 分位 | 99.5% 分位 | 经典自动色阶，对比最强，两端各裁 0.5% |
| 匹配预览 | 传感器黑电平 | 99.8% 分位 | 和界面预览亮度一致 |

实测同一张 18MP：

| 策略 | 平均亮度 | 纯白占比 | 纯黑占比 |
|---|---|---|---|
| 保护高光 | 143.9 | 0.00 % | 0.00 % |
| 保护阴影 | 142.9 | 0.00 % | 0.00 % |
| 平均 | 151.7 | 0.42 % | 0.39 % |
| 匹配预览 | 171.3 | 0.17 % | 0.00 % |

### 胶片栏与批量导出

界面底部是**胶片栏**：打开（或拖入）的 RAW 都会显示为缩略图，缩略图只解析容器里的 JPEG 预览，所以几十张也是秒出。

| 操作 | 效果 |
|---|---|
| 单击缩略图 | 设为当前预览（绿框），并**自动算入导出集合** |
| Ctrl + 单击 | 加选 / 取消（蓝框） |
| Shift + 单击 | 连选一段 |
| 滚轮 | 左右滚动胶片栏 |

**导出只有一个入口：「转换并保存」**

- 只选了 1 张 → 存到「输出目录」下的 原文件名_mono.dng
- 选了多张 → 并行导出到「输出目录」，日志逐张显示结果
- 「存到源目录」= 每张存到自己 RAW 旁边
- 「另存为…」= 单张时自选路径

输出位置完全由右侧「输出目录」输入框决定（可直接手打任意路径，不经过系统对话框）。

实测（16 逻辑核、3 个 18MP 文件）：并行导出 3 张共 11.3 s。

### 命令行

```bat
python app.py --cli 输入.CR2 输出.dng [--scale 2] [--interp libraw] [--no-compress]
```

### 批量转换

界面点 **「批量转换…」**：多选 RAW → 选输出目录 → 自动按 CPU 核数开多进程并行，
日志区逐张显示结果，进度条同步。

命令行同样支持（`--outdir` 输出目录，`--jobs` 进程数）：

```bat
python app.py --cli D:\photos\*.CR2 --outdir D:\out --jobs 4
python app.py --cli D:\photos            --outdir D:\out      :: 直接给目录也可以
```

实测（16 逻辑核，4 个 18MP 文件，冷缓存）：

| 方式 | 耗时 | 平均 |
|---|---|---|
| 串行 `--jobs 1` | 65.0 s | 16.3 s/张 |
| 并行 `--jobs 4` | **18.9 s** | 4.7 s/张 |

单张全尺寸转换也从 **约 60 s 降到约 32 s**——编码器把三个通道相同的码合并成一次写入，
Python 层迭代次数少了约 2/3。

---

## 三、输出大小怎么调

raw 数据默认用 **无损 JPEG（SOF3）** 压缩——这是相机 DNG 通用的压缩方式，
Lightroom / LibRaw / dcraw 都支持，压缩比约 2–3 倍且**完全无损**。

| 设置 | 尺寸 | 文件大小 |
|---|---|---|
| 100%（默认） | 5184×3456 | **46.9 MB** |
| 50% | 2592×1728 | 约 12 MB |
| 25% | 1296×864 | 约 3 MB |
| 关掉压缩 | 5184×3456 | 102 MB |

界面上两个控件直接控制：**尺寸**（100/50/25%）和 **无损 JPEG 压缩**。

> 另有 **插值** 下拉框，三档：
>
> | 选项 | 说明 |
> |---|---|
> | **LibRaw 切片（默认，推荐）** | 按 CR2 的 `RawImageSegmentation` 规则重排，**完全不插值** |
> | 三次（Catmull-Rom） | 旧做法：取上下两带的左块左右拼接，再纵向三次插值 |
> | 线性 | 同上，纵向线性插值，更糊、斜边有台阶 |
>
> 切换会重新解码一次（有缓存，约一两秒）。命令行用 `--interp libraw|cubic|linear`。

命令行对应：

```bat
python app.py --cli 输入.CR2 输出.dng                    :: 46.9MB
python app.py --cli 输入.CR2 输出.dng --interp cubic      :: 退回旧的三次插值
python app.py --cli 输入.CR2 输出.dng --interp linear     :: 线性插值
python app.py --cli 输入.CR2 输出.dng --scale 2           :: 约 12MB
python app.py --cli 输入.CR2 输出.dng --no-compress       :: 102MB
```

> 压缩时写入会用纯 Python 做熵编码：整幅约 60 秒，界面会显示"写入 DNG…"（不是卡死）。
> 不压缩几乎是瞬时的。

### 关于亮度和噪点

- **白电平 = 传感器满量程（14bit → 16383），不是画面里的最亮值。**
  `BlackLevel` / `WhiteLevel` 描述的是**传感器**，不是这张图的内容；
  拿分位数或画面最大值当白电平，等于对每张图自动提亮——亮部被整体抬高、
  高光被顶掉。这就是之前几版"比原 RAW 亮、高光溢出"的根源。
  现在 DNG 的黑/白点和 CR2 完全一致（2048 / 16383），所以任何 RAW 软件里
  它的亮度和调子都跟你直接打开 CR2 一样，**一个像素都不会溢出**。

  实测（IMG_9361）：本工具像素与 LibRaw 直接解 CR2 得到的原始采样对比，
  中位 2934 vs 2923、99% 3874 vs 3883、99.9% 4356 vs 4444——就是同一份数据。

- **噪点是 RAW 自带的**。拆掉拜耳滤镜后每个像素都是独立读数，没有任何平均；
  机内 JPEG 走的是「解拜耳（4 像素平均）+ 降噪 + 锐化」的重加工，所以干净得多。
  实测同一块平坦区域，本工具输出的相邻像素差标准差约 30–45（14bit 量纲），
  机内 JPEG 只有 1–2.5/255。
  想要接近机内 JPEG 的干净程度，勾选 **「2×2 像素合并」**——四个像素平均，
  噪点减半，分辨率变为 2592×1728。

## 四、输出 DNG 的规格

| 项 | 值 |
|---|---|
| 尺寸 | **5184×3456**——先按数据裁掉传感器四周的遮光（光学黑）边，再按机内 JPEG 预览的尺寸居中取有效成像区，所以没有黑边 |
| 结构 | 照抄真实相机/Adobe 的 DNG：**IFD0 = 缩略图 + 文件级 DNG 元数据 + `SubIFDs`**，raw 在 `SubIFD[0]`，大预览在 `SubIFD[1]` |
| 通道 | 3 通道（R=G=B 完全相同），`PhotometricInterpretation=34892`（LinearRaw），`SamplesPerPixel=3`。没有 CFA、没有解拜耳 |
| 位深 | 16bit 容器，数据是 14bit 原始读数（`BlackLevel` = 实测黑电平，`WhiteLevel` = **数据实际最大值**） |
| 其他 | `ActiveArea`、`DefaultCropOrigin/Size`、`DefaultScale`、`ColorMatrix1`、`AsShotNeutral`、`CalibrationIlluminant1`、`Baseline*`、`DNGVersion 1.4` / `DNGBackwardVersion 1.3` |
| CFA 标签 | **不写** |

### 为什么是这个结构（踩过的坑）

| 尝试 | 结果 |
|---|---|
| raw 放 IFD0 + `BlackIsZero` 1 通道 | LibRaw 判定"不是 RAW"；Lightroom 拒收；相册里当普通灰度图 → 全黑 |
| raw 放 IFD0 + `LinearRaw` 1 通道 | LibRaw 可读；**Lightroom 拒收** |
| raw 放 IFD0 + `LinearRaw` 3 通道 | LibRaw 可读；**Lightroom 仍拒收**（结构不对：raw 不该在 IFD0） |
| **IFD0 缩略图 + raw 在 SubIFD，LinearRaw 3 通道**（现在，已实测） | **Lightroom 正常打开**；单通道版本同一结构下仍被拒 → 输出固定用 3 通道 |

结论（实测）：**Lightroom 只接受 3 通道 LinearRaw，而且 raw 必须放在 SubIFD 里**。
单通道 DNG 虽然更小（15.8MB vs 46.9MB），但 Lightroom 打不开，所以不作为输出选项。

真实 DNG（大疆相机拍的、Lightroom 自己写的）都是：IFD0 是 `NewSubfileType=1` 的缩略图，
真正 raw 在 `SubIFDs` 指向的子 IFD 里，带 `ActiveArea`、`DefaultCropSize`(RATIONAL)。
本工具现在完全对齐这个布局。

### 想切换写法

```bat
python app.py --cli 输入.CR2 输出.dng --photometric rgb        :: 默认，LR 兼容
python app.py --cli 输入.CR2 输出.dng --photometric linearraw  :: 1 通道 LinearRaw
python app.py --cli 输入.CR2 输出.dng --photometric blackiszero :: 1 通道 BlackIsZero
python app.py --cli 输入.CR2 输出.dng --no-preview             :: 不写内嵌预览
```

---

## 四、它能读什么

针对 **Canon CR2**（TIFF/EP 容器 + Canon 的 raw 数据条）：

- 普通未压缩 raw 条（`Compression = 1`，12/14/16bit 打包）
- **无损 JPEG（SOF3）压缩的 raw 条** —— 本文件就是这种：
  `Compression = 6` 但数据其实是 JPEG 无损流，帧头写明
  `2640×3528×2 分量 / 14bit / 预测器 P1`。
  这种格式很多通用库不能直接读，所以本工具自带了一个 ITU T.81 SOF3 解码器
  （`monodng/ljpeg.py`，逐 Huffman 码 + 一阶预测重建）。

两个分量的排布按 ITU T.81 的 MCU 顺序处理：同一扫描行内
`x = 2·col + comp`，拼成完整的传感器帧（本文件是 5280×3528）。

---

## 五、关于本工具自带的那张测试图

`IMG_9357.CR2` 不是相机直出的正常文件，它的像素排布是**分块的**：

```
┌─────────────┬─────────────┐
│  画面左半   │  画面左半   │   ← 上半帧（重复一份）
├─────────────┼─────────────┤
│  画面右半   │  画面右半   │   ← 下半帧（重复一份）
└─────────────┴─────────────┘
```

判断依据：帧的左右两半逐像素几乎相同（相关系数 0.99，正常照片绝不会这样），
而上半帧与相机 JPEG 的左半相关 0.80、下半帧与右半相关 0.845。

工具会自动检测这种排布并还原。**这是 Canon CR2 规范里的机制，不是异常**——
参考 [libopenraw 的 CR2 格式说明](https://libopenraw.freedesktop.org/formats/cr2/)：

> The width dimension specified in the JPEG stream is actually **half the reality
> because it takes into account 2 channels per sample**.
> The slicing means that the **output scanlines have to be reorganised**...

本文件的 `RawImageSegmentation = (1, 2640, 2640)`，1×2640+2640 = **5280**，正好是满宽。

按 [LibRaw `lossless_jpeg_load_raw()`](https://github.com/LibRaw/LibRaw/blob/master/src/decoders/decoders_dcraw.cpp)
的映射：采样流的**前半段是左侧 2640 列、后半段是右侧 2640 列**，各自行优先排列，
横向拼接即得完整画面。这就是默认的「LibRaw 切片」模式，**不需要任何插值**。

旧的两种做法（三次 / 线性）保留了：先取上下两带的左块左右拼接，再纵向插值 2 倍。
实测两者得到的是同一幅画面（相关系数 0.994），LibRaw 切片模式的细节略多、且没有插值痕迹，
所以定为默认。

## 单色传感器的处理依据

改机（刮掉 CFA）之后各家软件怎么做，社区有明确说法：

- LibRaw 作者 Alex Tutubalin：*"processing data from 'converted' camera (initially color,
  but CFA removed, such as maxmax.com conversion), you may try to set `colors = 1`"*
  → [libraw.org/node/2212](https://www.libraw.org/node/2212)
- darktable 的 monochrome 解拜耳模式：把单通道的值**复制到 RGB 三个通道**
  → [darktable PR #924](https://github.com/darktable-org/darktable/pull/924)

本工具输出的正是 R=G=B 的三通道 LinearRaw，与上述做法一致。

还原后就是一张完整画面（见 `对比.png` 右半）。换真机直出的 CR2 不会触发这个逻辑，
走的是普通的整帧输出。

另外这份容器的其它地方也不像真机：`Artist=NEO`、IFD2 里有一张 660×441 的 16bit RGB 预览，
Canon 从不写这种东西。

---

## 六、免安装版本

**整个 `mono-dng` 文件夹就是完整程序**：`runtime\` 里带着 Python 3.12 + numpy + Pillow + Tk，
拷到任何 64 位 Windows 上双击 `启动.bat` 即可运行，**目标机器不需要装 Python**（约 95 MB）。

启动优先级：`.\runtime\pythonw.exe`（自带，优先）→ 开发机 DSH 运行时 → 系统 PATH 里的 Python。
分发时把文件夹打个 zip（约 34 MB）给对方，解压即用。

下面两种 PyInstaller 形态是备选：

| 版本 | 形态 | 说明 |
|---|---|---|
| **MonoDNG_portable.zip / MonoDNG_portable\** | 文件夹（exe + _internal） | 解压后双击 MonoDNG.exe 直接用。**不往系统临时目录写任何东西**，最稳 |
| MonoDNG_单文件.exe | 单个 exe（28.5 MB） | 启动时要先把自身 70 MB 解包到 %TEMP%\_MEIxxxx，部分机器（安全策略限制临时目录）会报 Could not create temporary directory! |

两个版本内容完全一样（Python 3.12 + numpy + Pillow + Tk），目标机器都不用装 Python。

- 双击打开界面；把 RAW 拖进窗口或点「打开 CR2…」
- 命令行同样可用：MonoDNG.exe --cli 输入.CR2 输出.dng [--scale 2] [--no-compress]
- 只支持 64 位 Windows；个别杀毒软件可能误报（PyInstaller 程序无签名），加白名单即可
- 出错时会在 exe 同目录写 MonoDNG-error.log

源码在 mono-dng/ 里，重新打包：

`at
pip install pyinstaller
cd mono-dng
pyinstaller --onefile --windowed --name MonoDNG app.py     :: 单文件
pyinstaller --onedir --windowed --name MonoDNG app.py      :: 便携版
`

## 七、目录结构

```
mono-dng/
├─ 启动.bat              双击启动
├─ app.py                图形界面 + 命令行入口
└─ monodng/
   ├─ cr2.py             CR2/TIFF 容器解析（IFD、raw 数据条、Exif）
   ├─ ljpeg.py           无损 JPEG (SOF3) 解码器
   ├─ dng.py             单色 DNG 写出（无 CFA 标签）
   └─ pipeline.py        解码 → 拼帧 → 电平估计 → 输出
```

### 依赖

Python 3.10+、numpy、Pillow、tkinter（Python 自带）。

### 性能

首次打开一张 18MP 的 CR2 约 15 秒（纯 Python 解无损 JPEG，界面有进度条），
解码结果会缓存到 `%LOCALAPPDATA%\MonoDNG\cache`，之后再打开约 1 秒。
导出 DNG 约 0.3 秒。
