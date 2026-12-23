# 阶段一：Video2X 源码分析与 iOS 兼容性报告

> 分析对象：`k4yt3x/video2x` 当前版本 **6.4.0**（`CMakeLists.txt` 中 `project(video2x VERSION 6.4.0)`；最新 release 6.4.0 发布于 2025-01-24；`master` 最近推送 2026-03-07，commit `7db9c18d`）
> 分析日期：2026-12-23
> 目标设备：iPhone 15 Pro / A17 Pro
> **本报告所有数值均来自上游源码、GitHub API 文件树字节数或官方仓库文档；未做任何真机推理测试，不包含任何模拟或推测的 GPU 加速成绩。**

---

## 0. 结论摘要（先看这里）

| 结论 | 依据 |
|---|---|
| Video2X 6.4.0 是 C++17 单处理器流水线，一次只能跑一种 processor（滤波或补帧二选一），**没有内置的「超分 + 补帧」串联模式** | `tools/video2x/src/argparse.cpp`、`src/libvideo2x.cpp` |
| iOS 上**不存在原生 ncnn Metal 后端**； ncnn 的 iOS GPU 路径 = `NCNN_VULKAN=ON` + **MoltenVK**（Vulkan→Metal 转译） | `Tencent/ncnn` `CMakeLists.txt`、`.github/workflows/ios.yml`、`MoltenVK Runtime User Guide` |
| Core ML 转换对 **Real-ESRGAN / Real-CUGAN 结构可行**，但对 **RIFE v4 高风险**：核心算子 `rife.Warp`（flow-based bilinear warp）对应 Core ML `resample`/`grid_sample`，存在已记录的 **CPU 回退** 与 **FP16 数值偏差** | `nihui/rife-ncnn-vulkan/src/warp.cpp`、`apple/coremltools#1875`、`#2068`、MIL `iOS15` op 定义 |
| Anime4K 在 Video2X 中通过 **FFmpeg libplacebo + Vulkan** 执行 mpv 格式 GLSL；**无官方 Metal 版本**，需自行转写 MSL 或引入 libplacebo(MoltenVK) | `src/libplacebo.cpp`、`scripts/download_merge_anime4k_glsl.py`、`bloc97/Anime4K` 文件树 |
| 全量 Video2X 模型资源 **575.16 MiB**，不适合直接塞进 IPA；精简首版模型集约 **17.5 MiB** | GitHub Trees API 精确字节数统计 |
| 许可证上，**只要不复制 Video2X 的 C++ 代码或模型目录，用原生 Swift 重写 + 从各上游项目单独取模型，即可避免 AGPL-3.0 传染**；但 Real-CUGAN 权重没有单独授权文件，需进一步确认 | `LICENSE`/`NOTICE`、`bilibili/ailab/Real-CUGAN/LICENSE`、各上游仓库 |

**推荐技术路线（待阶段二真机验证）**：以 **ncnn iOS Vulkan (MoltenVK → GPU/Metal)** 作为统一的 GPU 优先推理底座，RIFE 自定义 `rife.Warp` 可零改动复用其 Vulkan compute shader；同时并行评估 Core ML 用于 Real-ESRGAN / Real-CUGAN，谁在 iPhone 15 Pro 上更快更稳就用谁。所有后端必须以 `MLComputePlan` / Xcode Instruments Metal System Trace 实测确认 GPU 参与，禁止凭配置文件推断。

---

## 1. Video2X 6.4.0 算法与模型全量分析

### 1.1 源码结构与依赖锁定

Video2X 6.4.0 用 C++17 重写，`libvideo2x` 为核心库，CLI 入口 `tools/video2x/src/video2x.cpp`。`.gitmodules` 锁定的子模块 commit：

| 子模块 | 锁定 commit | 许可证 |
|---|---|---|
| `Tencent/ncnn` | `305837fd4a722ebc47c5d72e72d8ec9ae970e932` | BSD-3-Clause |
| `nihui/rife-ncnn-vulkan` (`librife_ncnn_vulkan`) | `f1de3a97c49e1bed4a625aa8eef92586a4871e74` | MIT |
| `xinntao/Real-ESRGAN-ncnn-vulkan` (`librealesrgan_ncnn_vulkan`) | `c1f255524f79566c40866b38e5e65b40adf77eee` | MIT |
| `nihui/realcugan-ncnn-vulkan` (`librealcugan_ncnn_vulkan`) | `d9c5a7eb4c8475af6110496c27c3d1f702f9b96a` | MIT |
| `bloc97/Anime4K`（由 `scripts/download_merge_anime4k_glsl.py` 从 master 拉取合并为 7 个 `.glsl`） | master 动态拉取 | MIT |
| FFmpeg / Boost / spdlog | 外部依赖 | FFmpeg LGPLv2.1 / GPLv2；Boost BSL-1.0；spdlog MIT |
| `haasn/libplacebo`（通过 FFmpeg `avfilter=libplacebo`） | 系统库 | LGPL-2.1 |

硬件要求：x86-64 AVX2 CPU + **Vulkan GPU**（Windows / Linux），无 macOS/iOS 原生构建目标（`CMakeLists.txt` 只用 `pkg-config` 找 FFmpeg、`find_package(Vulkan REQUIRED)` 给 CLI）。

### 1.2 四个算法的具体版本与模型清单

#### (1) RIFE（AI 补帧）

- CLI 默认模型：`rife-v4.26`；支持 `--rife-model` 共 14 种；支持 `--rife-uhd`、`--frame-rate-mul >= 2`、`--scene-thresh` 默认 100.0。
- 上游版本映射（`nihui/rife-ncnn-vulkan` README）：`rife`=1.2、`rife-HD`=1.5、`rife-UHD`=1.6、`rife-anime`=1.8、`rife-v2`=2.0、`rife-v2.3`=2.3、`rife-v2.4`=2.4、`rife-v3.0`=3.0、`rife-v3.1`=3.1、`rife-v4`=4.0、`rife-v4.6`=4.6；6.4.0 新增 `rife-v4.25`、`rife-v4.25-lite`、`rife-v4.26`。
- 模型文件：v4 系列只有单一 `flownet.param/.bin`；v1–v3 系列为三网络 `flownet` + `contextnet` + `fusionnet`。
- 对齐 padding（`src/interpolator_rife.cpp`）：v4.6 及以前 = 32；v4.25 / v4.26 = 64；v4.25-lite = 128。
- 大小（精确字节数 → MiB）：

| 模型目录 | 文件组成 | 大小 |
|---|---|---:|
| `rife-v4.26`（默认） | flownet.bin 11,360,684 B + .param 67,885 B | **10.90 MiB** |
| `rife-v4.25` | flownet 11,360,684 + 31,289 B | 10.86 MiB |
| `rife-v4.25-lite` | flownet 11,276,252 + 35,830 B | 10.79 MiB |
| `rife-v4.6` | flownet 10,614,320 + 16,532 B | 10.14 MiB |
| `rife-v4` | flownet 10,340,416 + 12,831 B | 9.87 MiB |
| `rife-v3.0` / `rife-v3.1` | 三网络 | 各 33.57 MiB |
| `rife-v2` / `v2.3` / `v2.4` | 三网络 | 各 54.02 MiB |
| `rife-HD` / `rife-UHD` / `rife-anime` | 三网络 | 各 57.30 MiB |
| `rife`（v1.2） | 三网络 | 20.04 MiB |
| **14 个目录合计** | | **473.72 MiB** |

- 输入输出格式与前后处理（来自 `nihui/rife-ncnn-vulkan/src/rife.cpp` 与 `warp.cpp`）：
  - 外部输入：两帧 3 通道 8-bit 图像（Video2X 侧为 `AV_PIX_FMT_BGR24`），内部统一转 RGB float `[0,1]`；输出乘 255 + 0.5 转回 8-bit。
  - v4 输入：`in0`（帧 A，RGB float）、`in1`（帧 B，RGB float）、`in2`（1 通道、与画面同尺寸的 timestep 常量张量）；迭代 4 次提取 `flow0..flow3`（每个 5 通道：4 通道 flow + 1 通道 mask），再把 `flow0..flow3` 与 `in0/in1/in2` 一起送入 `flownet` 得到 `out0`。即 **每个插值帧需 5 次 flownet 推理**（30→120fps 时每 1 个源帧要生成 3 个插值帧 = 15 次 flownet 推理）。
  - v1–v3 输入：`flownet(input0,input1)→flow`；`contextnet` 输出 `f1..f4`；`fusionnet(img0,img1,flow,8×ctx)→output`。
  - 自定义算子：`rife.Warp`（`warp.cpp`），对 `image` 按 `flow` 做双线性采样（clamp 边界），有 CPU 与 Vulkan (`warp.comp` / `warp_pack4.comp`) 两套实现。**这是 RIFE 移植到 Core ML 的关键障碍**。
  - 可选 TTA：空间 8 方向（8 倍推理）+ 时间双向（再 2 倍）；UHD 模式：图像先 0.5x 下采样、flow 上采样 2 倍并乘 2。
  - GPU 选项：`use_vulkan_compute=true`、`use_fp16_packed=true`、`use_fp16_storage=true`、`use_fp16_arithmetic=false`、`use_int8_storage=true`；支持 `uint8` 直传 + Vulkan preproc shader 做归一化/填充。

#### (2) Real-ESRGAN（通用/动画超分）

- CLI 默认模型：`realesr-animevideov3`；支持 `realesr-animevideov3`、`realesrgan-plus-anime`、`realesrgan-plus`、`realesr-generalv3`；倍率 `-s 2|3|4`。
- 文件与大小（`src/filter_realesrgan.cpp` 按 `{model}-x{scale}.param/.bin` 拼路径；`realesr-generalv3` 且 noise_level>0 时加 `-wdn`）：

| 文件 | 大小 |
|---|---:|
| `realesr-animevideov3-x2/x3/x4`（各 1,247,368 + ~3.1 KB） | 各 **1.19 MiB**，合计 3.58 MiB |
| `realesr-generalv3-x4` / `realesr-generalv3-wdn-x4` | 各 4.64 MiB |
| `realesrgan-plus-anime-x4` | 8.56 MiB |
| `realesrgan-plus-x4` | 31.99 MiB |
| **合计** | **53.39 MiB** |

- 输入输出格式（以 `realesr-animevideov3-x2.param` 为例）：ncnn param magic `7767517`，41 层 / 42 blobs；输入 `input.1`（3 通道 uint8 BGR → float `[0,1]`），输出 `output`（3 通道）；主要算子 `Convolution`、`PReLU`、`PixelShuffle(DepthToSpace)`、`Interp`、`BinaryOp(Add)`。
- 前后处理与 Tiling：`prepadding = 10`；tilesize 由 `ncnn::get_gpu_device(gpuid)->get_heap_budget()` 决定（>1900MB→200，>550→100，>190→64，否则 32）；可选 TTA。

#### (3) Real-CUGAN（动画超分/降噪）

- 上游版本：Real-CUGAN v3（`bilibili/ailab/Real-CUGAN`，2022 年发布，ncnn 版 2022-02-17 起）；模型族 `models-se` / `models-pro` / `models-nose`，CLI 默认 `models-se`。
- 倍率 `-s 2|3|4`；降噪 `-n -1|0|1|2|3`（模型名规则：`up{N}x-conservative` / `up{N}x-no-denoise` / `up{N}x-denoise{1,2,3}x`）；`syncgap` 0–3（默认 3）；`--realcugan-threads` 默认 1。
- 模型覆盖：
  - `models-nose`：仅 `up2x-no-denoise`（2.44 MiB）
  - `models-pro`：2x/3x 各 3 个模型（conservative / denoise3x / no-denoise），各约 2.46 MiB
  - `models-se`：2x 5 个、3x 3 个、4x 3 个（2x/3x ≈2.46 MiB，4x ≈2.69 MiB）
- **合计 44.96 MiB**（18 个 `.bin/.param` 对，共 36 个文件）。
- 输入输出格式（以 `models-se/up2x-no-denoise.param` 为例）：55 层 / 63 blobs；输入 `in0`（3 通道），输出 `out0`（3 通道）；算子为 `Convolution`、`Deconvolution`、`Pooling(global avg)`、`InnerProduct`、`Sigmoid`、`BinaryOp`、`Crop`。
- 前后处理与 Tiling：`prepadding` 按倍率 2x=18、3x=14、4x=19；tilesize 按 Vulkan heap budget 与倍率分档 32/100/200/300/400；`syncgap` 用于视频帧间一致性（时间同步）。

#### (4) Anime4K（动画实时增强）

- Video2X 使用 **Anime4K v4.0 与 v4.1 GAN** 合并后的 7 个 mpv GLSL 着色器（`scripts/download_merge_anime4k_glsl.py` 从 `bloc97/Anime4K/master/glsl` 下载拼接）：

| 着色器 | 大小 | 说明 |
|---|---:|---|
| `anime4k-v4-a.glsl` | 334,432 B | Restore CNN VL + Upscale CNN x2 VL/M |
| `anime4k-v4-a+a.glsl` | 370,349 B | 双段 Restore + Upscale |
| `anime4k-v4-b.glsl` / `b+b.glsl` | 334,561 / 370,578 B | Soft Restore 变体 |
| `anime4k-v4-c.glsl` / `c+a.glsl` | 190,424 / 226,341 B | Upscale+Denoise 变体 |
| `anime4k-v4.1-gan.glsl` | 1,409,618 B | GAN Restore/Upscale UUL |
| **合计** | **3.09 MiB** | |

- 执行方式：`src/libplacebo.cpp` 建立 FFmpeg `buffer → libplacebo(custom_shader_path) → buffersink` 滤镜图，并挂载 `AV_HWDEVICE_TYPE_VULKAN` 设备；由 `libplacebo` 解析 mpv 指令并编译 GLSL 到 Vulkan。
- 着色器特征（以 `Anime4K_Restore_CNN_M.glsl` 为例）：mpv 专有指令 `//!HOOK MAIN`、`//!BIND`、`//!SAVE`、`//!WIDTH`、`//!HEIGHT`、`//!COMPONENTS`，以及 `<tex>_texOff()` / `<tex>_pos` 生成的采样函数；CNN 权重以 `mat4(...)` 浮点字面量内嵌在源码中；ReLU 通过正负拆分 `max(x,0)` / `max(-x,0)` 实现。**不是可直接交给 Metal 编译的 MSL**。

### 1.3 Video2X 处理管线可借鉴之处（不能照搬）

`src/libvideo2x.cpp` 的核心流程：

1. `Decoder` 解码一次、`Encoder` 编码一次，帧以 `AVFrame` 在内存中传递，不落盘。
2. `ProcessorFactory` 按 `ProcessorType` 创建**唯一一个** processor（`Filter` 或 `Interpolator`）。
3. `conversions.cpp`：`AVFrame → AV_PIX_FMT_BGR24 → ncnn::Mat(w,h,3)` 逐行 `memcpy`；输出 `ncnn::Mat → BGR24 AVFrame → 目标 pix_fmt(sws_scale)`。**桌面端存在多次 CPU 拷贝，iOS 不应照搬**。
4. 补帧：`process_interpolation()` 每对帧生成 `frame_rate_mul - 1` 个插值帧（`time_step = 1/mul` 递增）+ 1 个原帧；`scene_thresh < 100` 时若帧差超阈值则跳补并克隆前帧；非音频流通过 `write_raw_packet()` 做 `av_packet_rescale_ts` + 流拷贝（不重编码音频）。
5. 时间戳：`--recalculate-pts` 默认开启，按 `av_inv_q(enc_ctx->framerate)` 重算 PTS；`--no-copy-audio-streams` 可关音频。

**iOS 对应改造**：AVAssetReader 解码 → `CVPixelBuffer`（VideoToolbox 原生 NV12）→ Metal/IOSurface → 推理 → AVAssetWriter 编码；音频用 `AVAssetReaderTrackOutput` 读出后写入 `AVAssetWriterInput`（AAC 透传需实测验证，必要时重编码）；时间轴用 `CMTime` 精确构造，特别处理 29.97/59.94 等分数帧率。

---

## 2. 模型权重获取方式与许可证核查

### 2.1 许可证总表

| 项目 | 上游仓库 | 代码许可证 | 权重许可证 / 备注 |
|---|---|---|---|
| Video2X 6.4.0 | `k4yt3x/video2x` | **AGPL-3.0** | `models/` 目录随 AGPL 项目分发，若无独立声明应按 AGPL 资产谨慎处理 |
| RIFE | `hzwer/ECCV2022-RIFE` | **MIT**（Copyright Megvii Inc.） | 未在仓库见独立权重 license 文件；ncnn 转换版 `nihui/rife-ncnn-vulkan` 为 MIT |
| Real-ESRGAN | `xinntao/Real-ESRGAN` | **BSD-3-Clause** | 权重经 GitHub Release 发布，未见独立权重 license；ncnn 转换版 `Real-ESRGAN-ncnn-vulkan` 为 MIT |
| Real-CUGAN | `bilibili/ailab/Real-CUGAN` | **MIT**（`Real-CUGAN/LICENSE`, (c) 2022 bilibili；仓库根无 license 元数据） | 权重通过网盘 / GitHub Release 分发，`weights_v3/README.md` 仅写「请从网盘下载权重」，**无单独权重授权文件**；发行前建议向作者确认商用条款 |
| Anime4K | `bloc97/Anime4K` | **MIT**（Copyright bloc97） | 权重直接内嵌在 GLSL 源码中，受同一 MIT 覆盖 |
| ncnn | `Tencent/ncnn` | **BSD-3-Clause** | — |
| MoltenVK | `KhronosGroup/MoltenVK` | **Apache-2.0** | iOS GPU 转译层的实际依赖 |
| libplacebo | `haasn/libplacebo` | **LGPL-2.1** | 如使用 Video2X 的 Anime4K 路径会引入 |
| FFmpeg | `FFmpeg/FFmpeg` | **LGPLv2.1 / GPLv2**（取决于编译选项，libx264 为 GPL） | **iOS 方案建议完全不引入 FFmpeg**，用 AVFoundation/VideoToolbox 规避 |

### 2.2 AGPL-3.0 影响判断

- 若 iOS App **只参考算法思路与论文、自行编写原生 Swift/Metal 代码**，并**从各上游项目单独获取模型权重与独立许可证依赖**，则不构成 Video2X（AGPL-3.0）的派生作品，不触发 AGPL 义务。
- 若复制 `src/*.cpp`、`tools/video2x/*.cpp`、自定义 Vulkan shader 或直接从 `k4yt3x/video2x/models/` 打包模型，则按 AGPL-3.0 §5/§13 需要以 AGPL-3.0 开源整个对应源码（含静态链接的 iOS 应用），并遵守「修改版 + 安装信息」要求；虽然本项目完全离线、不触发 §13 的「通过网络与用户交互」条款，但分发义务仍重，且「全能签重签名」场景与 AGPL 授予用户修改/重装自由存在实际摩擦。
- **建议**：不复制 Video2X 任何源码文件；在 App 的「关于/许可证」页完整保留 MIT / BSD-3-Clause / Apache-2.0 版权声明与许可证全文；Real-CUGAN 权重单独确认。
- 权重获取方式：
  - RIFE / Real-ESRGAN / Real-CUGAN 的 **ncnn `.param/.bin`**：可从 `k4yt3x/video2x/tree/master/models` 或各 `*-ncnn-vulkan` 项目 Release 包获取；从哪个仓库取决定其默认适用协议，**推荐优先从上游 `nihui/*`、`xinntao/Real-ESRGAN-ncnn-vulkan`、`bilibili/ailab` Release 获取并留存出处**。
  - Real-CUGAN 官方 PyTorch 权重：网盘 / GitHub Release (`bilibili/ailab/releases/tag/Real-CUGAN`)。
  - Anime4K GLSL：`bloc97/Anime4K/glsl` 或 Video2X 的合并脚本生成的 7 个文件（MIT 覆盖）。

---

## 3. Core ML 转换可行性

### 3.1 从 ncnn `.param/.bin` 出发的现实问题

Video2X 提供的模型是 **ncnn 私有 `.param/.bin` 格式**，不是 Core ML 可直接输入的格式：

- `pnnx`（ncnn 官方工具）方向是 **PyTorch / ONNX → ncnn**，不是 ncnn → ONNX/Core ML。
- 逆向 ncnn `.param/.bin` 到 ONNX 的工具链不成熟，且 RIFE 还含自定义 `rife.Warp` 层，无法自动转换。
- 因此 **Core ML 路线必须从上游 PyTorch 权重（`ECCV2022-RIFE`、`Real-ESRGAN`、`Real-CUGAN`）用 `coremltools` 转换**，再做逐层数值对齐；而不是直接「转换 Video2X 的模型文件」。

### 3.2 算子与后端可行性（`coremltools` MIL iOS15 op 定义核查）

| 模型 | 关键算子 | Core ML 表达 | 转换可行性 | GPU/ANE 风险 |
|---|---|---|---|---|
| Real-ESRGAN animevideov3 | Conv、PReLU、**PixelShuffle**、Interp、Add | MIL 有 `conv`、`pixel_shuffle`、`depth_to_space`、`resize_bilinear` | **结构可行**（PyTorch → coremltools） | 纯卷积/重排为主，GPU/ANE 机会高；仍需 `MLComputePlan` 实测 |
| Real-CUGAN | Conv、Deconv、GlobalAvgPool、InnerProduct、Sigmoid、Mul/Add、Crop | MIL 有 `conv_transpose`、`resize_*`、`slice_by_index` 等 | **结构可行** | 同上；`conv_transpose` 与动态 tile 形状需实测后端支持 |
| RIFE v4 | Conv、Deconv、Interp、**`rife.Warp`（flow 双线性采样）**、timestep 常量张量 | 对应 MIL `resample` / `grid_sample` | **可转换但高风险** | `apple/coremltools#1875`：Core ML Framework 的 `resample`(grid_sample) **落在 CPU**；官方回复「无法在 coremltools 修复，属 Core ML Framework 问题」。`#2068`（仍 open）：FP16 下 grid_sample 与 PyTorch 输出出现严重偏差。自定义 `MLCustomLayer` 在 Swift 中仅为 CPU 或需自写 Metal 实现 |

**结论**：Core ML 可作为 **Real-ESRGAN / Real-CUGAN 的候选 GPU/ANE 后端**并行验证；**RIFE 不应押注 Core ML GPU**，除非自行验证 iOS 17/18+ 上 `resample` 的 GPU 支持已修复，或把 warp 拆成 Core ML 卷积 + 自定义 Metal warp 的混合方案（此时已接近 ncnn 的实现复杂度）。

### 3.3 验证 GPU 是否真正参与的方法（必须执行）

1. `MLComputePlan`（iOS 17+）：对编译后的 `.mlmodelc` 枚举每个算子的 `supportedComputeDevices` 与 preferred device，并对比 `.cpuOnly` / `.cpuAndGPU` / `.cpuAndNeuralEngine` / `.all` 四种 `MLComputeUnits`。
   - 注意：`apple/coremltools#2757` 记录了向 `MLComputePlan.load_from_path()` 传未编译 `.mlpackage` 会触发不可捕获的 `SIGABRT`，必须传 `.mlmodelc`。
2. Xcode Instruments → **Core ML Instrument**：查看各子图实际执行设备与时间；任何 CPU 段即视为未满足 GPU 优先。
3. 数值校验：与桌面 Video2X 同一输入帧的输出逐像素对比（PSNR/最大误差），防止「跑在 GPU 但结果错误」。

---

## 4. ncnn + Metal 移植可行性

### 4.1 关键事实澄清：没有原生 Metal 后端

- `Tencent/ncnn` 的 `CMakeLists.txt` 中**不存在** `NCNN_METAL` / `COREML` 选项；唯一 GPU 计算后端是 `NCNN_VULKAN`。
- ncnn 官方 CI（`.github/workflows/ios.yml`）以 `-DNCNN_VULKAN=ON` 构建 iOS arm64 / 模拟器；官方 Release 提供 `ncnn-ios-vulkan.zip`、`ncnn-apple-vulkan.zip`（最新 20261020，XCFramework 含 iOS + Simulator + macOS 等，arm64/arm64e/x86_64）。
- 在 iOS 上，Vulkan 由 **MoltenVK（Apache-2.0）** 实现，底层调用 Apple **Metal** compute；MoltenVK 在 `vkCreateShaderModule()` 时把 SPIR-V 运行期转换为 MSL（SPIRV-Cross）。
- 所以「ncnn + Metal」的准确含义是：**ncnn Vulkan 后端 → MoltenVK → Metal GPU compute**。它确实使用 GPU/Metal，但经过一层转译。

### 4.2 已知 iOS 坑与官方修复

- `Tencent/ncnn#6082`（2025-05）：iOS 开启 `use_vulkan_compute=true` 时，Metal 校验报 `threadsPerThreadgroup ... must be multiples of 32`（如 8×3=24、4×4=16）。nihui 于 2025-06-09 修复（commit `8a2eab1`），并发布 **20250916** 版本；release notes 明确「修复 localsize 非 subgroupsize 倍数的 Vulkan validation error；总是将 localsize 设为 subgroupsize 的整数倍」。**因此 iOS 版 ncnn 必须选用 ≥ 20250916 的版本，推荐最新 20261020。**
- 首次编译管线开销：MoltenVK 的 SPIR-V→MSL 转换在首次使用时发生，可能导致首帧卡顿；官方建议用 `vkGetPipelineCacheData()` / `vkCreatePipelineCache()` 把 MSL 形式持久化，后续启动直接加载（MoltenVK Runtime User Guide「Shader Loading Time」）。
- Metal 与 Vulkan 互操作：MoltenVK 提供 `VK_EXT_external_memory_metal`、`VK_EXT_metal_objects`（以及 `VK_EXT_external_memory_host`），使 `CVPixelBuffer/IOSurface → MTLTexture → VkImage` 的零拷贝/低拷贝桥接在技术上可行；但 ncnn 默认 `VkMat` 与 `ncnn::Mat` 间仍需显式上传/下载，**必须自己写 Metal/Vulkan 桥接层**才能接近 Video2X 文档所声称的「帧尽量留在 GPU」。

### 4.3 直接复用 Video2X 模型的优势

- Video2X 的模型本来就是 ncnn `.param/.bin` + 自定义 Vulkan compute shader（`rife.Warp`、`rife_v4_timestep`、`rife_preproc/postproc`、`rife_*_tta_avg` 等）。
- 在 iOS 上用 ncnn + MoltenVK 时，这些 **SPIR-V shader 与模型权重可直接复用**（仍需针对 iOS MoltenVK 的 subgroup/localsize、fp16 行为做数值与兼容性验证），避免 Core ML 的 `rife.Warp` 难题。
- 需自行用 C++/Objective-C++ 桥接文件（`.mm`）把 `libvideo2x`/`librife_ncnn_vulkan` 的推理核心封装给 Swift 调用；**只移植推理与前后处理算法，不复制 Video2X 的 AGPL 工程代码与 FFmpeg 管线**。

---

## 5. GPU 优先方案（分层决策，待阶段二实测定型）

| 优先级 | 方案 | 适用模型 | GPU 路径 | 验证手段 |
|---|---|---|---|---|
| 主选 | **ncnn iOS Vulkan (≥20261020) + MoltenVK** | RIFE v4.26（必选）、Real-ESRGAN、Real-CUGAN 兜底 | Vulkan compute → MoltenVK → Metal | Xcode Metal System Trace 捕获 `MTLComputeCommandEncoder`；逐层计时；`ncnn::get_gpu_device()` 确认设备 |
| 并行评估 | **Core ML（`.mlmodelc` + `cpuAndGPU` / `all`）** | Real-ESRGAN animevideov3、Real-CUGAN up2x | Core ML GPU / ANE | `MLComputePlan` + Core ML Instrument + 数值对齐 |
| 备选 | **纯 Metal Compute Shader（MPS / 自定义 MSL）** | Anime4K、YUV↔RGB 转换、Tile 拼接、warp 算子 | 直接 Metal | Metal System Trace |
| 可选加速 | Neural Engine | 仅对 Core ML 中证实可稳定跑 ANE 的卷积子图 | ANE | `cpuAndNeuralEngine` 与 `all` 对比；注意 ANE 精度风险 |
| 禁止 | 默认 CPU 推理 | — | — | 若某模型被迫 CPU，必须在阶段二报告中明确标注并重新设计算子，不得默认放行 |

**零拷贝/低拷贝数据路径建议（需验证）**：`AVAssetReader` 输出 `CVPixelBuffer`(NV12, IOSurface) → `MTLTexture` 做 YUV→RGB float 的 Metal compute → 通过 `VK_EXT_external_memory_metal` 导入为 `VkImage`/`VkBuffer` 供 ncnn `VkMat` 使用 → 输出 `VkImage` → `MTLTexture` → `CVPixelBuffer`(NV12) → `AVAssetWriter`。若桥接成本过高，退化为「Metal 预处理 + `ncnn::Mat` 上传」并实测 CPU↔GPU 拷贝占比。

**模型顺序（模式 C）**：Video2X 无串联实现，需自行设计。默认按需求文档采用 **SR → RIFE**（先提分辨率再补帧，输出画质更稳，但 RIFE 在高分辨率上计算量激增）；阶段二/四应实测 **RIFE → SR** 的耗时与画质，并把顺序做成可切换选项而非写死。

---

## 6. iPhone 15 Pro / A17 Pro 性能与系统风险

> 以下均为**风险清单与验证方法**，不是实测成绩。阶段二必须在真机产出可复现数据后方可下结论。

| 风险 | 具体表现 | 缓解与验证 |
|---|---|---|
| **持续 GPU 负载导致热降频** | A17 Pro 无主动散热；4K 超分 + 120fps 补帧为最坏场景，长时间处理可能触发 `ProcessInfo.thermalState` 升级与 GPU 降频 | 每 N 帧记录 `thermalState`、单帧推理耗时曲线；提供分辨率/倍率/TTA 降级提示；不做无限后台 |
| **内存压力与 Jetsam** | 4K 输出、8 方向 TTA、RIFE 多份 flow 张量、MoltenVK 堆与 staging buffer 叠加；Video2X 的 tilesize 依赖桌面 Vulkan `heap_budget`，在 iOS 上不适用 | 按 `os_proc_available_memory` / `MTLDevice.recommendedMaxWorkingSetSize` / `didReceiveMemoryWarning` 动态缩 tile；关闭 TTA；逐帧释放 `VkMat` 与 allocator；用 Xcode Memory Gauge 测峰值 |
| **SPIR-V→MSL 首帧卡顿** | MoltenVK 运行期转译大量 shader | 预编译并随 App 附带 pipeline cache（实测体积与命中率） |
| **CPU↔GPU 数据拷贝** | Video2X 桌面版 `AVFrame→BGR24→ncnn::Mat` 全 CPU 拷贝，4K 时带宽成为瓶颈 | 采用第 5 节的 IOSurface/Metal 桥接，并用 Instruments 对比拷贝耗时占比 |
| **Core ML 静默 CPU 回退** | `.all` 不保证 GPU/ANE；`resample` 已有 CPU 回退记录 | 强制 `MLComputePlan` 校验 + Core ML Instrument；不通过则不采用 |
| **FP16 数值偏差** | ncnn Vulkan `fp16_storage` + MoltenVK、Core ML FP16 `resample` 均可能与桌面参考输出不一致 | 建立「同一输入帧 → 桌面 Video2X 输出 vs iOS 输出」的 PSNR/像素误差基准，先过数值关再谈速度 |
| **后台执行限制** | iOS 不允许多分钟无限期后台 GPU 计算；`BGProcessingTask` 为尽力而为且可能被系统终止 | 明确限定前台处理为主；评估 `BGProcessingTask` 作为断点续传能力，不假定能跑完长视频 |
| **音画同步与分数帧率** | 29.97/59.94 fps、B 帧、音频 AAC 透传、PTS 重算 | 用 `CMTime` 精确构造每帧时间戳；准备 29.97/30/59.94/60 多组样本验证；音频透传失败则回退重编码 |
| **IPA 体积与下载** | 全量模型 575.16 MiB | 首版只内置精简模型集；其余模型可按需下载（但需求要求「不上传视频」，下载模型不违反，需产品确认） |
| **RIFE v4 计算密度** | 单插值帧 5 次 flownet；30→120fps 时每源帧 15 次 | 优先实测 30→60fps；120fps 作为高负载档位，配合 tile/TTA 开关 |

---

## 7. 模型大小与 IPA 体积预估

### 7.1 精确模型体积（来自 GitHub Trees API 字节数）

| 分组 | 体积 |
|---|---:|
| RIFE 全部 14 个版本目录 | **473.72 MiB** |
| Real-ESRGAN 全部 7 个 `.bin/.param` 对 | **53.39 MiB** |
| Real-CUGAN 全部 18 个 `.bin/.param` 对 | **44.96 MiB** |
| Anime4K 全部 7 个合并 GLSL | **3.09 MiB** |
| **Video2X `models/` 全量** | **575.16 MiB** |

参考：Video2X 6.4.0 Windows 发行包 zip 为 196.99 MiB（CLI）/ 227.58 MiB（Qt6 GUI），因仅附带 RIFE v4.6 / v4.25 / v4.26（约 31.9 MiB）及 Qt/FFmpeg/ncnn DLL。

### 7.2 推荐首版内置模型集与 IPA 预估

| 组件 | 内容 | 体积 |
|---|---|---:|
| RIFE | `rife-v4.26`（flownet） | 10.90 MiB |
| Real-ESRGAN | `realesr-animevideov3` x2/x3/x4 | 3.58 MiB |
| Real-CUGAN | `models-se/up2x-no-denoise` | 2.46 MiB |
| Anime4K | `anime4k-v4-a+a.glsl` + `anime4k-v4-c.glsl` | 0.55 MiB |
| **模型小计** | | **≈ 17.5 MiB** |
| 引擎与 App | ncnn arm64 Vulkan 静态库 + MoltenVK XCFramework + Swift 二进制 + 资源（**待实际编译测量**） | 约 15–30 MiB（估算） |
| **IPA（zip 压缩后，权重压缩率通常很低）** | | **约 35–55 MiB（估算，非实测）** |

若按「阶段二全部模型对比」内置 RIFE v4.26 + v4.6 + Real-ESRGAN animevideov3/generalv3 + Real-CUGAN models-se 2x/4x，模型约 35–45 MiB，IPA 估算 55–80 MiB。**禁止把 575.16 MiB 全量 `models/` 直接打包进 IPA。**

---

## 8. 推荐开发顺序（对原计划的修正）

基于以上发现，建议把原「阶段二 GPU 推理验证」拆成 **先搭最小benchmark、再定后端**，避免一上来就写完整视频管线却在推理层返工：

| 顺序 | 阶段 | 关键动作 | 通过标准（可量化、真机） |
|---|---|---|---|
| 1 | **阶段一（本次）** | 源码/模型/许可证/可行性分析 | 本报告通过评审；确认不引入 AGPL 与 FFmpeg |
| 2 | **阶段二 A：推理基准 App** | 最小 SwiftUI 基准工程：ncnn iOS Vulkan(≥20261020)+MoltenVK，单图加载 1 个模型，含 pipeline cache；并行用 coremltools 转 Real-ESRGAN animevideov3-x2 与 Real-CUGAN up2x | 在 iPhone 15 Pro 上输出每个模型的 CPU/GPU/ANE 逐项耗时、峰值内存、`thermalState`、Metal System Trace / `MLComputePlan` 截图、与桌面 Video2X 输出的像素误差；**未达 GPU 实跑的后端直接淘汰** |
| 3 | **阶段二 B：RIFE 专项** | 复用 `rife.Warp` Vulkan shader 与 `rife-v4.26` flownet；验证 timestep 张量与 5 次迭代推理；单独测试 Core ML `resample` 在 iOS 17/18 上是否仍 CPU 回退 | 输出中间帧与桌面参考一致；确认 GPU 执行；记录 30→60 / 30→120 单帧耗时与热降频曲线 |
| 4 | **阶段三：最小可行 App** | 图片补帧 + 图片超分，SwiftUI 展示原图/结果/耗时 | 两个模型真机本地跑通，无模拟推理 |
| 5 | **阶段四：视频管线** | AVAssetReader → Metal/IOSurface 桥接 → Tile 推理（prepadding/重叠融合）→ AVAssetWriter + 音频 + CMTime 时间戳；实现取消与进度；对比 SR→RIFE 与 RIFE→SR | 30→60/120fps、480P→1080P 等目标组合产出真实 MP4；音画同步、无分块接缝、长视频不 OOM |
| 6 | **阶段五：UI 与 Anime4K** | 模型选择、参数、进度/资源监控、导出/相册/分享；Anime4K 选 1–2 个模式转写 MSL（或评估 libplacebo+MoltenVK 的体积/LGPL 代价） | Anime4K 模式在 Metal 上实测加速，结果可复现 |
| 7 | **阶段六：云端编译** | GitHub Actions `macos-*` runner，Secrets 管理签名材料，导出 IPA + Artifacts，检查包内模型与第三方许可证文件 | 产出可被全能签重签名的 IPA |
| 8 | **阶段七：真机验收** | 长视频、温度、内存、画质、速度完整测试报告 | 全部指标来自真机实测 |

---

## 9. 阶段一尚未验证、必须在阶段二实测的问题

1. ncnn 20261020 iOS Vulkan + MoltenVK 在 A17 Pro 上跑 `rife-v4.26` / `realesr-animevideov3-x2` / `realcugan-up2x-no-denoise` 的实际单帧耗时与峰值内存。
2. Core ML 转换后的 Real-ESRGAN / Real-CUGAN 在 `.cpuAndGPU` / `.cpuAndNeuralEngine` / `.all` 下的 `MLComputePlan` 设备分配与数值误差。
3. iOS 17/18/26 上 Core ML `resample`（grid_sample）是否已支持 GPU/ANE，以及 FP16 精度问题是否仍存在。
4. `CVPixelBuffer/IOSurface → MTLTexture → VK_EXT_external_memory_metal` 桥接在 ncnn 中能否稳定工作及收益。
5. 热降频拐点、后台任务实际可用时长、音频 AAC 透传成功率。
6. Real-CUGAN 权重用于商业分发时的授权确认结果。

---

## 附录：主要信息来源

- Video2X 源码：`https://github.com/k4yt3x/video2x`（`README.md`、`NOTICE`、`CMakeLists.txt`、`src/*.cpp`、`tools/video2x/src/argparse.cpp`、`scripts/download_merge_anime4k_glsl.py`、GitHub Trees API 字节数）
- 模型与上游实现：`https://github.com/hzwer/ECCV2022-RIFE`、`https://github.com/nihui/rife-ncnn-vulkan`（`src/rife.cpp`、`src/warp.cpp`）、`https://github.com/xinntao/Real-ESRGAN`、`https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan`、`https://github.com/bilibili/ailab/tree/main/Real-CUGAN`、`https://github.com/nihui/realcugan-ncnn-vulkan`、`https://github.com/bloc97/Anime4K`
- iOS GPU 栈：`https://github.com/Tencent/ncnn`（`CMakeLists.txt`、`.github/workflows/ios.yml`、release 20250916 / 20261020、issue #6082）、`https://github.com/KhronosGroup/MoltenVK`（`Docs/MoltenVK_Runtime_UserGuide.md`、`wiki/vulkan-driver-loader`）
- Core ML：`https://github.com/apple/coremltools`（MIL `iOS15` op 定义、issues #1875 / #2068 / #2757）
