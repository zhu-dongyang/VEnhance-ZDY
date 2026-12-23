# 许可证与版权声明

本 App 为独立开发的原生 Swift / Objective-C++ / Metal 实现，**不复制 `k4yt3x/video2x` 的任何 C++ 源码、CMake 工程或 Vulkan shader**，因此不构成 Video2X (AGPL-3.0) 的派生作品。模型权重按各自上游来源单独取得并保留其版权与许可声明。

## 一、开源组件

| 组件 | 来源 | 许可证 | 用途 |
|---|---|---|---|
| ncnn 20261020 (iOS Vulkan) | Tencent/ncnn | BSD-3-Clause | 神经网络推理引擎 |
| MoltenVK v1.4.2 | KhronosGroup/MoltenVK | Apache-2.0 | Vulkan → Metal 转译层（GPU 计算实际执行路径） |
| glslang / SPIRV-Cross | 随 ncnn.framework 提供 | Apache-2.0 / BSD-3-Clause | GLSL 编译 |
| RIFE 算法与权重 | hzwer/Practical-RIFE、hzwer/ECCV2022-RIFE | MIT (Copyright Megvii Inc.) | AI 视频补帧 |
| Real-ESRGAN 算法与权重 | xinntao/Real-ESRGAN | BSD-3-Clause | AI 超分辨率 |
| Real-CUGAN 算法 | bilibili/ailab/Real-CUGAN | MIT (Copyright (c) 2022 bilibili) | 动画超分/降噪 |
| Anime4K 算法与 GLSL | bloc97/Anime4K | MIT (Copyright bloc97) | 动画增强参考算法 |
| XcodeGen | yonaskolb/XcodeGen | MIT | 构建时生成 Xcode 项目（不打包进 App） |

## 二、模型权重说明

- `rife-v4.26` / `rife-v4.25-lite` 权重：源自 `hzwer/Practical-RIFE`（README 明确声明链接内容与其项目同属 MIT 许可），ncnn 格式由社区转换。本工程仅下载权重数据文件，不复制 Video2X 源码。
- `realesr-animevideov3`、`realesrgan-plus(-anime)`、`realesr-generalv3(-wdn)`：源自 `xinntao/Real-ESRGAN` 的 ncnn 转换版（BSD-3-Clause / 转换项目 MIT）。
- `realcugan models-se / models-pro`：源自 `bilibili/ailab/Real-CUGAN`。**代码为 MIT，但仓库未随权重提供独立权重许可证文件。** 若用于商业分发，请先向作者确认权重授权条款。本工程默认仅供本地个人使用与技术研究。
- Anime4K GLSL（仅用于基准对照与算法研究；App 内增强算子为独立编写的 Metal Shader，非 GLSL 直译）：MIT。

## 三、保留的版权声明

- ncnn — Copyright (c) 2017-2026 Tencent and contributors, BSD-3-Clause.
- MoltenVK — Copyright (c) 2019-2026 The Khronos Group Inc. and MoltenVK contributors, Apache-2.0.
- RIFE — Copyright (c) 2020-2024 Megvii Inc., MIT.
- Real-ESRGAN — Copyright (c) 2020 Xintao Wang et al., BSD-3-Clause.
- Real-CUGAN — Copyright (c) 2022 bilibili, MIT.
- Anime4K — Copyright (c) 2019-2024 bloc97, MIT.

完整许可证全文随 App 的「关于 / 许可证」页面与 `VEnhance-ZDY/Resources/Licenses/` 附带。

## 四、明确不引入的依赖

- **FFmpeg / libplacebo**：不引入。iOS 端使用 AVFoundation / VideoToolbox 完成解码、编码与音频处理，避免 LGPL-2.1 / GPLv2 义务。
- **Video2X 源码**：不引入。
