# VEnhance-ZDY · 本地 AI 视频增强 App

原生 Swift + Objective-C++ + Metal 实现，参考 Video2X 的开源算法与模型，但**不复制 Video2X 的 C++ 源码或 AGPL 资产**。所有视频处理在 iPhone 本地完成，不上传视频、不调用任何第三方 AI API；唯一的对外网络请求是启动/刷新时拉取本仓库的 `whitelist.json` 做设备白名单校验（详见下方「设备白名单授权」）。

目标设备：iPhone 15 Pro / A17 Pro（iOS 17+）。App 显示名 `VEnhance ZDY`，Bundle Identifier `com.venhance.zdy.app`；图标资源位于 `VEnhance-ZDY/Resources/Assets.xcassets/AppIcon.appiconset/`（可用 `Tools/build_appicon.py` 从源图重新生成）。

## ⬇️ 点击下载 IPA

**👉 [点击直接下载 `VEnhance-ZDY.ipa`](https://github.com/zhu-dongyang/VEnhance-ZDY/releases/download/latest-build/VEnhance-ZDY.ipa)**（约 20.5 MiB · core 模型集 · unsigned，免登录）

[![Download IPA](https://img.shields.io/badge/Download-VEnhance--ZDY.ipa-2ea44f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/zhu-dongyang/VEnhance-ZDY/releases/download/latest-build/VEnhance-ZDY.ipa)

- 链接固定指向 [`latest-build` Release](https://github.com/zhu-dongyang/VEnhance-ZDY/releases/tag/latest-build)：`main` 分支每次编译成功后，工作流会自动把最新 IPA 覆盖上传到该 Release，下载地址永远不变。
- **历史版本全部保留**：每次 `core + unsigned` 构建成功还会另行发布一个不可变版本（tag 形如 `build-20261223-16`，资产名 `VEnhance-ZDY-build-20261223-16.ipa`，说明里带 SHA-256 / commit / run 链接），可在 [Releases 列表](https://github.com/zhu-dongyang/VEnhance-ZDY/releases) 随时下载回退。
- 下载后需用 **全能签** 等工具重签名，再安装到 iPhone，步骤见 [构建与安装说明](docs/构建与安装说明.md)。
- 需要 `balanced` / `all` 模型集时，请在 [Actions](https://github.com/zhu-dongyang/VEnhance-ZDY/actions) 手动触发 **Build iOS IPA** 并从 Artifacts 下载（不会覆盖上面的 core 安装包）。

## 🔐 设备白名单授权

App 默认**锁定核心功能**（开始处理、GPU 基准），只有设备码出现在仓库根目录 [`whitelist.json`](whitelist.json) 的 `devices` 列表中才能使用；白名单完全在线管理，改完文件无需重新打包。

**授权流程**

1. 安装并打开 App，首页「设备授权」卡片会显示本机**设备码**（`identifierForVendor`，同一签名证书下稳定），点「复制」。
2. 在 GitHub 网页端（手机浏览器即可）打开 [`whitelist.json`](https://github.com/zhu-dongyang/VEnhance-ZDY/blob/main/whitelist.json) → 点右上角铅笔编辑 → 在 `devices` 数组里加一行并提交：
   ```json
   { "id": "在这里粘贴设备码", "note": "张三 iPhone 15 Pro", "expiresAt": null }
   ```
3. 回到 App 点「刷新授权」（或把 App 切回前台），状态变为「已授权 · 有效期至 …」即可开始处理。`raw.githubusercontent.com` 一般数秒内生效；若网络较慢会自动尝试 jsDelivr 镜像。

**`whitelist.json` 字段**

| 字段 | 说明 |
|---|---|
| `enabled` | `false` 时所有设备一律拒绝（全局开关 / 紧急停用） |
| `message` | 未授权时 App 显示的提示文案（可选） |
| `devices[].id` | 设备码；大小写、横线、空格都会被忽略，粘贴原样即可 |
| `devices[].note` | 备注（可选，如使用者姓名 / 机型） |
| `devices[].expiresAt` | 到期时间（可选，`"2027-01-01"` 或 ISO8601）；过期后自动拒绝 |

**行为与边界**

- 只有在 `main` 分支修改 `whitelist.json` 才会生效；该文件在 `paths-ignore` 中，改白名单不会触发重新编译。
- 判定策略为 fail-closed：从未成功拉取过白名单时（无缓存且离线）拒绝使用；曾成功拉取过则离线时沿用上次缓存的名单。
- 管理约定：白名单是**客户端软性门槛**（unsigned IPA 本身可被改包，无法抵御逆向）。若需要强授权，应改为服务端校验或对白名单做非对称签名，当前版本不包含这些。
- 隐私：App 不会上传设备码或任何视频，设备码只由你手动发给管理员；`whitelist.json` 是公开文件，请只填设备码，不要写入手机号等敏感信息。

## 技术路线（GPU 优先）

| 模块 | 实现 |
|---|---|
| 推理引擎 | **ncnn 20261020 iOS Vulkan + MoltenVK v1.4.2 → Metal Compute**（含 iOS Metal threadgroup 修复） |
| RIFE v4.26 | 5 次 flownet 推理的 4 轮光流迭代 + 最终合成；自定义 `rife.Warp` 双线性 warp 算子（CPU + SPIR-V/Metal） |
| Real-ESRGAN / Real-CUGAN | ncnn Vulkan 分块推理（prepadding + 动态 tile + feather 重叠融合 + 可选 8 方向 TTA） |
| Anime4K 风格增强 | 独立编写的 Metal Compute Shader（MSL），非 GLSL 直译 |
| 视频管线 | AVAssetReader / AVAssetWriter + CMTime 精确时间戳 + 音频透传 |
| 可选评估 | Core ML `.mlmodelc` + `MLComputePlan` 设备分配校验（不假定 GPU 参与） |

**重要**：阶段一分析已确认 ncnn 没有原生 Metal 后端，iOS GPU 路径是 `ncnn Vulkan → MoltenVK → Metal`。所有 GPU 参与结论必须由 Metal System Trace / `MLComputePlan` 真机实测确认，不凭配置推断。

## 目录结构

```
VEnhance-ZDY/
├── App/                  SwiftUI 入口与 Info.plist
├── Views/                首页、模型选择、处理进度、导出、GPU 基准、许可
├── ViewModels/           状态与任务编排
├── Models/               配置、视频元信息、基准结果
├── Services/             导入、解码、编码、Core ML 校验
├── Core/                 管线、帧处理、模型管理、热/内存监控
├── Native/               ObjC++ ncnn 桥接、rife.Warp 自定义层、Metal Bridge
│   └── Shaders/          Anime4K.metal（独立 MSL）
└── Resources/Models/     由 Tools/fetch_models.py 下载（不入库）
Tools/                    模型/依赖下载、Core ML 转换、工程与 IPA 校验
.github/workflows/        macOS Runner 云端编译与 IPA 导出
scripts/                  签名导出选项
阶段一_Video2X源码分析与iOS兼容性报告.md
```

## 本地准备（仅下载与校验，Windows/macOS 均可运行）

```bash
python3 Tools/fetch_vendor.py                 # 下载 ncnn iOS Vulkan + MoltenVK（已固定版本）
python3 Tools/fetch_models.py --set core      # 17.47 MiB 核心模型集
python3 Tools/fetch_models.py --set balanced  # 94.73 MiB 高画质模型集（可选）
python3 Tools/fetch_models.py --set balanced --verify
python3 Tools/validate_project.py
```

## 云端编译 IPA

1. 将本目录推送到 GitHub 仓库。
2. 在 Actions 中运行 **Build iOS IPA**，选择：
   - `model_set`: `core`（约 40–55 MiB IPA，最适合全能签）/ `balanced`（约 110–125 MiB）/ `all`（全量模型，约 600 MiB，不建议全能签）
   - `signing_mode`: `unsigned`（**推荐，直接供全能签重签名**）或 `certificate`（需在 Secrets 配置 `CERTIFICATE_P12_BASE64`、`CERTIFICATE_PASSWORD`、`PROVISIONING_PROFILE_BASE64`、`KEYCHAIN_PASSWORD`）
3. 从 Artifacts 下载 IPA，或直接使用上方「点击下载 IPA」的固定链接（`core` + `unsigned` 的成功构建会自动发布到 `latest-build` Release，同时另存一份 `build-YYYYMMDD-<run>` 历史版本）。Workflow 会自动校验包内是否包含所需模型、主可执行文件、`Assets.car`（App 图标）与编译后的 Metal 库；`ncnn` / `glslang` / `openmp` / `MoltenVK` 为静态链接，不会单独出现在 `Frameworks/`。Runner 默认 `macos-15-intel`（可在 `runner_label` 输入中切换）。

详细的全能签安装步骤见 `docs/构建与安装说明.md`。

## 阶段状态与真实性声明

- **阶段一（已完成）**：Video2X 6.4.0 源码、模型版本、权重来源、许可证与 iOS 兼容性分析，见 `阶段一_Video2X源码分析与iOS兼容性报告.md`。
- **本次交付**：完整工程源码、真实推理实现、模型/依赖获取工具链、云端编译配置与真机基准界面。
- **尚未执行**：Xcode 编译与 iPhone 15 Pro 真机运行（当前开发环境为 Windows，无 Xcode / 真机）。**不存在任何模拟推理或虚构的 GPU 耗时数据**；App 内「GPU 基准」页输出的所有数字均来自真机实际调用。

## 许可证

见 `LICENSES.md` 与 App 内「许可」页。特别注意 Real-CUGAN 权重未随上游提供独立授权文件，商业分发前需向作者确认。
