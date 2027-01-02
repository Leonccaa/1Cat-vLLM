<pre align="center">
 ▄    ▄    ▄   ▄▄       ▄  ▄▄▄  ▄▄▄▄▄
█▀█▄▄█▀█  ▀█  █▀ ▀ ▄▄  ▄█▄ █  █   █&#32;&#32;
█  &gt;_  █   █  █    ▄▄█  █  █▀█    █&#32;&#32;
▀▄▄▄▄▄▄▀  ▄█▄ ▀▄▄▀ █▄█  ▀▄ █ ▀▄   █&#32;&#32;
</pre>

<h1 align="center">1CatRT</h1>

<p align="center"><strong>迈向通用推理底座</strong></p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0"><img src="https://img.shields.io/badge/release-v2.1.0-1a7f37?style=flat-square" alt="1CatRT · v2.1.0"></a>
  <a href="https://1catai.com/results/2.1.0/"><img src="https://img.shields.io/badge/SM70-Tesla%20V100-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM70 · Tesla V100"></a>
  <a href="https://1catai.com/results/SM86/"><img src="https://img.shields.io/badge/SM86-RTX%203090-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM86 · RTX 3090"></a>
  <img src="https://img.shields.io/badge/CUDA-12.8-3d6b0b?style=flat-square" alt="CUDA 12.8">
  <a href="https://github.com/1CatAI/1CatRT/blob/v2.1.0/rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square" alt="MIT + NO CLAUDE (MITNC-1.0)"></a>
</p>

<p align="center">
  <a href="#加入社区"><img src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1%E7%BE%A4-YM__isi-087a51?style=flat-square&logo=wechat&logoColor=white" alt="微信交流群"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-%E5%AE%98%E6%96%B9%E7%A4%BE%E5%8C%BA-4854c5?style=flat-square&logo=discord&logoColor=white" alt="Discord 官方社区"></a>
</p>

1CatRT（原 1Cat-vLLM）是面向本地部署的原生推理引擎，目前重点优化 **NVIDIA Volta（SM70）** 和 **Ampere（SM86）**。从单卡对话、四卡并发编程到多节点 DeepSeek 柜机，应用都能通过同一套 API 接入。

**[v2.1.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0)** 新增 Mistral 5 Nano 95B、Muse-Glimmer 1.5 30B 和 RTX 3090 原生后端。V100 还可用 MiniMax H3 生成图像和带立体声的视频。推理使用 Rust 2024 和预编译 CUDA 内核，无需 Python、PyTorch、vLLM 或 Triton JIT。

- **Tesla V100 · SM70**　[安装或升级](#sm70-安装) · [1Cat Studio](#1cat-studio) · [千问四卡机](#千问四卡机) · [单卡与双卡](#单卡与双卡对照) · [DeepSeek 柜机](#deepseek-柜机)
- **RTX 3090 · SM86**　[源码构建](#sm86-源码构建) · [双卡 256K 实测](#rtx-3090-双卡) · [专项报告](https://1catai.com/results/SM86/)

[实测概览](#实测概览) · [四卡新模型](#四卡新模型) · [MiniMax H3](#minimax-h3) · [引擎架构](#引擎架构) · [启动命令生成器](https://1catai.com/results/2.1.0/#sec-cmd) · [加入社区](#加入社区)

<a name="no-anthropic"></a>

## 🚫 No Anthropic

一猫相信，人工智能的进步应当建立在开放、平等和互惠的基础之上。

Anthropic 多次主张加强对华芯片出口管制，其 CEO 甚至断言，没有美国芯片，中国就无法训练出比美国更强的 AI 模型。[（原文）](https://www.anthropic.com/news/position-open-weights-models)

我们反对这种谬论，更反对一边享受开源社区的成果，一边以安全为名打压中国开源生态的做法。

因此，1CatRT 正式采用 [MIT + NO CLAUDE（MITNC-1.0）协议](LICENSE)，拒绝向 Anthropic 及其关联实体授予使用许可。

✅ **普通 Claude 和 Claude Code 用户不受影响。** 其他未被排除的个人、企业及科研机构仍可按协议免费使用、二次开发和商用。

🌍 **技术应当属于所有愿意共同推动它进步的人。**<br>
🔥 **星星之火，可以燎原。**

🐱 一猫之下 · 1CatAI · 🔗 [1CatRT](https://github.com/1CatAI/1CatRT) · [许可说明](#项目许可)

## 实测概览

| 硬件 | 工作负载 | 代表性实测 |
| --- | --- | --- |
| [4 × V100 32 GB](#千问四卡机) | Qwen4-35B-A3B NVFP4 · DFlash2 | 8K 输入，16 路合计 **4,442 tok/s** |
| [4 × V100 32 GB](#四卡新模型) | Mistral 5 Nano 95B · 内置 MTP | 24 路代码生成合计 **2,059 tok/s** |
| [4 × V100 16 GB](#千问四卡机) | Qwen4 NVFP4 · DFlash2 环形缓存 | [早期 V2 实测](https://github.com/1CatAI/1CatRT/pull/1900)可容纳 **两路 512K** |
| [12 × V100 32 GB](#deepseek-柜机) | DeepSeek-V4.1-Flash · 三节点 | 1K 输入，8 路合计 **393.8 tok/s** |
| [16 × V100 32 GB](#deepseek-柜机) | DeepSeek-V4.1-Flash · 四节点 | 512K 窗口，32 路合计 **1,347.9 tok/s** |
| [2 × RTX 3090 48 GiB](#rtx-3090-双卡) | Qwen4 FP8 · NVLink | 256K 输入，单路基础解码 **159.3 tok/s**，DFlash2 **471.4 tok/s** |

[2.1.0 交互报告](https://1catai.com/results/2.1.0/) · [SM86 专项报告](https://1catai.com/results/SM86/) · [硬件演示](#实机演示) · [质量验收](#质量验收)

并发吞吐是所有请求的输出总和。KV 容量表示缓存池能容纳的 token 总数，单个请求仍受模型窗口限制。

## 快速开始

安装 **v2.1.0** 时，V100 使用 [SM70 发行包](#sm70-安装)，RTX 3090 使用 [SM86 源码构建](#sm86-源码构建)。V100 也可通过 [1Cat Studio](#1cat-studio) 部署向导提供的版本。

### SM70 安装

以下命令独立安装 **1CatRT v2.1.0（仅限 SM70）**。**Ubuntu 22.04 / 24.04（x86_64）** 需要兼容 CUDA 12 的 NVIDIA 驱动。默认包自带 CUDA 运行库，安装脚本会校验压缩包的 SHA-256。

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.1.0
onecat --version
onecat doctor
```

**从 2.0.x 升级**　C ABI 已升至 [`20400`](csrc/core/include/onecat/types.h#L16)。用同一发行包成对更新 `onecat` 和 `lib1cat_sm70.so`，再运行 `onecat doctor` 确认加载的库。模型权重需单独准备。

[Ubuntu 安装包 .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt_2.1.0_amd64.deb) · [便携包 .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt-2.1.0-linux-x86_64-sm70.tar.gz) · [校验值](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/SHA256SUMS) · [柜机多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155)

[V100 启动命令生成器与 2.1.0 实拍报告](https://1catai.com/results/2.1.0/#sec-cmd) · [下载 v2.1.0 离线报告](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/report-2.1.0.html)

<details>
<summary><strong>在四张 V100 上启动千问 4，发送第一条消息</strong></summary>

### 启动千问

`--model` 需传入**本地权重路径**（Hugging Face Safetensors 目录、GGUF 文件或已打包 `.1cw` 目录），引擎不会自动从线上拉取仓库名。先下载 [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 完整权重，再修改下方路径。首次打包会在 `~/.cache/1cat/packs` 生成 `.1cw` 缓存，请预留 **源权重大小 + 2 GiB** 的磁盘空间。

**4 × 16 GB · 使用模型自带的 MTP，无需额外的草稿权重**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB 或 4 × 16 GB · 使用 DFlash2**，另行准备 [DFlash2 草稿权重](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)。两种启动方式任选其一。

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --kv-codec int8 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### 发送第一条消息

在同一台机器上打开另一个终端。就绪接口返回 `"ready": true` 后，即可通过 OpenAI 兼容接口对话。

```bash
curl -fsS http://127.0.0.1:18000/ready &&
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "用一句话解释张量并行。"}],
    "max_tokens": 256
  }'
```

</details>

<details>
<summary><strong>免 root 安装、精简包、Docker 与源码构建</strong></summary>

安装到用户目录时，将上面的 `sudo bash -s -- --version 2.1.0` 换成 `bash -s -- --version 2.1.0 --user`，并将 `~/.local/bin` 加入 `PATH`。已安装 CUDA 12 运行库的主机可追加 `--thin` 使用精简包。下载 Ubuntu 安装包后可执行 `sudo apt install ./1catrt_2.1.0_amd64.deb`。

**Docker** · 在 v2.1.0 源码根目录执行。

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.1.0 .
docker run --gpus all --ipc=host -p 127.0.0.1:18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.1.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4 --kv-codec int8
```

**源码构建** · 需要 CUDA Toolkit 12.8、CMake 3.20+、Ninja、GCC C++20 和 Rust 1.95.0。

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/1CatAI/1CatRT.git
cd 1CatRT

cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 8

export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
export PATH="$PWD/crates/target/release:$PATH"
onecat doctor
```

</details>

网关支持 OpenAI Chat Completions、Responses 和 Anthropic Messages。三种协议均可增量流式返回工具参数。Claude Code、Cursor 和 Open WebUI 可通过网关接入。OpenAI 兼容地址为 `http://127.0.0.1:18000/v1`，监控端点为 `/metrics`。另支持 MCP 和动态 LoRA。

### SM75 源码构建

v2.1.0 的安装包和标签不包含 Turing 后端。Turing 显卡（例如 Quadro RTX 8000）请从 `main` 分支构建 `lib1cat_sm75.so`：

```bash
git clone https://github.com/1CatAI/1CatRT.git
cd 1CatRT
cmake -S csrc/sm75 -B build/sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm75 --target 1cat_sm75 -j 8

export ONECAT_SM75_LIB_DIR="$PWD/build/sm75"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
./crates/target/release/onecat doctor
```

同一个 `onecat` 二进制同时支持两种架构。每个进程加载其所属流水线阶段第一块卡（`--devices`、`--pp-stage`）对应的库；未指定 `--devices` 时取第一块可见 GPU。同一阶段内的卡必须属于同一架构。

### SM86 源码构建

v2.1.0 的预编译包只含 SM70 后端。RTX 3090 用户请在 Linux x86_64 上准备 CUDA Toolkit 12.8、CMake 3.20+、Ninja、支持 C++20 的 GCC 和 Rust 1.95.0。

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/1CatAI/1CatRT.git
cd 1CatRT
cmake -S csrc/sm86 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm86 --target 1cat_sm86 -j 8
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
./crates/target/release/onecat doctor
```

确认 `doctor` 显示 `lib1cat_sm86.so`。启动服务时使用本次构建的 `./crates/target/release/onecat`，并保留 `ONECAT_SM86_LIB_DIR`。要复现[专项报告](https://1catai.com/results/SM86/)，请将源码切换至 [`ba4f7f6`](https://github.com/1CatAI/1CatRT/tree/ba4f7f6994e140d1fd1ac059b59037c57e85b9b9) 并重新构建两者。

### 1Cat Studio

[1Cat Studio](https://studio.1catai.com/) 是可选的本地 Web 工作台。Studio 管理模型、显卡和 API 密钥，1CatRT 负责推理。[Studio 1.0.2](https://github.com/1CatAI/1cat-studio/releases/tag/v1.0.2) 的安装向导提供 **1CatRT 2.0.1（SM70）**。

1. **安装工作台**　在已装 NVIDIA 驱动的 Ubuntu 22.04 / 24.04（x86_64）服务器上[下载并安装 Studio 的 .deb 包](https://studio.1catai.com/#download)。在局域网内打开 `http://<服务器IP>:8888`，按向导安装推理环境。
2. **启动模型**　安装包不含权重。可导入本地目录，或从[模型库](https://studio.1catai.com/#models)下载。以 **4 × V100 16 GB** 为例，选择 Qwen4-35B-A3B NVFP4，勾选四张卡，使用 MTP 启动。另备草稿权重后也可选 DFlash2。
3. **使用模型**　可直接对话，或在 DeepSeek Harness 中让本地 Agent 处理代码任务。要接入外部应用，在「服务」页创建 API Key，将 OpenAI 兼容客户端的地址设为 `http://<服务器IP>:8888/v1`。

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://studio.1catai.com/assets/agent-dsh-dark.png"><img src="https://studio.1catai.com/assets/agent-dsh-dark.png" alt="1Cat Studio 中的 DeepSeek Harness 本地代码任务与执行记录" width="100%"></a><br>
<sub>本地 Agent · 任务记录、首字延迟与生成速度</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://studio.1catai.com/assets/gpu-monitor.png"><img src="https://studio.1catai.com/assets/gpu-monitor.png" alt="1Cat Studio 的四卡 V100 监控面板" width="100%"></a><br>
<sub>多卡监控 · 每张卡的显存、功率与温度</sub>
</td>
</tr>
</table>

## 开发进展

[v2.1.0 发布说明](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · [157 个提交与 139 个合并 PR](https://1catai.com/results/2.1.0/#sec-prs) · [更新日志](CHANGELOG.md)

- **新模型**　[四卡 V100](#四卡新模型) 支持 Mistral 5 Nano 和 Muse-Glimmer 1.5。MiniMax H3 增加原生图像与音视频生成。
- **多轮会话**　[分层 Host KV](#host-kv) 用主机内存扩展缓存。调度器在生成期间滚动保存前缀状态，后续请求可以从更近的检查点继续。
- **工具调用**　三种协议共用增量解析器。参数边生成边发送，解析开销随输出长度线性增长。响应被强制截断时，网关会报告中断。
- **稳定性**　修复 mHC 同步、575.x 驱动内存拷贝和 cuBLAS 首次加载时的死锁。详见[版本记录](RELEASE.md)。

## 实机演示

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1J4khz5EQd/"><img src="docs/assets/demo/bilibili-BV1J4khz5EQd-s4n-qwen4.jpg" alt="一猫之下 S4N · 四卡 V100 本地运行千问 4" width="100%"></a><br>
<b>一猫之下 S4N · 四卡 V100 本地运行千问 4</b><br>
<sub><a href="https://www.bilibili.com/video/BV1J4khz5EQd/">▶ 哔哩哔哩 · 3:01</a></sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1yQk4z6Evw/"><img src="docs/assets/demo/bilibili-BV1yQk4z6Evw-qwen4-day0.jpg" alt="千问 4 首发适配 · 多路编程助手并发演示" width="100%"></a><br>
<b>千问 4 首发适配 · 多路编程助手并发演示</b><br>
<sub><a href="https://www.bilibili.com/video/BV1yQk4z6Evw/">▶ 哔哩哔哩 · 5:41</a></sub>
</td>
</tr>
</table>

以上视频为早期版本实机演示。当前文档的测试配置与吞吐数据见 [V2 四卡实测](#千问四卡机)。

## MiniMax H3

在 V100 上，`onecat image` 可生成图片，`onecat video` 可根据文字、参考图或视频生成 3–15 秒的有声视频。支持 TP2 和 TP4，无需 PyTorch 或 ComfyUI。

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://1catai.com/results/2.1.0/assets/h3-img-cat-1344.jpg"><img src="https://1catai.com/results/2.1.0/assets/h3-img-cat-1344.jpg" alt="MiniMax H3 在四张 V100 上生成的猫" width="100%"></a><br>
<sub>H3 Image · 1344 × 768 · 1.32 秒</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://1catai.com/results/2.1.0/#sec-h3"><img src="https://1catai.com/results/2.1.0/assets/h3-video-5s-768p-poster.jpg" alt="海边奔跑的金毛犬，点击打开 H3 音视频样片" width="100%"></a><br>
<sub><a href="https://1catai.com/results/2.1.0/#sec-h3">▶ 观看 5 段样片 · 32 kHz 立体声</a></sub>
</td>
</tr>
</table>

**Ref2VA 生成耗时** · 8 步 Turbo LoRA，含 32 kHz 立体声。生成 3 秒 480p 短片，四张 V100 用时 **18.25 秒**，与报告中的 RTX 3090 48 GB 相比提速 **2.05×**。

| 成片规格 | RTX 3090 48 GB | 2 × V100 32 GB | 4 × V100 32 GB |
| --- | ---: | ---: | ---: |
| 3 秒 · 864 × 480 | 37.4 秒 | 30.80 秒 | **18.25 秒** |
| 5 秒 · 1344 × 768 | 233.1 秒 | 207.14 秒 | **133.27 秒** |
| 8 秒 · 960 × 544 | 161.3 秒 | — | **97.04 秒** |

**H3 Image** · 四卡 32 GB 使用 6 步 INT8 生成上图。四卡 16 GB 可使用 [`--low-vram`](docs/h3-image.md) 保留量化权重。[权重、启动命令与样片](https://1catai.com/results/2.1.0/#sec-h3)

## 引擎架构

**一套服务接口，两套 CUDA 后端。** `onecat` 按设备架构[加载匹配的动态库](crates/onecat-sys/src/loader.rs)。切换 GPU 时，应用沿用原有请求格式，模型和调度器复用相同的 Rust 实现。

[![1CatRT 2.1.0 架构。Rust 调度模型与分层缓存，通过统一 C ABI 调用 V100 或 RTX 3090 后端。](docs/assets/1catrt-architecture-v2.1.zh-CN.svg)](docs/assets/1catrt-architecture-v2.1.zh-CN.svg)

- **[共享层](csrc/core)** 定义 C ABI，管理显存、CUDA Graph 与多卡通信。Rust 在加载权重前核对库版本，避免混用不兼容的算子。
- **[V100 · SM70](csrc/sm70)** 用 Volta Tensor Core 加速分块预填充，融合专家权重解码与矩阵乘法，减少 NVFP4 和 MXFP4 权重的重复读取。
- **[RTX 3090 · SM86](csrc/sm86)** 用 FlashAttention-2 预填充，解码时让多个线程块并行读取 QSA 选中的 KV 页。Qwen4 FP8 在 [256K 测试](https://github.com/1CatAI/1CatRT/pull/2088)中的基础解码从 **11.98 降至 6.28 毫秒/token**。

[发布审计](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0)覆盖 **2,668 个 SM70** 和 **1,173 个 SM86** 预编译内核，`max_lmem = 0 B`。

### Host KV

[分层缓存](docs/design/unified-tiered-host-kv.md)把频繁访问的 KV 块留在显存。默认按需分配主机内存，保存可复用的前缀状态。对支持稀疏注意力的模型，指定 `--hicache-gb` 后，主机内存还可存放正在生成的请求所需的 KV 块。

**四卡 Flash-Next 示例** · 4 × V100 32 GB，MTP5，分片 FP16 索引。仅用显存时可缓存 **93.8 万**个 token，分配 32 GiB 主机内存预算后总容量达 **206 万**，其中约 38 万留在显存。

```bash
onecat serve --model /models/Qwen3.8-Flash-Next-NVFP4 \
  --tp 4 --kv-codec int8 --mtp-steps 5 --qsa-index sharded-fp16 \
  --hicache-gb 32 --host 127.0.0.1 --port 18000
```

[另一组 24 路多轮测试](https://1catai.com/results/2.1.0/#sec-sm86-hostkv)中，启用两级前缀状态缓存后，第二轮命中率从 **6.36% 升至 99.17%**，整轮耗时从 **35.32 秒降至 5.35 秒**，Premix L2 配置进一步降至 **4.19 秒**。`--hicache-gb 0` 可关闭二级缓存。

### 多卡与多机

- **四卡机**把同一层的矩阵运算分到四张卡（TP4），在节点内汇总结果。千问的 DFlash2 草稿模型复用 2,048 个 token 的环形缓存，主模型保留完整上下文。
- **柜机**按层划分流水线阶段（PP），每个阶段在节点内使用 TP。各阶段同步缓存块的分配、命中与回收，续聊时可复用本地状态。
- **跨集群预填充与解码分离**（PD）让一组节点读长文，另一组节点持续生成。[PD 路由器](https://github.com/1CatAI/1CatRT/pull/1923)支持 1P1D 和多组预填充、解码节点（mPnD），通过 16 路 InfiniBand RDMA 只传缺失的缓存块。两侧前缀命中率均超过 95%。解码端省去重复的状态快照，每卡释放约 3 GiB 显存。

<details>
<summary><strong>展开源码索引与请求流程 · 10 个 Rust 模块和两个 CUDA 后端</strong></summary>

| 职责 | Rust 模块 | 关键工作 |
| --- | --- | --- |
| 入口与网关 | [`onecat-serve`](crates/onecat-serve) | 处理 OpenAI 与 Anthropic 请求，渲染模板，传递 LoRA 标识和结构化输出约束。 |
| 入口与网关 | [`onecat-cli`](crates/onecat-cli) | 用同一个命令检查设备、规划显存、启动服务和压测。 |
| 调度与执行 | [`onecat-engine`](crates/onecat-engine) | 为生成中的请求预留 KV 空间，按预算分块处理长输入，组织连续批处理、采样和多机流水线。 |
| 模型与状态 | [`onecat-models`](crates/onecat-models) | 通过 ModelRunner 组织各家族的前向计算，按需复用图执行、MoE 路由与投机验证组件。 |
| 模型与状态 | [`onecat-kv`](crates/onecat-kv) | 按前缀查找可复用的 KV 块和混合模型状态。管理显存与主机内存中的缓存块。 |
| 模型与状态 | [`onecat-vision`](crates/onecat-vision) | 处理图像、视频帧与音频特征，为支持的模型生成视觉嵌入和位置编码。 |
| 规划与权重 | [`onecat-plan`](crates/onecat-plan) | 按模型、设备拓扑和可用显存估算权重、工作区、KV 缓存与并发预算。 |
| 规划与权重 | [`onecat-weights`](crates/onecat-weights) | 把适配的 Safetensors、GGUF 权重按执行配置打包。匹配已有缓存时跳过重打包。 |
| 算子接口 | [`onecat-ops`](crates/onecat-ops) | 用有类型的张量、设备缓冲区和流封装 GPU 操作，模型代码无需直接操作裸指针。 |
| 算子接口 | [`onecat-sys`](crates/onecat-sys) | 集中声明原生函数和结构体布局，提供 ABI 版本检查。 |

**模型实现** · [`mistral5`](crates/onecat-models/src/mistral5) 和 [`muse_glimmer`](crates/onecat-models/src/muse_glimmer) 与千问、DeepSeek 等家族复用[公共组件](crates/onecat-models/src/blocks)。调度器通过 `ModelRunner` 驱动模型。

**Rust 与 CUDA 的边界** · 只有 `onecat-ops` 直接依赖 `onecat-sys`。[C 头文件](csrc/core/include/onecat/types.h#L16)和 [Rust 绑定](crates/onecat-sys/src/ffi.rs#L9)共享 ABI `20400`，对应 414 个符号。

[共享运行时](csrc/core/runtime) · [多卡通信](csrc/core/comm) · [SM70 算子](csrc/sm70/kernels) · [SM86 算子](csrc/sm86/kernels) · [v2.0.0 架构图存档](docs/assets/1catrt-architecture.zh-CN.png)

### 一条请求如何生成回答

1. **接入** · 网关把消息套入模型模板，生成 token 序列，并按需准备多模态输入、语法约束和适配器标识。
2. **调度** · 查找最长可复用前缀，分配 KV 块并给正在生成的请求预留空间。未命中的长输入分块处理。
3. **编排** · 引擎将请求组成批次。四卡机在同一节点切分张量，柜机把微批次送往不同流水线阶段。
4. **执行** · 模型通过 Rust 封装和 C ABI 调用匹配的 GPU 算子。形状匹配时重放 CUDA Graph，减少 CPU 逐个提交算子的开销。
5. **验证与返回** · 启用投机解码时，目标模型验证候选 token。引擎提交已接受的结果、更新缓存，再由网关流式返回。

[调度策略](crates/onecat-engine/src/scheduler/policy.rs) · [分层 KV 实现](crates/onecat-models/src/blocks/tiered_kv.rs) · [1CPD 二进制协议](https://github.com/1CatAI/1CatRT/pull/1927)

</details>

## RTX 3090 双卡

[SM86 实测报告](https://1catai.com/results/SM86/)使用 **2 × RTX 3090 48 GiB**（Tensor Core 已解锁、NVLink NV4、TP2），对应 [`ba4f7f6`](https://github.com/1CatAI/1CatRT/pull/2088)。报告未覆盖 24 GB 显卡或仅通过 PCIe 互联的配置。

**256K 上下文** · 5 款模型、7 组配置，每次输入 262,000 个 token。预填充列统计输入速度，解码列统计关闭投机解码后的输出速度。

| 模型与权重 | 预填充<br>tok/s | 解码<br>tok/s |
| --- | ---: | ---: |
| **Qwen4-35B-A3B**<br>FP8 | **11,352** | **159.3** |
| Qwen3.5-35B-A3B<br>FP8 | 5,536 | 113.7 |
| Qwen3.8-27B<br>NVFP4 | 1,690 | 42.7 |
| Qwen3.8-27B<br>FP8 | 1,689 | 33.5 |
| Mistral 5 Nano 95B (NemoChonk)<br>MXFP4 | 7,324 | 120.5 |
| Muse-Glimmer-30B<br>NVFP4 | 2,200 | 56.5 |
| Muse-Glimmer-30B<br>BF16 | 2,288 | 25.6 |

**同机对照** · Qwen4 FP8 冷启动耗时 **2.59 秒**，vLLM 0.35 为 71.03 秒。256K 基础解码分别为 **159.3** 和 **132.2 tok/s**（+20.5%）。

**投机解码** · Qwen4 FP8 启用 DFlash2-7 后，输入 256 个 token 时生成速度为 **792.0 tok/s**，输入增至 256K 时为 **471.4 tok/s**。Qwen3.5 FP8 在 256K 下使用 MTP-4 达到 **158.9 tok/s**。

## 千问四卡机

### 4 × V100 32 GB · TP4

**Qwen4-35B-A3B NVFP4 + DFlash2** 在 8K 输入下，单路解码 **6.16 毫秒/轮**，16 路合计 **4,442 tok/s**。上下文增至 512K 时，单路为 **6.95 毫秒/轮**。纯显存 KV 容量从 [v2.0.0 的 387 万](https://1catai.com/results/2.0.0/#sec-v2v1) 增至 **547 万**个 token（+41%）。

| 模型与输入长度 | 冷预填充<br>输入 tok/s | 单路解码<br>毫秒/轮 |
| --- | ---: | ---: |
| **Qwen4 NVFP4 · DF7**<br>8K → 512K | **20,500 → 15,800** | **6.16 → 6.95** |
| Qwen4 FP8 · DF7<br>8K → 512K | 20,700 → 15,200 | 6.80 → 7.45 |
| Qwen3.8-27B QUASAR NVFP4 · MTP4<br>8K → 128K | 5,740 → 3,630 | 9.67 → 12.01 |
| Flash-Next NVFP4 · DF7<br>32K → 256K | 11,300 → 10,450 | 11.68 → 11.86 |

[2.1.0 四卡实测](https://1catai.com/results/2.1.0/#sec-data)使用 V100-SXM2 32 GB，频率 1,530 MHz。预填充速度按报告汇总表取近似值。DF7 使用外部 DFlash2 草稿，起草宽度为 7。MTP4 使用模型内置预测器。投机解码每轮可接受多个 token，不能将轮耗时直接换算为 tok/s。

**不加载外部草稿**时，Qwen4 NVFP4 使用 MTP4，8K 单路解码为 **6.63 毫秒/轮**，16 路合计 **2,935 tok/s**。

### 4 × V100 16 GB · TP4

[v2.1.0 启动命令生成器](https://1catai.com/results/2.1.0/#sec-cmd)推荐 Qwen4 NVFP4 搭配 DFlash2 和 INT8 KV。在[早期 V2 的 DFlash2 环形缓存实测](https://github.com/1CatAI/1CatRT/pull/1900)中，每卡草稿 KV 从 **1,156.6 MiB 降至 96.9 MiB**，节省 91.6%。总容量从 918,768 增至 1,261,376 个 token，可同时容纳 **两路 512K 上下文**。

<details>
<summary><strong>展开早期 V2 社区实测 · 四卡 16 GB 与四卡 32 GB</strong></summary>

### 4 × 32 GB · 代码生成与多人并发

| 任务 | 1 路 | 4 路合计 | 8 路合计 |
| --- | ---: | ---: | ---: |
| 代码生成 | **739** | **1,426** | **1,869** |
| 文件改写 | 882 | 1,694 | 2,300 |
| 正文写作 | 378 | 908 | 1,318 |
| 长文输入后续写 | 355 | 861 | 1,238 |

单位为输出 tok/s，多路为合计吞吐。[社区测试 #1911](https://github.com/1CatAI/1CatRT/pull/1911)使用开发版 `9c1e46a`、Qwen4-35B-A3B NVFP4、NVLink、DFlash2 和 FP16 KV。贪心解码只统计各路同时生成的阶段，不含排队与预填充。

### 4 × 16 GB · 长文档与双路对话

采用原生 MTP-4 和 INT8 KV 缓存，无需单独下载草稿模型。

| 使用场景 | V2 客户端实测 |
| --- | --- |
| 短上下文写作，生成 2,048 个 token | **286–315 tok/s** |
| 两路各生成 2,048 个 token，重叠 3.55 秒 | **每路约 280–300 tok/s** |
| 首次读取 32K / 120K 输入，无前缀命中 | 首个 token 分别用时 **2.2 / 8.4 秒** |

[社区测试 #1903](https://github.com/1CatAI/1CatRT/issues/1903) 与[双路补测](https://github.com/1CatAI/1CatRT/issues/1903#issuecomment-7793519821)使用四张通过 NVLink 全互联的 V100-SXM2。两组四卡测试的解码方式和任务不同，结果不能直接横比。

</details>

## 四卡新模型

[下载权重与草稿](https://1catai.com/results/2.1.0/#sec-new-models) · [生成启动命令](https://1catai.com/results/2.1.0/#sec-cmd)

| 4 × V100 32 GB · TP4 | 显存 KV 容量 | 8K 冷预填充 | 8K 并发总输出 |
| --- | ---: | ---: | ---: |
| **Mistral 5 Nano 95B** MXFP4 · MTP3 | 492 万 · FP8 | 12,500 tok/s | 24 路<br>**2,332 tok/s** |
| **Muse-Glimmer 1.5 30B** NVFP4 · DF7 | 386 万 · INT8 | 5,580 tok/s | 16 路<br>**2,031 tok/s** |
| Muse-Glimmer 1.5 30B BF16 · DF7 | 99 万 · INT8 | 5,250 tok/s | 8 路<br>**773 tok/s** |

- **Mistral 5 Nano** 的权重名为 `NemoChonk-Nano-95B-A7B-Preview`，内置 Pixtral 视觉和 MTP3，无需外部草稿。256K 冷预填充达 **10,100 tok/s**，单路解码 **8.34 毫秒/轮**。
- **Muse-Glimmer** 使用官方 D-Flash 草稿。NVFP4 搭配 FP16 环形缓存时可配置 1M 窗口，512K 单路输出 **276 tok/s**。改用两张 32 GB 卡和 INT8 KV，8 路合计 **786 tok/s**。

### 24 路编程助手

[社区实测 #2177](https://github.com/1CatAI/1CatRT/issues/2177)分别测试了 24 路代码生成和 24 个多轮 Agent。下表列出代码生成的总吞吐，以及 Agent 续聊时的首个 token 等待时间中位数和答对题数。

| 模型 | 总输出<br>tok/s | 首字 P50<br>毫秒 | 答对题数 |
| --- | ---: | ---: | ---: |
| Qwen4 NVFP4 | **3,661** | 218 | 284/284 |
| Flash-Next | 2,244 | 408 | 178/179 |
| Mistral 5 Nano | 2,059 | **195** | 96/96 |
| Muse-Glimmer | 1,708 | 459 | 79/79 |

## DeepSeek 柜机

**DeepSeek-V4.1-Flash · V100-SXM2 32 GB**。三节点可用 12 张卡部署。16 卡可按节点布局选择两段或四段流水线。

| 拓扑 | 测试负载 | 输出速度 |
| --- | --- | ---: |
| [12 卡 · PP3 × TP4](docs/pp3-3node-v100-deployment.md) | 1K 输入，8 路并发 | 合计 **393.8 tok/s** |
| [16 卡 · PP2 × TP8](https://github.com/1CatAI/1CatRT/pull/1984) | 46 个输入 token，单路贪心解码 | **328.5 tok/s** |
| [16 卡 · PP4 × TP4 × DCP4](https://github.com/1CatAI/1CatRT/pull/1875) | 512K 窗口，32 路并发 | 合计 **1,347.9 tok/s** |

[12 卡方案](https://github.com/1CatAI/1CatRT/pull/2143)比 16 卡少用四张卡，KV 池可容纳 **622 万**个 token。PP2 × TP8 使用两个八卡节点，PP4 × TP4 使用四个四卡节点。三行测试的输入和并发数不同。

### 18U 四节点实测

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100" width="720"></a><br>
  <sub><a href="https://www.bilibili.com/video/BV1btkrzWE1h/">▶ 18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100 · 1:02</a></sub>
</p>

[18U 参考方案](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133)采用 4 台 Dell PowerEdge C4140，每台 4 张卡，节点间通过 56 Gb/s InfiniBand 互联。512K 配置下，INT8 MLA 缓存池可在多个请求间容纳 **1,706 万个 token**。

| 测试项目 | 条件 | 实测结果 |
| --- | --- | --- |
| [单路解码](https://github.com/1CatAI/1CatRT/pull/1875) | 128K 配置，固定 K=5 | **22.85 毫秒/轮** |
| [32 路并发](https://github.com/1CatAI/1CatRT/pull/1875) | 512K 配置，动态 DSpark-5 | 合计输出 **1,347.9 tok/s**，48.99 毫秒/轮 |
| [批量冷预填充](https://github.com/1CatAI/1CatRT/pull/1875) | 8 路 × 16K，均未命中缓存 | 合计输入 **13,194 tok/s** |
| [默认采样](https://github.com/1CatAI/1CatRT/pull/1921) | DSpark-5，`temperature=1.0`，`top_p=1.0` | 单路 **83.4 tok/s**，8 路合计 **558.5 tok/s** |
| [恢复长对话](https://github.com/1CatAI/1CatRT/pull/1915) | 插入 84 个请求后，原会话命中 148,720 / 148,743 个 token | 首个 token 等待时间从 **19.24 秒降至 0.44 秒**（43.7×） |

上表沿用 [v2.0.0 柜机测试](https://1catai.com/results/2.0.0/)，512K 指配置的上下文上限。各项测试的输入长度和采样方式不同。[另一次续聊测试](https://github.com/1CatAI/1CatRT/pull/1918)插入了 100 个请求，前缀命中率为 99.98%，首个 token 用时 0.569 秒。

**长文档进入时，已有对话还能继续生成。** 引擎分块处理新输入。在 [8 路生成期间插入 300K 冷预填充](https://github.com/1CatAI/1CatRT/pull/1915)的测试中，最长输出间隔从 60.5 秒降到 **4.05 秒**。可通过 `/v1/1cat/status` 和 `/metrics` 观察排队时间和生成间隔。

[多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155)需要在各节点安装 `libnccl.so.2`，准备 Engram 文件和 DSpark-5 权重。跨集群 PD 分离也需要 NCCL。

## 单卡与双卡对照

每张 V100 为 32 GB。下表对比 Qwen4-35B-A3B NVFP4 和 Qwen3.8-27B 在 **8K 输入**下的表现。原始数据见[报告](https://1catai.com/results/2.1.0/#sec-data)中的「TP1/2/4 扩展 & 24-Agent 明细」。

| 指标 | 单卡 | 双卡 | 四卡 |
| --- | ---: | ---: | ---: |
| Qwen4 · KV 容量 | 14K | 1.63M | **5.47M** |
| Qwen4 · 预填充（tok/s） | 4,100 | 7,000 | **20,500** |
| Qwen4 · 单路（毫秒/轮） | 15.5 | 10.7 | **6.16** |
| Qwen3.8 · KV 容量 | 76K | 610K | **1.81M** |
| Qwen3.8 · 预填充（tok/s） | 1,600 | 2,900 | **5,740** |
| Qwen3.8 · 单路（tok/s） | 169 | 304 | **506** |

**单卡小模型** · Qwen2.5-7B 使用 AWQ、GPTQ4 和 GGUF，单路分别为 **413、409 和 193 tok/s**。Qwen2.5-VL-3B 单路 **444 tok/s**，8 路合计 **2,054 tok/s**。[v2.0.0 历史对照](https://1catai.com/results/2.0.0/#sec-512k)

<details>
<summary><strong>展开千问 4 单卡、双卡、四卡同条件对照 · 1Cat-vLLM v1.6.0 历史数据</strong></summary>

**历史基准 · 1Cat-vLLM v1.6.0**。同一款 Qwen4-35B-A3B-NVFP4、MTP-4 和 V100-SXM2 32 GB，比较不同卡数的表现。

| 卡数 | 单路生成 | 8K 真实文本预填充 | 单路生成相对单卡 |
| --- | ---: | ---: | ---: |
| 1 张 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 张 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4 张** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

[原始 TP1 / TP2 / TP4 测试](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230)使用1Cat-vLLM 的 Python 引擎。上表只比较同版本下的卡数差异。

</details>

## 质量验收

- [v2.1.0 发行验收](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · 1,325 项 Rust 单测通过。Ubuntu 22.04 容器验证两种 `.deb` 的安装与动态依赖，Ubuntu 24.04 四卡 V100 实机通过 `onecat doctor` 和 10 组 CUDA CTest。
- [分层缓存](https://1catai.com/results/2.1.0/#sec-sm86-hostkv) · L1 → L2 → L1 往返测试中，576/576 个结果逐位一致，最大对数概率差为 0。
- [SM86 长文检索](https://1catai.com/results/SM86/) · Qwen4 FP8 和 Muse-Glimmer NVFP4 分别从 249,956 和 209,210 个输入 token 中准确找回预埋数字。
- [v2.0.0 模型对齐](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B 的 NVFP4 与 FP8 两种格式各做 141 次对照，首选 token 均与官方 vLLM 一致。MultiPL-E 共 161 题，1CatRT 单路和 4 路均通过 **147 题**，对应的 vLLM 对照组通过 146 题和 147 题。
- [DeepSeek 工具调用](https://github.com/1CatAI/1CatRT/pull/1875) · 并发压测通过 **576/576** 次。[282K 与 378K 多轮代码审查](https://github.com/1CatAI/1CatRT/pull/1921)均找回全部预埋信息，未出现重复生成循环。

## 项目许可

[MITNC-1.0](LICENSE) 适用于 1CatRT 整体及全部自研代码（含 Rust 实现）。第 2(a) 条列明的被排除方未获任何授权，包括抓取、训练、蒸馏、评测和商业使用。模型权重、第三方代码和 NVIDIA 运行库各有适用条款，随附组件的许可与署名见 [NOTICE](NOTICE)。

**商用与集成**　未被排除的用户可在企业内网部署 1CatRT、销售预装服务器或提供收费推理 API。

**开发工具**　按第 2(c) 条，独立用户可用 Claude Code 连接 1CatRT，开发与 Anthropic 及其关联方无关的个人或团队项目。这不会赋予 Anthropic 或其关联方留存代码、训练、蒸馏或评测的权利。

**再分发**　作品副本或其实质部分须附版权声明、许可声明和第 2 条。再分发、再许可和衍生作品须延续第 2 条的限制。不得向被排除方再许可、转让、出售或在明知对方身份的情况下提供受限材料。

[英文原文](LICENSE) · [中文参考译文](LICENSE.zh-CN.md) · [许可公告](ANNOUNCEMENT.zh-CN.md)

## 加入社区

扫码加入 **1CatRT 交流群 11**，或[加入 1CatAI 官方 Discord](https://discord.gg/JXg75npf3e)，交流 V100、RTX 3090 部署与模型适配。群码失效后，可添加微信 `YM_isi`，备注 **1CatRT** 获取邀请。

<table align="center">
<tr>
<td align="center" width="50%" valign="top">
<b>1CatRT 交流群 11</b><br>
<a href="docs/assets/wechat-group-qr-11-20261229.png"><img src="docs/assets/wechat-group-qr-11-20261229.png" alt="1CatRT 交流群 11 微信二维码" width="206"></a><br>
<sub>请在 2027 年 1 月 5 日前扫码</sub>
</td>
<td align="center" width="50%" valign="top">
<b>1CatAI 官方 Discord</b><br>
<a href="https://discord.gg/JXg75npf3e"><img src="docs/assets/discord-community-qr.jpg" alt="1CatAI 官方 Discord QR" width="304"></a><br>
<sub><a href="https://discord.gg/JXg75npf3e">通过长期邀请加入 Discord</a></sub>
</td>
</tr>
</table>

### 选型与社区

咨询选型时，请注明目标模型、常用上下文长度和预计并发数。商务合作请联系 **一猫issy**。

旧版 Python 引擎已归档至 [release/v1.6](https://github.com/1CatAI/1CatRT/tree/release/v1.6)，仍可下载 [v1.6.1](https://github.com/1CatAI/1CatRT/releases/tag/v1.6.1)。

感谢 [@yangzhuxinyzx](https://github.com/yangzhuxinyzx)、[@TCat2003](https://github.com/TCat2003)、[@kabishou11](https://github.com/kabishou11)、[@youyoulyz](https://github.com/youyoulyz)、[@Jozkah](https://github.com/Jozkah) 和参与实测、排障与反馈的社区成员。本次版本的代码、测试与问题定位贡献见 [2.1.0 社区致谢](RELEASE.md#community-contributors--acknowledgements)。

[SM70 模型验收](https://github.com/1CatAI/1CatRT/blob/v2.1.0/RELEASE.md#verification-status-matrix) · [SM70 部署指南](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md) · [SM86 报告](https://1catai.com/results/SM86/) · [架构与源码](docs/design/v2-codebase-guide-and-roadmap.md) · [更新日志](CHANGELOG.md)

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [贡献指南](CONTRIBUTING.md) · [MITNC-1.0](LICENSE) · [第三方声明](NOTICE)

<!-- 1CatAI modified this guide for the 1CatRT distribution. See LICENSE and NOTICE. -->
