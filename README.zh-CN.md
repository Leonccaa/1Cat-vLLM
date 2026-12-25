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
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/release-v2.0.0%20%28SM70%29-1a7f37?style=flat-square" alt="1CatRT · v2.0.0 · SM70"></a>
  <a href="https://1catai.com/results/2.0.0/"><img src="https://img.shields.io/badge/SM70-Tesla%20V100-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM70 · Tesla V100"></a>
  <a href="https://1catai.com/results/SM86/"><img src="https://img.shields.io/badge/SM86-RTX%203090-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM86 · RTX 3090"></a>
  <img src="https://img.shields.io/badge/CUDA-12.8-3d6b0b?style=flat-square" alt="CUDA 12.8">
  <a href="https://github.com/1CatAI/1CatRT/blob/v2.0.0/rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square" alt="MIT + NO CLAUDE (MITNC-1.0)"></a>
</p>

<p align="center">
  <a href="#加入社区"><img src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1%E7%BE%A4-YM__isi-087a51?style=flat-square&logo=wechat&logoColor=white" alt="微信交流群"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-%E5%AE%98%E6%96%B9%E7%A4%BE%E5%8C%BA-4854c5?style=flat-square&logo=discord&logoColor=white" alt="Discord 官方社区"></a>
</p>

1CatRT（原 1Cat-vLLM）是一款原生大模型推理引擎，目前重点优化 **NVIDIA Volta（SM70）** 和 **Ampere（SM86）**。

两种架构共用 Rust 2024 编写的服务接口、模型实现、调度器和 KV 缓存管理器。`onecat` 根据 GPU 架构加载预编译的 CUDA 内核，推理无需 Python、PyTorch、vLLM 或 Triton JIT。

- **Tesla V100 · SM70**　[1Cat Studio 图形部署](#1cat-studio) · [命令行 v2.0.0](#sm70-安装) · [千问四卡机](#千问四卡机) · [DeepSeek 柜机](#deepseek-柜机) · [性能报告](https://1catai.com/results/2.0.0/)
- **RTX 3090 · SM86**　[源码构建](#sm86-源码构建) · [双卡 256K 实测](#rtx-3090-双卡) · [性能报告](https://1catai.com/results/SM86/)

[实测概览](#实测概览) · [开发进展](#开发进展) · [实机演示](#实机演示) · [引擎架构](#引擎架构) · [V100 单双卡](#单卡与双卡对照) · [质量验收](#质量验收) · [加入社区](#加入社区)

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

| 部署与显存 | 实测结果 |
| --- | --- |
| [千问四卡机](#千问四卡机)<br>4 × V100 32 GB | **6.40 → 7.06 毫秒/轮**（单路）<br>Qwen4-35B-A3B NVFP4 搭配 DFlash2，上下文从 8K 增至 512K。 |
| [千问四卡机](#千问四卡机)<br>4 × V100 16 GB | **总 KV 容量增加 37.3%**<br>Qwen4 使用环形缓存，每卡草稿 KV 占用减少 91.6%。 |
| [DeepSeek 柜机](#deepseek-柜机)<br>16 × V100 32 GB | **1,347.9 tok/s**（32 路总输出）<br>18U 四节点运行 DeepSeek-V4.1-Flash，配置 512K 窗口。 |
| [RTX 3090 双卡](#rtx-3090-双卡)<br>2 × 48 GiB | **471.4 tok/s**（DFlash2-7）<br>Qwen4-35B-A3B FP8，256K 上下文，基础解码为 159.3 tok/s。 |

V100 数据来自 [v2.1.0 发行报告与实拍展示](https://1catai.com/results/2.1.0/) 与 [v2.0.0 归档](https://1catai.com/results/2.0.0/)，RTX 3090 数据来自 [SM86 开发版实测](https://1catai.com/results/SM86/)。投机解码每轮可输出多个 token，不能用轮耗时直接换算生成速度。

## 快速开始

**Tesla V100** 可用 [1Cat Studio](#1cat-studio) 在浏览器中部署，也可[独立安装 1CatRT v2.1.0](#sm70-安装)。**RTX 3090** 请按 [SM86 源码构建](#sm86-源码构建) 部署。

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

### SM70 安装

以下命令独立安装 **1CatRT v2.1.0（仅限 SM70）**。**Ubuntu 22.04 / 24.04（x86_64）** 需要兼容 CUDA 12 的 NVIDIA 驱动。默认包自带 CUDA 运行库，安装脚本会校验压缩包的 SHA-256。

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.1.0
onecat --version
onecat doctor
```

**权重已缓存时的冷启动** · 单卡 Qwen2.5-7B 需 **4.4–4.6 秒**，四卡 Qwen3.8-27B 需 **7.0 秒**，四卡 Qwen4-35B 需 **9.3 秒**。首次使用请先下载权重，并为引擎首次打包预留时间。

[Ubuntu 安装包 .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt_2.1.0_amd64.deb) · [便携包 .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt-2.1.0-linux-x86_64-sm70.tar.gz) · [校验值](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/SHA256SUMS) · [柜机多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L109-L138)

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

网关支持 OpenAI Chat Completions / Responses 和 Anthropic Messages，内置工具调用、MCP、动态 LoRA 与 Prometheus 监控（`/metrics`）。可接入 Claude Code、Cursor 和 Open WebUI。按上例启动后，OpenAI 兼容客户端的 API 地址为 `http://127.0.0.1:18000/v1`。

### SM86 源码构建

要构建[实测报告](https://1catai.com/results/SM86/)使用的版本，请解压 [`ba4f7f6` 源码包](https://github.com/1CatAI/1CatRT/archive/ba4f7f6994e140d1fd1ac059b59037c57e85b9b9.tar.gz)。在 Linux x86_64 上准备 CUDA Toolkit 12.8、CMake 3.20+、Ninja、支持 C++20 的 GCC 和 Rust 1.95.0，然后在源码根目录执行。

```bash
cmake -S csrc/sm86 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm86 --target 1cat_sm86 -j 8
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
./crates/target/release/onecat doctor
```

确认 `doctor` 显示 `lib1cat_sm86.so`。`onecat` 与后端库须来自同一版本，不能与 v2.0.0 的文件混用。

## 开发进展

`main` 分支相对 `v2.0.0` 已合入 156+ 提交，详见 [2.1.0 发布说明](RELEASE.md)、[更新日志](CHANGELOG.md)与 [2.1.0 交互式实测及 V100 实拍展示](https://1catai.com/results/2.1.0/)。

- **SM86**　主分支已支持[按 GPU 架构加载后端](https://github.com/1CatAI/1CatRT/pull/2060)。[注意力优化](https://github.com/1CatAI/1CatRT/pull/2088)将双卡 RTX 3090 上 Qwen4-35B-A3B FP8 的 256K 预填充时间从 **27.39 秒缩短至 23.08 秒**。
- **模型与多机**　新增 Mistral 5 Nano（95B-A7B MXFP4 + Pixtral 视觉）、Muse-Glimmer 1.5（30B NVFP4/BF16 + 视觉 + DFlash2 + 1M FP16 SWA 环形缓存）、MiniMax H3 Image / Ref2VA 音视频 SM70 原生管线、DeepSeek-V4.1 `PP2 × TP8` / `PP3`，以及 `csrc/core` + `csrc/sm70` + `csrc/sm86` 正交多架构后端插件。
- **吞吐与调度**　新增编译图 DPxEP 后端（ABI `20400`）与锁步调度器、TinyLFU HiCache + L1/L2 前缀状态分层、滚动 decode 前沿前缀检查点、Mini-PD 默认关闭（`--prefill-lane` 按需开启）；4× V100 下 24 路代码解码提速 +11%～+49%，24 Agent 并发首字延迟降低 37%～98%。
- **Agent 体验与稳定性**　全解析方言统一 $O(n)$ 增量打字机工具调用流式输出（覆盖 OpenAI / Anthropic / Responses 三协议）、清零 575.x 驱动与 cuBLAS/mHC 死锁（`#2187` `#2191` `#2194` `#2195`）、对齐分层 QSA 跨卡预填切分（`#2193`）、16 GB V100 不动点显存预算、PCIe P2P + CUDA-Graph 解锁与强关截断流上报（`#2202`）。

**升级时请成对替换** `onecat` 和 `lib1cat_sm70.so`。v2.0.0 的 C ABI 为 `20302`，`2.1.0` 为 [`20400`](csrc/core/include/onecat/types.h#L16)，两者不可混用。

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

## 引擎架构

**同一套推理服务，按 GPU 加载计算后端。** 在主分支上，应用通过相同的 API 提交请求。Rust 调度器组织批次、复用 KV 缓存，模型通过统一的 C ABI 调用算子。启动时，[加载器](crates/onecat-sys/src/loader.rs)识别 GPU 架构，选择匹配的动态库。

- [共享层](csrc/core)提供 C 接口、显存池、CUDA Graph 和多卡通信。新增硬件后端时，模型逻辑、调度器和服务网关可以复用。
- [SM70](csrc/sm70) · `lib1cat_sm70.so` 在 V100 上用 Volta Tensor Core 加速 GDN 分块预填充，并通过软件解码处理 FP8 权重。
- [SM86](csrc/sm86) · `lib1cat_sm86.so` 用 FlashAttention-2 加速预填充。Qwen4 解码时，QSA Split-K 并行处理选中的 KV 页，在 [256K 测试](https://github.com/1CatAI/1CatRT/pull/2088)中将基础解码耗时从 **11.98 降至 6.28 毫秒/token**。

**下图展示 v2.0.0 的 SM70 架构。** 该版本使用 C ABI `20302`，全部 **2,127 个 SM70 内核**通过 [严格 PTX 审计](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0)，`max_lmem = 0 B`。

[![1CatRT 引擎架构与模块分布。10 个 Rust 模块通过 C ABI 调用 V100 SM70 原生 CUDA 后端，底部展示请求从接入到流式返回的五个步骤。](docs/assets/1catrt-architecture.zh-CN.png)](docs/assets/1catrt-architecture.zh-CN.png)

- **四卡机**将每层矩阵运算分给四张卡，通过 NVLink 汇总。DFlash2 草稿模型用 [2,048 个 token 的环形缓存](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-models/src/qwen4_moe/buffers.rs#L530-L557)复用旧位置，主模型仍保留完整上下文。
- **柜机的四个节点**各自负责一段 DeepSeek 模型层。首个流水线阶段同步缓存块的分配、命中和回收信息，恢复长对话时各节点就能复用自己的状态。
- **跨集群预填充与解码分离**（PD）让一组节点读长文，另一组节点持续生成。[PD 路由器](https://github.com/1CatAI/1CatRT/pull/1923)支持 1P1D 和多组预填充、解码节点（mPnD），通过 16 路 InfiniBand RDMA 只传缺失的缓存块。两侧前缀命中率均超过 95%。解码端省去重复的状态快照，每卡释放约 3 GiB 显存。

<details>
<summary><strong>展开 v2.0.0 架构与源码索引 · Rust 模块、C ABI 和 SM70 算子</strong></summary>

**Rust 2024 · 10 个 crate · 6 个模型家族 · SM70 原生后端**

```text
启动    onecat-cli → onecat-plan / onecat-weights → onecat-engine
请求    onecat-serve → onecat-engine ↔ onecat-kv
前向    onecat-engine → onecat-models → onecat-ops
算子    onecat-ops → onecat-sys → C ABI → lib1cat_sm70.so
```

启动时先确定执行计划并准备权重。服务就绪后，每轮推理只需处理请求、缓存和算子执行。下表按职责分组，箭头表示运行时的数据流。

| 职责 | Rust 模块 | 关键工作 |
| --- | --- | --- |
| 入口与网关 | [`onecat-serve`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-serve) | 处理 OpenAI 与 Anthropic 请求，渲染模板，传递 LoRA 标识和结构化输出约束。 |
| 入口与网关 | [`onecat-cli`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-cli) | 用同一个命令检查设备、规划显存、启动服务和压测。 |
| 调度与执行 | [`onecat-engine`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-engine) | 为生成中的请求预留 KV 空间，按预算分块处理长输入，组织连续批处理、采样和多机流水线。 |
| 模型与状态 | [`onecat-models`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models) | 通过 ModelRunner 组织各家族的前向计算，按需复用图执行、MoE 路由与投机验证组件。 |
| 模型与状态 | [`onecat-kv`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-kv) | 按前缀查找可复用的 KV 块和混合模型状态。可选用主机内存作二级缓存。 |
| 模型与状态 | [`onecat-vision`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-vision) | 处理图像、视频帧与音频特征，为支持的模型生成视觉嵌入和位置编码。 |
| 规划与权重 | [`onecat-plan`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-plan) | 按模型、设备拓扑和可用显存估算权重、工作区、KV 缓存与并发预算。 |
| 规划与权重 | [`onecat-weights`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-weights) | 把适配的 Safetensors、GGUF 权重按执行配置打包。匹配已有缓存时跳过重打包。 |
| 算子接口 | [`onecat-ops`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-ops) | 用有类型的张量、设备缓冲区和流封装 GPU 操作，模型代码无需直接操作裸指针。 |
| 算子接口 | [`onecat-sys`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-sys) | 集中声明原生函数和结构体布局，提供 ABI 版本检查。 |

**模型复用** · `qwen4_moe`、`qwen35_dense`、`deepseek_v41`、`gemma4`、`llama_qwen`、`inkling2` 共用 [模型组件](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models/src/blocks)。例如，千问 4 在模型层组合 GDN 线性注意力与 QSA 稀疏注意力，DeepSeek 则实现 MLA 与专家路由。调度器通过 `ModelRunner` 接口驱动模型。

**Rust 与 CUDA 的边界** · 10 个模块的依赖单向无环，只有 `onecat-ops` 直接依赖 `onecat-sys`。启动时先核对动态库与程序的 ABI 版本，接口定义见 [C 头文件](https://github.com/1CatAI/1CatRT/blob/v2.0.0/csrc/sm70/include/onecat/types.h#L15)与 [Rust 绑定](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-sys/src/ffi.rs#L8)。版本不匹配时，在加载权重前报错。

| `csrc/sm70/` | 作用 |
| --- | --- |
| [`kernels/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/kernels) | **SM70 算子** · 矩阵乘法、注意力、MoE、量化与归一化、状态空间模型、投机解码、视觉及公共组件。 |
| [`comm/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/comm) | **多卡通信** · 机内用 NVLink 做归约和点对点传输，跨节点通过 NCCL 和 InfiniBand 传递中间结果。 |
| [`runtime/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/runtime) | **设备运行时** · 管理设备会话、显存池、锁页内存和 CUDA Graph 缓存，减少重复提交 GPU 指令的开销。 |
| [`tests/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/tests) | **验证** · 9 组 CTest 覆盖 ABI 布局、通信、量化、模型、视觉和前缀缓存数值等。 |

SM70 算子在构建时编译。V100 通过软件解码等方式处理低精度权重，FP8 走[模拟计算路径](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-plan/src/backend.rs#L134-L142)，不要求显卡具备原生 FP8 Tensor Core。

[发布源码 6a24bfa](https://github.com/1CatAI/1CatRT/tree/v2.0.0) · Rust 共 472 个文件、263,548 行。SM70 的 `.cu`、`.cuh` 和 `.h` 共 141,794 行，计入其余 C++ 文件后共 165 个文件、148,646 行。按物理行统计，含测试、注释和空行。

[SM70 算子实测](https://1catai.com/results/2.0.0/#sec-klab) · GDN 分块预填充使用 HMMA884 后，从 12.56 降至 0.98 毫秒（12.83×）。这是单个算子的加速比。

### 一条请求如何生成回答

1. **接入** · 网关把消息套入模型模板，生成 token 序列，并按需准备多模态输入、语法约束和适配器标识。
2. **调度** · 查找最长可复用前缀，分配 KV 块并给正在生成的请求预留空间。未命中的长输入分块处理。
3. **编排** · 引擎将请求组成批次。四卡机在同一节点切分张量，柜机把微批次送往不同流水线阶段。
4. **执行** · 模型通过 Rust 封装和 C ABI 调用 SM70 算子。形状匹配时重放 CUDA Graph，减少 CPU 逐个提交算子的开销。
5. **验证与返回** · 启用投机解码时，目标模型验证候选 token。引擎提交已接受的结果、更新缓存，再由网关流式返回。

[调度器](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-engine/src/scheduler/policy.rs#L242-L269)按阶段预算交替处理预填充和解码。UnifiedRadixCache 配合 2,048 个前缀状态槽，保留多轮会话的可复用状态。[1CPD 二进制协议](https://github.com/1CatAI/1CatRT/pull/1927)将测试中多模态请求的传输体积压缩到原来的 29% 以下。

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
| NemoChonk-95B-A7B<br>MXFP4 | 7,324 | 120.5 |
| Muse-Glimmer-30B<br>NVFP4 | 2,200 | 56.5 |
| Muse-Glimmer-30B<br>BF16 | 2,288 | 25.6 |

**投机解码** · Qwen4 FP8 启用 DFlash2-7 后，输入 256 个 token 时生成速度为 **792.0 tok/s**，输入增至 256K 时为 **471.4 tok/s**。Qwen3.5 FP8 在 256K 下使用 MTP-4 达到 **158.9 tok/s**。

## 千问四卡机

### 4 × V100 32 GB · TP4

Qwen4-35B-A3B NVFP4 搭配 DFlash2，上下文从 8K 增至 512K，每轮解码仅多 **0.66 毫秒**。在另一组 [Rust 代码生成测试](https://1catai.com/results/2.0.0/#sec-agents)中，FP8 版本生成 192 个 token 端到端耗时 289 毫秒，输出速度为 **664 tok/s**。

| 模型与上下文 | 单路解码<br>毫秒/轮 ↓ | 冷预填充<br>输入 tok/s ↑ |
| --- | ---: | ---: |
| **Qwen4-35B-A3B NVFP4**<br>DF7 · 8K → 512K | **6.40 → 7.06** | **18,812 → 15,608** |
| **Qwen4-35B-A3B FP8**<br>DF7 · 8K → 512K | 7.00 → 7.55 | 18,250 → 15,885 |
| **Qwen3.8-27B QUASAR NVFP4**<br>MTP4 · 1K → 256K | 9.37 → 14.70 | 2,870 → 2,672 |
| **Flash-Next NVFP4**<br>DF7 · 128K → 256K | 12.01 → 12.08 | 10,117 → 9,738 |

[白皮书](https://1catai.com/results/2.0.0/#sec-v2v1)中的表格按上下文长度列出两组实测值。DF7 表示 DFlash2 的起草宽度为 7，MTP4 使用模型自带的预测器。投机解码每轮可能输出多个 token，不能直接用轮耗倒推出生成速度。

**与 v1.6.1 对照** · 两版都用 MTP4 时，Qwen3.8-27B 在 1K 上下文下从 12.42 降至 **9.37 毫秒/轮**（−24.6%）。两版都用 MTP5 时，Flash-Next 在 256K 上下文下从 16.36 降至 **12.80 毫秒/轮**（−21.8%）。

**显存与并发** · Qwen4 NVFP4 使用 INT8 KV 时，可在多个请求间容纳 **387 万个 token**。8K 上下文下，16 路和 32 路解码分别为 31.28 和 47.48 毫秒/轮。[换用 TQ4-NC](https://github.com/1CatAI/1CatRT/pull/1908) 后，可用 KV 块数比 INT8 增加 **30.8%**（NVLink，32 路）和 **65.3%**（模拟 PCIe，8 路，启用草稿环形缓存）。

### 4 × V100 16 GB · TP4

[DFlash2 环形缓存实测](https://github.com/1CatAI/1CatRT/pull/1900)中，每卡草稿 KV 从 **1,156.6 MiB 降至 96.9 MiB**，节省 91.6%。总容量从 918,768 增至 1,261,376 个 token，可同时容纳 **两路 512K 上下文**。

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

## DeepSeek 柜机

**DeepSeek-V4.1-Flash · 16 × V100-SXM2 32 GB · PP4 × TP4 × DCP4**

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

512K 指配置的上下文上限。各项测试的输入长度和采样方式不同。[另一次续聊测试](https://github.com/1CatAI/1CatRT/pull/1918)插入了 100 个请求，前缀命中率为 99.98%，首个 token 用时 0.569 秒。

**长文档进入时，已有对话还能继续生成。** 引擎分块处理新输入。在 [8 路生成期间插入 300K 冷预填充](https://github.com/1CatAI/1CatRT/pull/1915)的测试中，最长输出间隔从 60.5 秒降到 **4.05 秒**。可通过 `/v1/1cat/status` 和 `/metrics` 观察排队时间和生成间隔。

[多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md?plain=1#L109-L138)需要在各节点安装 `libnccl.so.2`，准备 Engram 文件和 DSpark-5 权重。跨集群 PD 分离也需要 NCCL。

## 单卡与双卡对照

[单卡实测](https://1catai.com/results/2.0.0/#sec-512k)使用 **V100 32 GB**，启动前已准备好权重缓存。

| 模型与格式 | 服务启动 | 单路输出 |
| --- | ---: | ---: |
| Qwen2.5-7B AWQ INT4 | 4.6 秒 | 378.5 tok/s |
| Qwen2.5-7B GPTQ INT4 | 4.4 秒 | 374.8 tok/s |
| Qwen2.5-7B GGUF Q4_K_M | 4.5 秒 | 179.1 tok/s |
| Qwen2.5-VL-3B | 4.9 秒 | 418.9 tok/s |

**双卡实测** · 发行报告中 Inkling-2 使用 TP2 达到 **104.2 tok/s**。另有一项[千问 4 双卡初测](https://github.com/1CatAI/1CatRT/issues/1879#issuecomment-7773593557)，两张 V100 PCIe 32 GB 运行 Qwen4-35B-A3B FP8，短提示后约 **262 tok/s**。该测试修改了卡间通信代码，未验证长上下文。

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

- [SM86 长文检索](https://1catai.com/results/SM86/) · Qwen4 FP8 和 Muse-Glimmer NVFP4 分别从 249,956 和 209,210 个输入 token 中准确找回预埋数字。
- [模型对齐](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B 的 NVFP4 与 FP8 两种格式各做 141 次对照，首选 token 均与官方 vLLM 一致。MultiPL-E 共 161 题，1CatRT 单路和 4 路均通过 **147 题**，对应的 vLLM 对照组通过 146 题和 147 题。
- [DeepSeek 工具调用](https://github.com/1CatAI/1CatRT/pull/1875) · 并发压测通过 **576/576** 次。[282K 与 378K 多轮代码审查](https://github.com/1CatAI/1CatRT/pull/1921)均找回全部预埋信息，未出现重复生成循环。
- [发行验收](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0) · 54 轮回归未发现 P0 故障。Ubuntu 24.04 实机通过 9 组 SM70 CTest，Ubuntu 22.04 容器完成安装与动态依赖检查。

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
<a href="docs/assets/wechat-group-qr-11-20261222.png"><img src="docs/assets/wechat-group-qr-11-20261222.png" alt="1CatRT 交流群 11 微信二维码" width="206"></a><br>
<sub>请在 2026 年 12 月 29 日前扫码</sub>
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

感谢 [@yangzhuxinyzx](https://github.com/yangzhuxinyzx)、[@TCat2003](https://github.com/TCat2003)、[@kabishou11](https://github.com/kabishou11)、[@youyoulyz](https://github.com/youyoulyz)、[@Jozkah](https://github.com/Jozkah) 和参与实测、排障与反馈的社区成员。

[SM70 模型验收](https://github.com/1CatAI/1CatRT/blob/v2.0.0/RELEASE.md#verification-status-matrix) · [SM70 部署指南](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md) · [SM86 报告](https://1catai.com/results/SM86/) · [架构与源码](docs/design/v2-codebase-guide-and-roadmap.md) · [更新日志](CHANGELOG.md)

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [贡献指南](CONTRIBUTING.md) · [MITNC-1.0](LICENSE) · [第三方声明](NOTICE)

<!-- 1CatAI modified this guide for the 1CatRT distribution. See LICENSE and NOTICE. -->
