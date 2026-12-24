# 1CatRT V2 SM70 (Tesla V100) 部署指南

本文档面向 **1CatRT V2**，覆盖基于纯 Rust 2024 单二进制 `onecat` 与预编译 AOT SM70 CUDA 算子库 `lib1cat_sm70.so` 的完整生产部署流程。

> 旧版 Python/PyTorch V1（`vllm serve`）已只读归档至 `release/v1.6` 分支与 `v1.6.1` Tag。V2 无需 Python 运行时、无需 PyTorch、无需配置 `VLLM_SM70_*` 环境变量。

---

## 一、环境要求与启动前体检

- **GPU**：NVIDIA Tesla V100（SM70，16GB / 32GB，SXM2 NVLink 或 PCIe），驱动支持 CUDA 12.x
- **构建依赖**（仅源码编译需要）：CUDA Toolkit 12.8（最低 12.0）、CMake >= 3.20、Ninja、Rust `1.95.0`（见 `rust-toolchain.toml`）
- **配对升级**：`onecat` 与 `lib1cat_sm70.so` 必须同版本配对部署，启动时强制校验 ABI

启动服务前先运行硬件体检（检查 SM70 型号、显存、ECC、时钟频率与 NVLink 拓扑）：

```bash
onecat doctor
# 供 1Cat Studio 或自动化脚本读取的机器可读 JSON：
onecat doctor --json
```

若 GPU 处于空闲 P8 低频（如 `135 MHz`），建议在生产主机锁定 SM 时钟以获得稳定低延迟：

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1380,1530
```

---

## 二、快速部署（单机 TP1 / TP2 / TP4）

`onecat serve` 默认自动探测 `--tp`、按显存规划上下文，并启用 Prefix Cache、Tool Calling、多图 Vision 和受支持的自适应投机解码。首次传入 Hugging Face Safetensors 或 GGUF 权重时，引擎会用 Rust 自动流式打包为 `.1cw` 并缓存至 `~/.cache/1cat/packs`（或 `--cache-dir`）。

### 1. 预检执行计划（不加载权重）

```bash
onecat plan --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --json
```

预检按所选设备的总显存、当前空闲量和 `--gpu-memory-util` 估算预算。权重加载后，各卡按实际权重占用和剩余显存复核预算。启动时以所有参与卡中最少的可用 KV 块数为准，扣除图执行保留块。共享 GPU 上其他任务仍可能在预检后占用显存。

省略 `--max-context` 可自动限制上下文。显式指定超过可用容量的值时，默认启动失败并报告上限。优先降低该值或让引擎自动选择。`--no-strict` 允许下调上限，也会放宽其他执行计划检查。服务就绪后用 `/v1/models` 的 `max_model_len` 确认单请求上限，所有并发请求共享 KV 池。

如果执行计划已启用同卡 Mini-PD，可在 `onecat plan`、`onecat bench` 和 `onecat serve` 中加上 `--compact-prefill-lane`。该选项默认关闭。它将独立预填区的全卡分块上限设为 1024 token 与受限分块中的较大值，保留原有硬件要求和 SM 分配。若分块因此缩小，单独到达的长请求会先用主路径的大分块，出现短请求竞争时可在分块边界转入独立预填区。多条长请求同时到达时，较小的分块可能延长预填时间。

比较开关前后的 Mini-PD 分块、预留显存和实际 KV 容量。无论是否开启此选项，若任一卡在 CUDA Graph 捕获后的空闲显存低于独立预填区的预算，启动时会跳过该分区并记录原因。已分配的 KV 池保持原大小。

选择 `--kv-backend hostkv` 时，若加载权重后或唤醒时的实测余量放不下独立预填区，所有卡会一起改为只用主路径，并在日志中记录原因。唤醒不改变已公布的 KV 块数。显式指定 `--compact-prefill-lane` 时不会这样回退，启动或唤醒会直接失败。

Qwen4 的稀疏注意力（QSA）用一份压缩索引挑选要读的历史页。在 `plan`、`bench` 和 `serve` 中，`--kv-backend hostkv` 默认将 FP16 索引分散到各卡以节省显存。原生 GPU、HiCache 和 Unified 默认每卡保留完整 FP16 索引。显式指定的 `--qsa-index` 优先。

| `--qsa-index` | 每卡每层每 16 token（TP2 / TP4） | 说明 |
|---|---:|---|
| `replicated-fp16` | 1024 B / 1024 B | 沿用原有的选页方式，部分批次仍会跨卡汇总 |
| `sharded-fp16` | 512 B / 256 B | 保存相同的索引值，选页时每个查询分块跨卡汇总一次 |
| `sharded-int8` | 264 B / 132 B | 占用最小，汇总次数相同；索引经过 INT8 舍入，可能选中不同的页 |

该选项与 `--kv-codec` 相互独立，启动后不会切换。分片要求 TP2 或 TP4、模型带 QSA 索引且 KV 块为 16 token，不满足时启动失败并说明原因。两种分片都会改变选页的通信和耗时，部署前请用自己的负载比较速度和输出质量。

#### 高容量 Host KV

长上下文受显存容量限制时，可在 `plan`、`bench` 或 `serve` 上显式选择 `--kv-backend hostkv`。默认 `native` 保留原有 GPU、HiCache 和 Unified 选择规则。一个实例只使用一套后端。高容量模式保留 GPU 前缀缓存，关闭原生主机池，不能同时指定正数 `--hicache-gb`。

高容量模式在主机内存中为活动 KV 留出空间。GPU 保留热页、读窗口和 QSA 索引。注意力直接读命中的热页，缺页时才从主机补回。后端负责写回及前缀快照，等待恢复的请求要等所有卡完成，其他可运行请求可以继续。频繁缺页或同时保存前缀时，PCIe 流量可能拖慢解码。

以下示例用同一组参数先估算容量，再启动服务。将 `MODEL` 指向本机的 Flash-Next NVFP4 模型。按实际主机余量调整 40 GiB 的实例预算。

```bash
MODEL=/path/to/Flash-Next-NVFP4
args=(--model "$MODEL" --tp 4 --kv-backend hostkv --hostkv-ram-gb 40
      --kv-codec int8 --mtp-steps 5 --max-context 262144 --max-concurrency 8)
onecat plan "${args[@]}" --json
onecat serve "${args[@]}" --host 127.0.0.1 --port 18000
```

- **适用范围**　单机 PP1，TP2/DCP1 或 TP4/DCP2，Qwen4 MoE 的全部注意力层带 QSA 索引，使用 GDN 状态及 16 token 的块。需开启前缀缓存。可选无草稿、单层原生 MTP 或带滑动窗口的 DFlash2。主 KV 可用 FP16、INT8、FP8 或 TQ4-NC，具体取决于模型和算子。索引精度由 `--qsa-index` 单独决定。
- **主机内存**　`--hostkv-ram-gb` 只用于高容量模式，单位 GiB，所有卡合计。省略或传 0 时自动估算。引擎结合可见的主机与容器限额，从可用量中预留总量的 1/32（最少 4 GiB，最多 16 GiB），显式值再限制结果。活动 KV 优先，快照空间不足时可以少存或不存。这个预算只覆盖该后端。部署时请为权重、其他进程和系统留出空间，按机器设置锁页权限及 NUMA 亲和性。
- **嵌套容器**　自动估算只能看到进程可读的内存限额。若容器内的 `/proc/meminfo` 显示整台宿主机的内存，且看不到外层更小的限额，自动预算可能过大，系统可能终止服务。请为内层容器设置可见的内存上限，或按外层实际可用量给 `--hostkv-ram-gb` 指定正值，并为其他用量留出空间。
- **在途批次**　保存和恢复各允许最多两批在途。每张卡仍用一个保存线程和一个恢复线程，同方向依次复制。每批收齐各卡的成功回执后才能发布。
- **多卡保存前缀**　默认各卡并行复制。如果多卡同时向主机复制的总带宽低于单卡，且保存时解码停顿变长，可用 `--hostkv-serial-save` 让同一实例内的 GPU 轮流复制每一块快照到锁页暂存区。主机内存间的复制、前缀恢复和活动 KV 写回仍可并行。不同实例各自调度。各卡有独立传输通道时，轮流复制可能延长保存时间。请在同一负载下比较解码帧间隔、前缀发布时间和回访命中。
- **并发容量**　`plan` 和 `serve` 省略 `--max-concurrency` 时，从高到低选择能容纳至少一条满长请求的首个可用档。`bench` 默认取 `--concurrency` 与 16 的较大值。跨命令比较时请显式指定相同的上限。较高并发也会占用更多解码热槽。需要多条满长请求时，可用不同的 `--max-concurrency` 试算。查看 `plan --json` 的 `high_capacity.blocks` 和 `full_context_seqs`。前者是可用块数，后者是独立满长序列的规划上限，可能低于 `--max-concurrency`。例如 524,288 个可用块可容纳 16 份各 524,288 token 的历史，每份都要给生成和草稿留位置。显存还要放索引、热页和窗口，加主机内存未必能提高上限。加载后以所有卡中余量最小的一张为准。
- **RAM 回访**　启动和唤醒后，查看日志 `Host KV plan holds on all ranks` 中的 `snapshot_bytes_per_rank`。该额度包含最多一份可借用映射尾页的状态，不能与完整映射区大小相加。保存优先使用普通内存，索引始终留在普通内存。只有各卡均未将这段尾页交给 KV 时，才可借给状态使用。若快照额度为 0，活动 KV 仍能从 RAM 补页，GPU 前缀缓存仍可用，但被逐出的前缀检查点无法从 RAM 恢复。需要 RAM 回访时，可尝试降低并发或上下文上限，或在主机有余量时提高显式 RAM 上限。规划会优先满足活动块，新增预算可能全被活动块用完。请复核每卡额度和实际命中。
- **快照源槽**　保存完成前，GPU 上的源槽仍被占用。规划器先确定活动块数。启用 Lane 且有 RAM 快照额度时，规划器从可借热槽的显存余量中优先预留最多一批源槽。建池时按各卡实测余量重新检查前缀状态比例上限。以启动日志中各卡 `snapshot_slots` 的最小值为准。源槽不足时可能跳过保存，后续回访需重算。
- **核实效果**　服务就绪后查看 `/v1/1cat/status` 的 `kv.hostkv`。看 `ram_endpoints` 了解已发布的端点，看 `prefix.restores` 和 `prefix.extra_tokens` 确认请求实际利用了恢复结果。空闲时采集的 `page_in_bytes` 和 `write_back_bytes` 可用于比较活动页流量，缺字段表示暂无采样。休眠会清空历史，唤醒时重新检查内存和显存，保留已承诺的活动块数。

#### PCIe 上的 Mini-PD（实验选项）

四张 V100 32GB 运行 Flash-Next NVFP4（TP4、PP1、DCP2、INT8 KV、原生 MTP，无 DFlash2）时，可给 `onecat plan`、`onecat bench` 或 `onecat serve` 加 `--pcie-prefill-lane`。该选项默认关闭，适用于缺少完整 NVLink 互联的机器，自动使用紧凑分区。完整 NVLink 互联仍按原规则规划。升级时请同步更新 Rust 程序和 SM70 库。默认在主流预填。显式开启后才允许使用 16 个 SM 的预填通道。此开关与 `--no-prefill-lane` 互斥。

`plan` 只做预算。启动时，主通信器和独立预填通信器都必须通过全卡两两直连验证。任一通信器回退到主机映射，服务就只用主路径。若第二次探测才回退，KV 池已分配，容量保持不变。选择 `--kv-backend hostkv` 时，第一次探测就回退会按主路径重新计算 KV 容量。检查日志中两次 `using verified direct PCIe P2P collectives` 和 rank 0 的 `hardware-disjoint SM partitions ready`。PCIe 直连不会启用 NVLink 专用融合。

此选项适合优先保障后台流式输出连续性的场景。分区会减少可用 KV 容量，解码繁忙时长提示的首 token 等待时间可能明显增加。比较时请同时记录实际可用 KV、长提示耗时和后台输出停顿。

### 2. Qwen3.8-27B-NVFP4（内置 MTP-4，4×V100）

```bash
onecat serve \
  --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 \
  --tp 4 \
  --mtp-steps 4 \
  --host 0.0.0.0 \
  --port 18000
```

如需长上下文（如 64K–256K），可启用 INT8 KV 编码：

```bash
onecat serve \
  --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 \
  --tp 4 \
  --kv-codec int8 \
  --mtp-steps 4 \
  --port 18000
```

### 3. Qwen4-35B-A3B-FP8 + DFlash2-7（4×V100）

```bash
# 直启并挂载外置 DFlash2 草稿模型（自动打包缓存，默认启用最多 7 步草稿）
onecat serve \
  --model /path/to/models/Qwen4-35B-A3B-FP8 \
  --dflash2-dir /path/to/models/Qwen4-35B-A3B-DFlash2 \
  --tp 4 \
  --port 18000

# 若已提前通过 `onecat pack` 生成 .1cw 权重包，可直接指定 --pack-dir：
onecat serve \
  --model /path/to/models/Qwen4-35B-A3B-FP8 \
  --pack-dir /path/to/packs/qwen4_tp4 \
  --tp 4 \
  --mtp-steps 7 \
  --port 18000
```

### 4. Gemma 4（E2B / E4B / 26B-A4B MoE / 31B Dense）

```bash
onecat serve \
  --model /path/to/models/gemma-4-26b-a4b \
  --tp 4 \
  --port 18000
```

### 5. 离线打包与缓存管理

```bash
# 提前离线打包为 .1cw（支持 Safetensors 与 GGUF）
onecat pack --model /path/to/hf_or_gguf --out /path/to/packs/my_model_tp4 --tp 4

# 查看与清理透明自动打包缓存（默认 ~/.cache/1cat/packs）
onecat cache ls
onecat cache clear
```

---

## 三、多机流水线并行（DeepSeek-V4.1 `PP4×TP4` + Engram + DSpark5）

跨 4 台 4×V100 节点部署 `DeepSeek-V4.1-Flash` 时：

1. **Engram 侧车文件**：将 `engram_hash.safetensors`、`engram_small.safetensors` 以及对应 stage 的 `engram-01.rows` / `engram-14.rows`（及同名 `.json` 元数据）放在模型目录、权重包目录或其 `engram/` 子目录下，或通过环境变量 `ONECAT_ENGRAM_DIR=/path/to/engram` 指定。
   - **生成方法**：侧车集可以直接从 HuggingFace checkpoint 生成（无需 GPU）——
     `onecat engram --model /path/to/DeepSeek-V4.1-Flash --out /path/to/engram`。
     该命令会原样抽取 `engram_hash.safetensors`（`model.engram_token_map` / `engram_primes` / `engram_offsets` / `engram_multipliers` 四张量）与 `engram_small.safetensors`（各 Engram 层的 `q_weight` / `k_weight` / `wkv.weight` / `wkv.scale`），并按层把 `layers.<L>.engram.embed.weight` + `.scale` 重排为 264 字节/行的 `engram-<L>.rows`（E4M3 码 + E8M0 scale，逐行交错）与 `.json` 元数据；层号默认读 `config.json` 的 `engram_layer_ids`，亦可用 `--layers 1,14` 覆盖。写入完成后默认会把 `.rows` 文件完整读回并校验 CRC32（曾在 C4140 节点上出现 SATA 链路错位页导致 NaN 嵌入），加 `--no-verify` 可跳过。若 checkpoint 缺少上述张量，命令会逐一列出缺失项。
2. **DSpark5 草稿侧车**：将 DSpark `.1cw` 权重放在 `<pack_dir>/dspark`、`<pack_dir>/dsv41_dspark` 或同级 `../dspark` / `../dsv41_dspark` 目录，或在末级 stage 节点通过 `ONECAT_DSPARK_DIR=/path/to/dspark_pack` 显式指定。
3. **启动 Stage 0（Master）与 Stage 1..3（Workers）**：

```bash
# 节点 0 (Stage 0 / Master，提供 HTTP 服务)
onecat serve \
  --model /path/to/models/DeepSeek-V4.1-Flash \
  --pack-dir /path/to/packs/dsv41_stage0 \
  --tp 4 --pp 4 --pp-stage 0 \
  --pp-master 0.0.0.0:29500 \
  --host 0.0.0.0 --port 18000

# 节点 1..3 (Stage 1..3 / Workers；在 Stage 3 上可设置 ONECAT_DSPARK_DIR)
ONECAT_DSPARK_DIR=/path/to/packs/dsv41_dspark \
onecat serve \
  --model /path/to/models/DeepSeek-V4.1-Flash \
  --pack-dir /path/to/packs/dsv41_stage3 \
  --tp 4 --pp 4 --pp-stage 3 \
  --pp-master <stage0_ip>:29500
```

> 多机 InfiniBand 通信通过 `libnccl.so.2` 延迟动态加载（`dlopen`），仅多机 PP 部署需要在宿主机安装 NCCL 运行时。

---

## 四、多实例前缀感知负载均衡（`onecat router`）

当部署多个独立 `onecat serve` 实例（Data Parallel）时，可使用内置 SGLang 风格 Radix 前缀感知路由器统一对外暴露：

```bash
onecat router \
  --workers http://10.0.0.11:18000,http://10.0.0.12:18000 \
  --tokenizer /path/to/models/Qwen4-35B-A3B-FP8/tokenizer.json \
  --host 0.0.0.0 \
  --port 18000
```

---

## 五、Docker 生产容器部署

`docker/Dockerfile.v2` 构建零 PyTorch、零 Python 的极简 CUDA 12.8 运行时镜像：

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.0.0 .

docker run --gpus all --ipc=host \
  -p 18000:18000 \
  -v /path/to/models:/models:ro \
  -v /path/to/onecat-cache:/var/cache/onecat \
  1catrt:2.0.0 \
  serve --model /models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --mtp-steps 4 --port 18000
```

---

## 六、服务接口、安全加固与验收

### 常用端点

- **OpenAI 兼容 API**：`POST /v1/chat/completions`、`POST /v1/completions`、`POST /v1/responses`、`POST /v1/embeddings`、`GET /v1/models`、`POST /tokenize`
- **Anthropic Messages API**：`POST /v1/messages`（流式/非流式、`thinking`、`tool_use`）
- **运维与 1Cat Studio 遥测**：`GET /health`、`GET /ready`、`GET /metrics`（Prometheus）、`GET /v1/1cat/status`

### 排查流式停顿和投机宽度

单机 TP 下，长提示词与已开始输出的请求共存时，引擎按近期预填充耗时调整分块，块间允许解码。纯预填充仍使用配置的块大小。该策略会让长请求等待部分解码工作。评估时同时记录长请求首字时间、已有流的最大输出间隔和两者完成时间。

查看 `GET /v1/1cat/status` 的以下字段。调度器重建后计数重新开始。

| 字段 | 含义 |
|---|---|
| `kv.capacity_tokens` | 全部请求共享的 GPU KV 容量，已排除保留块 |
| `inference.prefill_yields` | 提示词尚未处理完时插入的解码轮数 |
| `model.speculative.cost_samples_by_k` | 按草稿宽度 1 到 7 排列的耗时样本数。单次计时从派发到收齐同步回执，按整个批次计一次。掩码、缓存搬运和未发起同步的轮次不计入 |
| `model.speculative.cost_overrides` | 成本策略给出不同于接受率策略的宽度建议次数，含探测。实际调度还要检查上下文、KV 和状态槽 |

使用 `--no-spec-dynamic` 可固定投机宽度做回归对照。普通解码请求仍可与投机请求分组轮转。固定宽度基准无法反映在线混合负载的等待时间。

### 生产安全参数

- `--api-key <SECRET>`：启用 `Authorization: Bearer` / `x-api-key` 鉴权（`/health`、`/ready`、`/metrics` 免鉴权）
- `--cors-allow-origin none`（或显式域名）：关闭默认 `*` CORS
- `--max-body-mb 32` / `--max-queue-depth 256` / `--request-timeout-s 3000`：保护服务免受请求队列与内存耗尽
- 多模态媒体默认禁止本地 `file://` 读取与私网 SSRF（仅在受控目录下按需配置 `--allowed-local-media-path`）

### 上线前验收与基准测试

```bash
# Track A（关闭动态草稿宽度，固定 K 测真实 ms/round）
onecat bench --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --concurrency 1 --no-spec-dynamic

# 在线 HTTP 冒烟与基线回归验收
onecat verify --base-url http://127.0.0.1:18000 --model <served-name> --json-out verify.json
```
