# Trellis / MTP 后续优化方向（暂不动高风险通用层）

本文记录 Mistral-5-Nano LookAtMyQuant trellis + MTP 在 4×V100 TP4 上的剩余优化空间。原则：**只动 trellis/MTP 隔离路径，不动全模型共享注意力/GEMM/通信主路径**；后续若要做高风险优化，必须单独评审并带完整回归门禁。

## 当前基线（本轮 low-risk 优化后）

- prefill（1024 / 4096 / 16384 token）：**5249.8 / 6122.1 / 6161.0 tok/s**
- decode 无 MTP：**131.3 tok/s**（TPOT 7.62 ms）
- MTP bench（`--mtp-steps 3 --no-spec-dynamic`）：**342.4 tok/s**，ms/round 11.50，平均交付 3.94 tokens/round
- pelican 512K MTP：**195.3 tok/s** decode、**1049.9 tok/s** prefill（`1Cat_Runtime_feat/benchmarks/pelican_20261229_step5_mtp/`）
- 30B 稠密 main/feat（非 trellis 回归）：prefill 5427.5 / 5434.2、TPOT 7.08 / 7.08、decode 141.3 / 141.3 tok/s
- 数值合同：CPU FP64 参考，`max_abs < 0.005`、`max_rel < 0.05`；TP4 `I=128/1024` 与 MTP 贪心一致

## 已完成的 trellis 专属优化

1. TP4 旋转分解：本地 `H_I` + 跨 rank `H_tp` 混合，消除 4 rank 重复全宽 WHT。
2. Prefill BM32×BN32 HMMA884 内核：SG 码字复用、双缓冲 shared、2-word 窗口提取。
3. Decode 成对列 GEMV：按活跃组数选择 2/4/8 列/lane，成对列共享码字窗口与 `half2` 激活。
4. `M<=6` 使用 1-warp 融合路由器（decode/MTP verify/draft）。
5. 旋转蝶形成对索引映射（`K=768` Paley 与 2 的幂路径），消除分支和重复线程工作。
6. 空专家组在加载 LUT 前早退，减少 `ng_max > 实际组数` 时的 block 开销。

## 后续可做（trellis / MTP 专属，低到中风险）

按优先级排序，均建议保留旧路径 fallback 并单独提交：

1. **旋转 kernel 继续压缩**：warp-shuffle 级 WHT（减少 `__syncthreads`）、`mix_gathered` 的 `tp=4` 特化展开、小 S 的 block/grid 调参；当前 decode 每层旋转约 10–12 µs，仍有约 0.1–0.2 ms/round 空间。
2. **Decode 码字读取**：半 warp 协作加载 SG 的 3–5 个 word 后 `__shfl_sync` 广播，减少全局 load 指令；权重组预取/软件流水。
3. **MTP 小 batch 专用路径**：verify `M=4` / draft `M=1` 的 `kCols` 阈值与 block 行数按 `ng_max`/`M` 细调；检查 `M<=8` 的 m8 packed 路径能否覆盖 trellis MoE；`route_sum`/router 与 MoE 的融合。
4. **Prefill HMMA 变体**：BN64 / 更大 BM、异步拷贝或更细双缓冲、LUT bank-conflict 复制、跨 N 行共享码字窗口；注意 shared 占用与 occupancy。
5. **加载期权重预打包**：把 trellis 码字/窗口在 pack 阶段重排为更适合 GEMV 的布局；需先证明净收益且显存增量可接受。
6. **MTP 专属中风险项**：draft/verify 的 lm_head 快速路径、CUDA graph bucket 细分、动态投机策略；会触及引擎调度，需单独评审并回归所有 MTP 模型。

## 暂不动的高风险方向（全模型共享层）

以下占 decode/MTP 约 60–70%，是继续大幅提升（decode 200+ / MTP 400+）的必经之路，但会影响所有模型，**当前明确不做**：

- 共享 attention/DSA（`dcp_token_sparse_mqa_*`）与 GDP/GDN decode 内核
- 共享 FP8/FP16 GEMM（cutlass tensorop、`fp8_block_tc`、`fp16_tc`、`volta_*gemm`）
- 共享通信（`p2p_allreduce_push_*`、`p2p_ll_allgather_*`、`p2p_allgather_direct4`）
- 共享 lm_head / vocab 投影内核与通用 graph bucket 配置

如未来启动：必须新内核或严格 shape/模型门控 + 旧路径 fallback，逐项做 trellis、30B main/feat、CTest/audit/hygiene 双轨 A/B，禁止直接改共享主路径语义。

## 约束与门禁

- 运行时保持 **Rust 2024 + AOT 预编译 CUDA 内核**，零 Python/PyTorch/vLLM/Triton 运行时，零 `getenv`，`lmem = 0B`。
- 每步独立原子提交；`test_moe_trellis`（5 速率 + TP4 + TP4 `I=1024`）、`test_abi_layout`、Rust workspace（1,629 passed / 0 failed）、完整 CTest（93 项：92 passed / 1 skipped）、`audit-ptx --strict`（`max_lmem=0B`）、source hygiene、真实 `onecat bench`/pelican、30B main/feat 对比通过。运行完整 CTest 前需停止占用显存的推理服务并恢复默认 300 W 功耗上限，否则显存不足或降功耗会导致批量 OOM/性能阈值失败。
