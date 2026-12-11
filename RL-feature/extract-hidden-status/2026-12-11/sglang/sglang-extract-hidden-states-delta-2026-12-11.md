# SGLang extract / return / aux hidden states 增量跟踪：2026-12-11

UTC 窗口：`[2026-11-27T01:49:24Z, 2026-12-11T02:11:44Z)`（本期两周）。采集截止：`2026-12-11T02:11:44Z`（第八期）。

代码基准：[官方 main `c54f69e493e8`](https://github.com/sgl-project/sglang/commit/c54f69e493e8c9bc74597ab9b69e554cb658824f)（`2026-12-11T09:57+08:00`）。vLLM / vllm-ascend 见 [../vllm&vllm-ascend/vllm-extract-hidden-states-delta-2026-12-11.md](<../vllm&vllm-ascend/vllm-extract-hidden-states-delta-2026-12-11.md>)；采样 mask 见 [../../../sample mask/2026-12-11/sample-mask-delta-2026-12-11.md](<../../../sample mask/2026-12-11/sample-mask-delta-2026-12-11.md>)。

本期写法照旧：**1 条重点深读 + 其余一句话**。

## 深读：#55681 —— Qwen4-Exp 的 aux 捕获接线，以及它没回答的「宽度契约」

[[Feat] qwen4: Capture aux hidden states for EAGLE3 and DFlash drafts](https://github.com/sgl-project/sglang/pull/55681)，`2026-12-09T15:08-08:00` 合入（2 文件，+30/-25）

### 改了什么

1. **捕获点**：`_prepare_attn_stage()` 增加可选 `captured: AuxHiddenStateList`；在 `attn_boundary.prepare(hidden_states, forward_batch)` **之后**调用 `captured.capture(hidden_states)`，再把 hidden 交给该层继续算。即捕获发生在**阶段边界残差**处，与 #41550 引入的 `layer_boundary/stage.py` 契约一致。
2. **输出形状稳定**：`Qwen4ExpModel.forward` 原来随 forward mode 变形——非 idle 返回 `(hidden_states, hc_hidden_states)`，idle 时返回 `hidden_states` 或 `(hidden_states, aux_hidden_states)`。现在统一成 **3 元组** `(hidden_states, hc_hidden_states, aux_hidden_states)`（idle 时 hc 置 None），VL 包装层按 `layers_to_capture` 决定是否透出 aux。MTP 变体同步适配。
3. **不再让 hc 流覆盖 aux**：`Qwen4ExpForConditionalGeneration.forward` 里 `output.hidden_states = hc_hidden_states` 现在被 `not self.capture_aux_hidden_states` 挡住——开了 aux 捕获时，`hidden_states` 字段留给 aux 路径，避免两条语义打架。

### 它没回答的问题（#43038，被 stale bot 关闭）

[#43038](https://github.com/sgl-project/sglang/issues/43038) 问得很具体：Qwen4-Exp 的阶段边界残差是 **hyper-connection-wide**（`hc_count * hidden_size`），学习到的收缩 `attn_hyper_connection.mix(residual)` 发生在**捕获点之后**，所以消费方拿到的是 hc-wide 向量而非 hidden-width；DFLASH 类 draft 需要 hidden-width 契约，main `@03ea13a545` 上 DFLASH+Qwen4-Exp 在 decode 图捕获时就崩过。作者提议加一个「捕获前用该 stage 自己的 `mix` 收缩」的适配器。

该 issue 在 **2026-12-08 被 stale bot 以「不活跃」自动关闭**（我核对了 comments：只有 bot 一条，`state_reason=completed`），**不是被结论性解决**；#55681 次日合入，但只固定了管线与输出契约，**没有加收缩适配器**。所以：

> 结论：Qwen4-Exp 的 aux 捕获「能产出、能透出」，但**捕获宽度仍是 hc-wide**。消费方（DFLASH/EAGLE3 draft）是否接受这个宽度，取决于各自的 `hc_contract`/`mix` 是否在消费侧再做一次收缩——这需要实测确认，不能按「已修」处理。

**NPU 判断**：Ascend 若复用同一捕获点，必须先确定宽度语义（hc-wide 还是 hidden-width）。这与 Ascend 的 mHC 处理（`npu_hc_post_with_mean`、`hc_contract(hidden_states + residual)`）是同一件事的两端：**捕获点在哪，收缩就在哪确定**。

## 其余条目（一句话）

- [#54804](https://github.com/sgl-project/sglang/pull/54804)（**已合入** 12-03）：PD 传输要求各 aux 张量行数相等，但**把 hidden states 排除**——正好与上期 #52507（aux 行数可与 hidden 不同）互为契约两侧。
- [#57101](https://github.com/sgl-project/sglang/pull/57101)（**已合入** 12-10）：AMD DSA 的 fused-fp8 prefill 图路径漏传 hidden states，属「图路径少传张量」。
- [#56477](https://github.com/sgl-project/sglang/pull/56477)（新）：iquest_q1 接入 aux 捕获。
- [#54420](https://github.com/sgl-project/sglang/pull/54420)（新）：把原生 MTP/NextN hidden states 捕获回移到 `release/v1.0.0`。
- [#53074](https://github.com/sgl-project/sglang/pull/53074)：TBO 偏移 + overlap 层 aux 捕获，仍 open（12-10 更新）。
- [#51475](https://github.com/sgl-project/sglang/pull/51475)：`/generate` 的 `"last"` 回归跟踪三期仍未合入（12-06 更新）。

## 无实质进展与边界

- [#46320](https://github.com/sgl-project/sglang/pull/46320)（EAGLE3 PP relay）、[#48569](https://github.com/sgl-project/sglang/pull/48569)（NPU aux e2e）、[#52507](https://github.com/sgl-project/sglang/pull/52507)（上期深读）本期无更新。
- 本期没有新的「返回接口」；`return_hidden_states` 的可用性问题仍是 #51475。

## 检索与复核

- [本期结构化数据](sglang-extract-hidden-states-delta-2026-12-11.json) · [本期 CSV](sglang-extract-hidden-states-delta-2026-12-11.csv)。
- 深读依据：`git show 0f853ba642` 全文（含 MTP 适配）、#43038 的 issue 正文与完整 comments（确认是 stale bot 关闭）。未运行 GPU/NPU。

## 扫描覆盖

- 关键词 17 短语 × `updated:>=2026-11-27` + RFC + `created:` 四段切分；去重 3889 条（3499 PR + 390 Issue），hidden 候选 157 条 → 纳入 8 条。
- 合入侧：本地 main 浅克隆窗口内 **1316** 个提交（两周）。
