# vLLM / vllm-ascend hidden state extract / return / aux relay 增量跟踪：2026-12-11

UTC 窗口：`[2026-11-27T01:49:24Z, 2026-12-11T02:11:44Z)`（本期两周）。采集截止：`2026-12-11T02:11:44Z`。覆盖 **vLLM 主仓**与 **vllm-ascend**；SGLang 侧见 [../sglang/sglang-extract-hidden-states-delta-2026-12-11.md](<../sglang/sglang-extract-hidden-states-delta-2026-12-11.md>)。

代码基准：vLLM `f24e97640356`（`2026-12-11T09:32+08:00`）；vllm-ascend `66afc7f081ad`（`2026-12-11T09:27+08:00`）。

本期两条深读：vLLM 侧 **#71024**（把上一期的 dtype 启发式升级成模型契约），Ascend 侧 **#23131**（xlite 放开 aux 消费类投机方法，**修正我之前的一个结论**）。

## 深读一（vLLM）：#71024 —— aux dtype 由模型显式声明

[[Spec Decode][PP] Let models declare the dtype of their aux hidden states](https://github.com/vllm-project/vllm/pull/71024)，`2026-12-07T21:42+02:00` 合入（5 文件，+42/-1）

上期我深读的 #69875 是从 `IntermediateTensors["hidden_states"].dtype` **推断** aux 缓冲的 dtype（启发式：残差流可能比模型 dtype 宽）。本期 #71024 把它改成**契约**：

```python
# vllm/model_executor/models/interfaces.py (EagleModelMixin)
# Dtype of the aux hidden-state taps; None means the model dtype.
aux_hidden_state_dtype: ClassVar[torch.dtype | None] = None
```

```python
# vllm/models/muse_spark/{amd,nvidia}/model.py
class MuseSparkModel(LlamaModel):
    # The aux hidden states are taken from the fp32 residual stream.
    aux_hidden_state_dtype = torch.float32

# vllm/v1/worker/gpu/pp_utils.py — allocate_intermediate_tensors
tensors[key] = torch.zeros(
    (max_num_tokens, decoder.config.hidden_size),
    dtype=decoder.aux_hidden_state_dtype or dtype,   # 原来固定用 dtype
    device=self.device)
```

测试参数化两档：`(float32 → float32)`「taps from a wider residual stream」与 `(None → bfloat16)`「undeclared: model dtype」。#69875 随之关闭——**启发式让位给声明**，这是这两期最干净的演进。

**NPU 判断**：Ascend 的 DeepSeek-V4 系列残差流保留 fp32（PP intermediate tensors 里就带 `FP32 mixing state`），必须显式声明 `aux_hidden_state_dtype`，否则接收缓冲仍按模型 dtype 分配、静默降精度。验收断言：**aux 槽位 dtype == 模型声明值**。

## 深读二（Ascend）：#23131 —— xlite 放开 EAGLE3 / extract_hidden_states / DFlash / DSpark

[[Feature][xlite] Support EAGLE3/extract_hidden_states/dflash/dspark speculative decoding](https://github.com/vllm-project/vllm-ascend/pull/23131)，`2026-11-28T15:10+08:00` 合入（4 文件，+82/-32）

**这条修正了我前几期的结论**：我曾在报告里把「xlite 拒绝带中间 hidden states 的投机方法（eagle3/extract_hidden_states/dflash/dspark）」写成硬约束（依据 `ascend_config.py` 的 `_validate_preconditions`）。现在它被放开，xlite 的约束只剩「不支持 PP（`pipeline_parallel_size > 1`）」。

四条改动：

1. **Gate**：`XliteGraphConfig` 现接受 `eagle3` / `extract_hidden_states` / `dflash` / `dspark`（此前与 `mtp` / `draft_model` 并列之外的全部拒绝），其余方法仍拒绝并在消息里列出支持列表。
2. **aux 层解析**：adapter 构建时用上游 `get_eagle3_aux_layers_from_config` 解析——spec-config 优先（`eagle_aux_hidden_state_layer_ids`），DFlash/DSpark 用 target 层并带 **+1 捕获语义**，再回落到模型默认层——并在 `Model.init` 之前写进 `xlite_config.aux_layer_ids`，与 vLLM 原生 `set_eagle3_aux_hidden_state_layers` 的契约对齐。
3. **捕获缓冲**：`XliteWrapper` 每层预分配 `[max_tokens, hidden_size]`，经 `forward_v2` 绑定的 `aux_outputs` 传入（空列表＝关闭捕获），返回 `(hidden_states, aux_hidden_states)` 并沿用与 hidden 相同的 **padded-row 契约**——于是 runner/speculator/图捕获/DP dummy run 都把它当原生 EAGLE3 模型看待。
4. **KV 注册**：用 `is_hidden_state_cache_spec` 把 hidden-state-only cache 排除在 xlite 注册之外。

作者给出的数据（aisbench ceval 416 题，DP=1、BF16、seed 42）：三档（xlite full / decode-only / aclgraph）精度相差 ≤1.93 点；接受长度 eagle3 1.47/1.51/1.62、dspark 3.91/4.01/4.20、dflash 2.72/2.69/2.61、**extract_hidden_states 1.01**（惰性，与上游 #65250 的成本结论一致）；eagle3/dspark 在 xlite 路径上相对原生接受率低 5–10%（吞吐信号，非精度问题）。

**NPU 判断**：这条把 Ascend 上「aux 捕获 → draft 消费」的**第四条路径**（xlite）也打通了；但 `+1 捕获语义` 正是 Ascend 反复踩坑的层号约定（#21022/#22122 早抓一层），xlite 路径需要单独验证一次层号。

## 其余条目（一句话）

- vLLM [#69064](https://github.com/vllm-project/vllm/pull/69064)（**已合入** 11-27）：VLM 的 hidden states 提取从 bug 报告变成功能合入。
- vLLM [#43671](https://github.com/vllm-project/vllm/pull/43671)：MiniMax-M2 的 EAGLE-3 aux 层号 **off-by-one**（又一例零基/一基混用）。
- vLLM [#71208](https://github.com/vllm-project/vllm/pull/71208)：为 Extract Hidden States 增加 Intel/XPU CI 作业——提取路径进入常规 CI。
- vLLM [#52184](https://github.com/vllm-project/vllm/pull/52184)：inkling 的 Eagle3 提取支持。
- vLLM [#65991](https://github.com/vllm-project/vllm/pull/65991)：关闭 extract_hidden_states decode draft 的 K=0 开关，仍 open。
- Ascend [#24114](https://github.com/vllm-project/vllm-ascend/issues/24114)（新，**实际缺口**）：`extract_hidden_states` + **PCP** 不可用——Ascend 910B2、`TP=1/PCP=2`、Qwen3-8B eager，在初始化 KV cache 时抛 `NotImplemented`。
- Ascend [#24215](https://github.com/vllm-project/vllm-ascend/pull/24215)（新，draft）：PCP 下的 eager 提取初版实现（走插件 class dispatch，不 patch 上游）。
- Ascend [#13606](https://github.com/vllm-project/vllm-ascend/pull/13606)：MRV2 下 eagle3 PP，跨段搬运 aux 用 **global target-layer 索引** + dummy buffer。
- Ascend [#24378](https://github.com/vllm-project/vllm-ascend/pull/24378)：`_maybe_add_hidden_state` 在 `@torch._dynamo.disable` 的 `forward` 里调 `vllm_version_is`，导致 Kimi K3 无法启用 FULL_AND_PIECEWISE ACLGraph——**aux/hidden 代码阻塞图捕获**的具体案例。

## 无实质进展与边界

- vLLM [#57736](https://github.com/vllm-project/vllm/pull/57736)、[#64320](https://github.com/vllm-project/vllm/pull/64320)、[#66785](https://github.com/vllm-project/vllm/pull/66785)、[#66050](https://github.com/vllm-project/vllm/pull/66050)：本期无实质合入。
- Ascend #21792（`hs_store_device=cpu`）本期无更新；#23131 已把 xlite 侧的 aux 捕获补齐，但 CPU-pages 仍然 open。

## 检索与复核

- [本期结构化数据](vllm-extract-hidden-states-delta-2026-12-11.json) · [本期 CSV](vllm-extract-hidden-states-delta-2026-12-11.csv)。
- 深读依据：`git show b0cc85e6a8`（#71024 全量）、`git show fb6c474582`（#23131 全量，含 PR 描述里的三档数据表）。未运行 GPU/NPU。

## 扫描覆盖

- 关键词：vLLM 9 短语、vllm-ascend 10 短语 × `updated:>=2026-11-27` + RFC + `created:` 四段切分；去重 3603 条（2950 PR + 653 Issue）/ 2309 条（1960 + 349）；候选 145 / 62 → 纳入 11 条（6 vLLM + 5 ascend）。
- 合入侧：窗口内 **1029**（vLLM）/ **611**（vllm-ascend）个提交（两周）。
