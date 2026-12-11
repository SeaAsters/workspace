# SGLang sampling mask 增量跟踪：2026-12-11

UTC 窗口：`[2026-11-27T01:49:24Z, 2026-12-11T02:11:44Z)`（本期两周）。采集截止：`2026-12-11T02:11:44Z`（第八期）。

代码基准：[官方 main `c54f69e493e8`](https://github.com/sgl-project/sglang/commit/c54f69e493e8c9bc74597ab9b69e554cb658824f)。sample mask 照旧只跟踪 SGLang。

本期趋势很明显：**mask 从「能不能返回」进入「返回的分布对不对」**——六条里有五条在扩边界（min-p、top-p-only、CUDA/Ascend verifier 模式），而主深读那条是纯粹的**正确性 bug**。

## 深读：#54739 / #54724 —— 投机 mask 取自「调整前」的输入

[[Fix] dflash: Capture sampling masks from adjusted verify inputs](https://github.com/sgl-project/sglang/pull/54739)（Fixes [#54724](https://github.com/sgl-project/sglang/issues/54724)，`open`，2 文件 + 263 行新单测）

### 问题：verify 前的 adjusting 被忽略了

投机 verify 在真正采样前会走一层 sampling pipeline，它会做两类调整：

- **watermark** 可能**返回一个新的 logits 张量**（例如把某些列置 `-inf`），并标记「这些请求行已经过滤过」；
- pipeline 会把 `sampling_info` 收窄成**真正参与 verify 的那些行**。

改前 DFlash/DSpark 的 mask 捕获用的是 `logits_output.next_token_logits`（**原始** buffer）与**外层** `batch.sampling_info`：

```python
sampling_info = batch.sampling_info          # 外层，未收窄
sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
    sampling_info,
    next_token_logits=logits_output.next_token_logits,   # 原始 logits
    ...)
```

于是 mask 描述的是**未调整**的分布。后果不是崩溃，而是 support 记错：某个 token 在原始 top_p 下被排除、在调整后其实合法，mask 却记成「不可能」，训练侧据此做 off-policy 校正就会用到错误的概率。

### 修法

```python
# dflash_worker_v2.py：删掉 sampling_info = batch.sampling_info
sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
    info,                                          # pipeline 产出的、已收窄
    next_token_logits=None if argmax_on_shard else logits,   # 调整后的 logits
    ...)

# dspark_worker_v2.py
next_token_logits=target_logits                    # 调整后的 target logits
```

### 证据（测试怎么钉住的）

新文件 `test_spec_sampling_mask_adjusted_inputs.py`（263 行）构造一个 watermark，`apply()` 返回**不同的** `adjusted_logits`（第一列置 `-inf`）并声明 `request_filtered_rows`；stub 掉 accept 后断言：

```python
def accept(*, sampling_info, **kwargs):
    verify_logits = kwargs.get("next_token_logits", kwargs.get("target_logits"))
    assert verify_logits is adjusted_logits          # 用的是调整后的张量
    assert sampling_info is not info                 # 用的是 pipeline 新建的 sampling_info
    assert sampling_info.top_ps.tolist() == [1.0]    # 已标记过滤，top_p 变为 1.0
    # Token 2 is excluded by stale logits or stale top_p, but is now legal.
```

最后那句注释就是 bug 的一句话总结：**用旧输入算出的 mask 会把「现在合法」的 token 标成不可能**。

### NPU 判断

Ascend 的 DFlash/DSpark verify 路径（含 #56799 接入的 fixed Ascend verifier）必须保证 mask 取自**与 verify 完全相同的**调整后输入与收窄后的行集合。验收断言建议直接照抄上面三条：`verify_logits is adjusted`、`sampling_info is not 外层`、`top_ps` 与过滤标记一致。

## 其余条目（一句话）

- [#56799](https://github.com/sgl-project/sglang/pull/56799)（新，**本期最该在 Ascend 上看**）：把采样 mask 捕获接到 Ascend 的 fixed verifier；配套 #56798 扩 CUDA verifier 模式。这是 #43517 合入后 NPU mask 能力的继续扩展——**不同 verifier 模式下的 support 必须逐个比对**。
- [#56790](https://github.com/sgl-project/sglang/pull/56790)（新）：无界 min-p 的 mask 捕获（此前受上界限制）。
- [#56791](https://github.com/sgl-project/sglang/pull/56791)（新）：DFlash/DSpark 支持「只开 top-p 不开 top-k」的 mask。
- [#57079](https://github.com/sgl-project/sglang/issues/57079)（新）：base64 的 logprob / sampling-mask / routed-experts 字段是 **host-endian**，大端主机会乱码——跨架构序列化隐患。

## 无实质进展与边界

- Ascend 支持 [#43517](https://github.com/sgl-project/sglang/pull/43517) 自 11-12 合入后**仍无设备侧复测**；本期新增的 #56799 正是补这一块的实现，但同样没有设备数据。
- [#47967](https://github.com/sgl-project/sglang/pull/47967)、[#43047](https://github.com/sgl-project/sglang/pull/43047)（本期关闭）、[#46080](https://github.com/sgl-project/sglang/pull/46080)、[#46186](https://github.com/sgl-project/sglang/pull/46186)：无实质进展。
- 背景：vLLM [#73371](https://github.com/vllm-project/vllm/pull/73371)（mask compaction 并行化 + int32 行偏移溢出）、[#70751](https://github.com/vllm-project/vllm/pull/70751)（稀疏 mask 解码 CPU 开销）未纳入判断。

## 检索与复核

- [本期结构化数据](sample-mask-delta-2026-12-11.json) · [本期 CSV](sample-mask-delta-2026-12-11.csv)。
- 深读依据：`gh pr diff 54739` 全文（两个 worker 的 hunk + 263 行新单测）；#54724 用 issue 正文。未运行 GPU/NPU。

## 扫描覆盖

- 8 个采样短语 × `updated:>=2026-11-27` + `created:` 四段切分；去重 3889 条（3499 PR + 390 Issue），采样主题候选 45 条 → 纳入 6 条。
- 合入侧：本地 main 窗口内 1316 个提交。
