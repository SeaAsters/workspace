# -*- coding: utf-8 -*-
"""Curated editorial content for the 2026-12-11 delta reports (sglang + vLLM)."""

SGL_HIDDEN = [
    dict(
        num=55681, kind="pr", cls="本期新建", prio="P0", activity="合入（深读：Qwen4-Exp aux 捕获接线）",
        analysis=(
            "[Feat] qwen4: Capture aux hidden states for EAGLE3 and DFlash drafts，`2026-12-09T15:08-08:00` 合入（2 文件，+30/-25）。**本期深读对象**。"
            "① `_prepare_attn_stage()` 增加可选 `captured: AuxHiddenStateList`，在 `attn_boundary.prepare()` 之后调用 `captured.capture(hidden_states)`——"
            "捕获点就是阶段边界残差；② `Qwen4ExpModel.forward` 的输出从「按 forward mode 变形的元组」统一成 **3 元组** "
            "`(hidden_states, hc_hidden_states, aux_hidden_states)`（idle 时 hc 为 None），VL 包装层再按 `layers_to_capture` 决定是否透出 aux；"
            "③ `Qwen4ExpForConditionalGeneration.forward` 里 `output.hidden_states = hc_hidden_states` 现在被 `not self.capture_aux_hidden_states` 挡住，"
            "避免 hc 流覆盖真正的 aux 输出。"
        ),
        npu="需实测：Ascend 的 Qwen4-Exp 若走同一捕获点，需要确认「捕获的是 hc-wide 流还是 hidden-width 流」——本 PR 只固定了管线，没有做 `attn_hyper_connection.mix` 收缩。",
        validation="合入提交自带单测；`qwen4_exp_mtp.py` 同步适配新 3 元组。本期未复测。",
    ),
    dict(
        num=43038, kind="issue", cls="前期补漏续跟", prio="P0", activity="被 stale bot 关闭（问题未答）",
        analysis=(
            "[Qwen4-Exp] aux-hidden capture at stage boundaries yields the hyper-connection-wide stream — intended width contract for consumers?"
            "核心问题：自 #41550 起 aux 在**阶段边界残差**处捕获，而 Qwen4-Exp 的边界残差是 hc-wide（`hc_count * hidden_size`），"
            "学习到的收缩 `attn_hyper_connection.mix(residual)` 发生在捕获点**之后**，因此消费方拿到的是 hc-wide 向量；"
            "DFLASH 类 draft 需要 hidden-width 契约，main @03ea13a545 上 DFLASH+Qwen4-Exp 在 decode 图捕获时崩溃。"
            "2026-12-08 由 **stale bot 以不活跃关闭**，并非已解决——#55681 随后只改了管线，宽度契约仍未在代码里固化。"
        ),
        npu="需实测：Ascend 若消费该 aux，必须显式确认宽度（hc-wide 还是 hidden-width），否则 draft 侧维度不匹配。",
        validation="关闭原因是 bot 不活跃；无维护者结论。",
    ),
    dict(
        num=54804, kind="pr", cls="本期新建", prio="P1", activity="合入",
        analysis=(
            "[Fix] pd: Require equal aux row sizes except for hidden states，`2026-12-03` 合入。PD 传输时校验各 aux 张量的行数一致，"
            "但把 hidden states 排除在外——正好与 #52507 的「aux 行数可与 hidden 不同」呼应，属同一契约的另一侧。"
        ),
        npu="需实测：Ascend 的 PP/PD 传输同样要按这条校验（hidden 行数可不同，其它 aux 必须一致）。",
        validation="合入提交自带测试；本期未复测。",
    ),
    dict(
        num=57101, kind="pr", cls="本期新建", prio="P2", activity="合入",
        analysis=(
            "[Fix] [AMD] dsa: Pass hidden states on the ROCm fused-fp8 prefill graph path，`2026-12-10` 合入。"
            "ROCm 的 fused-fp8 prefill 图路径漏传 hidden states，属「图路径里少传张量」的同类问题。"
        ),
        npu="需实测：Ascend 的 fused prefill 图路径同样需要逐项核对张量是否都传到位。",
        validation="合入提交；本期未复测。",
    ),
    dict(
        num=56477, kind="pr", cls="本期新建", prio="P2", activity="新建（模型接入）",
        analysis="[Feat] iquest_q1: Support auxiliary hidden-state capture。为新模型接 aux 捕获接口，延续「逐模型接线」的节奏。",
        npu="缺失：Ascend 侧该模型无对应实现。",
        validation="本期未复测。",
    ),
    dict(
        num=54420, kind="pr", cls="本期新建", prio="P2", activity="新建（发布分支回移）",
        analysis=(
            "[Feat] state_capturer: Backport native MTP/NextN hidden states capture to release/v1.0.0。"
            "把 MTP/NextN 的原生 hidden-state 捕获回移到 v1.0.0，说明该能力被判定为需要进稳定版。"
        ),
        npu="不适用：发布分支条目，仅作版本可用性参考。",
        validation="本期未复测。",
    ),
    dict(
        num=53074, kind="pr", cls="前期补漏续跟", prio="P1", activity="仍 open（12-10 更新）",
        analysis=(
            "[Fix] tbo: Rebase child extend offsets and capture aux hidden states in overlapped layers。上期新建、本期仍 open（12-10 更新），"
            "TBO 偏移与 overlap 层 aux 捕获两个问题尚未收口。"
        ),
        npu="需实测：Ascend 的 TBO+aux 组合仍待验证。",
        validation="本期未复测。",
    ),
    dict(
        num=51475, kind="pr", cls="前期补漏续跟", prio="P1", activity="仍 open（12-06 更新）",
        analysis=(
            "[Fix] api: Fix `return_hidden_states` on `/generate`（\"last\"、响应形状、单 prompt list）。跟踪三期仍未合入，"
            "0.5.22+ 上 `\"last\"` 依旧 400。"
        ),
        npu="缺失：Ascend 用户按文档调用同样会 400。",
        validation="本期未复测。",
    ),
]

SGL_SAMPLING = [
    dict(
        num=54739, kind="pr", cls="本期新建", prio="P0", activity="新建（深读：mask 必须描述 verify 实际输入）",
        analysis=(
            "[Fix] dflash: Capture sampling masks from adjusted verify inputs（Fixes #54724）。**本期深读对象**。"
            "verify 阶段在采样前会走一层 sampling pipeline（watermark 可能返回**新的** logits 张量并标记「已过滤行」，"
            "同时把 sampling_info 收窄到真正参与 verify 的行）。改前 DFlash/DSpark 用 `logits_output.next_token_logits`（原始 buffer）与**外层** "
            "`batch.sampling_info` 构造 mask，于是 mask 描述的是**未调整**的分布。"
            "修法：DFlash 删掉 `sampling_info = batch.sampling_info`，改用 pipeline 产出的 `info` 与 `next_token_logits=None if argmax_on_shard else logits`；"
            "DSpark 改用 `target_logits`。新增 263 行单测，用「watermark 返回带 -inf 列的新张量」复现：stub 的 accept 断言 "
            "`verify_logits is adjusted_logits`、`sampling_info is not info`、`sampling_info.top_ps == [1.0]`。"
        ),
        npu="需实测：Ascend 的 DFlash/DSpark verify 路径（含 fixed Ascend verifier）必须保证 mask 取自**与 verify 相同的**调整后输入；"
        "否则 mask 的 support 与实际采样分布不一致，trainer 的 off-policy 校正会基于不存在的 token 概率。",
        validation="作者侧 CPU 单测（`test_spec_sampling_mask_adjusted_inputs.py`，263 行）；本期未复测。",
    ),
    dict(
        num=54724, kind="issue", cls="本期新建", prio="P0", activity="新建 bug 报告",
        analysis=(
            "[Bug] DFlashWorkerV2 与 DSparkWorkerV2 从**pre-adjust** 的 logits / sampling_info 捕获投机 mask。"
            "最直观的后果：某个 token 在原始 top_p 下被排除、在调整后是合法的，mask 却会记成「不可能」，训练侧据此做校正会出错。"
        ),
        npu="缺失：Ascend 侧同一路径需要按 #54739 的逻辑核对。",
        validation="复现由 #54739 的新单测覆盖。",
    ),
    dict(
        num=56799, kind="pr", cls="本期新建", prio="P0", activity="新建（NPU mask 捕获）",
        analysis=(
            "[Feat] [NPU] eagle: Capture sampling masks with the fixed Ascend verifier。把采样 mask 捕获接到 Ascend 的 fixed verifier 上，"
            "并配套 #56798（CUDA 侧更多 verifier 模式）、#56791（top-p-only）、#56790（无界 min-p）。"
            "这是 #43517 合入后 Ascend mask 能力的继续扩展，值得单独跟进。"
        ),
        npu="**这是本期最该在 Ascend 上看的一条**：mask 捕获在不同 verifier 模式下的 support 必须一致，建议按模式逐个比对。",
        validation="作者侧单测；本期未复测。",
    ),
    dict(
        num=56790, kind="pr", cls="本期新建", prio="P1", activity="新建（无界 min-p）",
        analysis="[Feat] Sampling: Support unbounded min-p sampling-mask capture。此前 min-p 的 mask 捕获受上界限制，本条放开。",
        npu="需实测：Ascend 的 min-p 路径需同样支持无界捕获，且 support 与采样一致。",
        validation="本期未复测。",
    ),
    dict(
        num=56791, kind="pr", cls="本期新建", prio="P1", activity="新建（top-p-only mask）",
        analysis="[Feat] Speculative decoding: Support top-p-only sampling masks in DFlash and DSpark。覆盖「只开 top-p 不开 top-k」的生成配置。",
        npu="需实测：Ascend 上该组合是否也走同一 mask 路径。",
        validation="本期未复测。",
    ),
    dict(
        num=57079, kind="issue", cls="本期新建", prio="P2", activity="新建 bug 报告",
        analysis=(
            "[Bug] base64 编码的 logprob、sampling-mask、routed-experts 字段是 **host-endian**，在大端主机上会乱码。"
            "跨架构场景下的序列化问题，属「同一字段在不同主机上语义不同」的隐患。"
        ),
        npu="需实测：Ascend 主机是小端，但若与其它架构混部（如跨节点聚合）需显式约定字节序。",
        validation="用户报告；本期无修复。",
    ),
]

VLLM_HIDDEN = [
    dict(
        num=71024, kind="pr", cls="本期新建", prio="P0", activity="合入（深读：aux dtype 由模型声明）",
        analysis=(
            "[Spec Decode][PP] Let models declare the dtype of their aux hidden states，`2026-12-07T21:42+02:00` 合入（5 文件，+42/-1）。**本期深读对象**。"
            "在 `EagleModelMixin` 上新增 `aux_hidden_state_dtype: ClassVar[torch.dtype | None] = None`（None＝跟随模型 dtype），"
            "Muse Spark 的 AMD/NVIDIA 实现声明 `torch.float32`（「aux 取自 fp32 残差流」），"
            "`PPHandler.allocate_intermediate_tensors` 的 aux 槽位改用 `decoder.aux_hidden_state_dtype or dtype`。"
            "这是对上一期 #69875 的**契约化收口**：#69875 从 `hidden_states` buffer 的 dtype 推断（启发式），本期改成模型显式声明；"
            "#69875 已随之关闭。新测试参数化 `(float32 → float32)` 与 `(None → bfloat16)`。"
        ),
        npu="**仍需 Ascend 侧对齐**：vllm-ascend 的模型（DeepSeek-V4 系列 fp32 残差）需要显式声明 `aux_hidden_state_dtype`，"
        "否则接收缓冲仍按模型 dtype 分配、静默降精度。验收断言：aux 槽位 dtype == 模型声明值。",
        validation="作者侧 `test_eagle3_aux_hidden_states_pp.py` 新增用例；本期未复测。",
    ),
    dict(
        num=69064, kind="pr", cls="前期补漏续跟", prio="P1", activity="本期合入",
        analysis=(
            "[Feature][Spec Decode] Enable VLM hidden states extraction，`2026-11-27` 合入（`6dc0b3131b`）。"
            "上期作为 bug 报告提出的「VLM 提不出 hidden states」在本期落地为功能合入。"
        ),
        npu="需实测：Ascend 的多模态 target 仍需自己的路径。",
        validation="合入提交自带测试；本期未复测。",
    ),
    dict(
        num=43671, kind="pr", cls="前期补漏续跟", prio="P1", activity="持续跟进（12-10 更新）",
        analysis=(
            "[Model][MiniMax-M2] Fix EAGLE-3 aux hidden-state layer off-by-one。又一处「层号差一」：与 Ascend 的 #21022/#22122 同类，"
            "说明零基/一基混用是跨仓通病。"
        ),
        npu="需实测：Ascend 的 MiniMax 实现应一并核对层号基准。",
        validation="本期未复测。",
    ),
    dict(
        num=71208, kind="pr", cls="本期新建", prio="P2", activity="新建（CI 覆盖）",
        analysis="[CI][XPU] 为 Extract Hidden States 与 EC Filesystem Tiering 增加 Intel 作业——说明提取路径被纳入 XPU 的常规 CI。",
        npu="参考：Ascend 侧同类功能测试仍偏零散（见 #48569）。",
        validation="CI 变更；本期未复测。",
    ),
    dict(
        num=52184, kind="pr", cls="前期补漏续跟", prio="P2", activity="持续跟进",
        analysis="feat(inkling): add Eagle3 hidden state extraction support。为新模型补 Eagle3 提取，属模型侧扩展。",
        npu="缺失：Ascend 侧 inkling 无该支持。",
        validation="本期未复测。",
    ),
    dict(
        num=65991, kind="pr", cls="前期补漏续跟", prio="P2", activity="持续跟进（12-07 更新）",
        analysis="[Spec Decode] 关闭 extract_hidden_states decode draft 的开关（K=0），仍 open。",
        npu="需实测：Ascend 同一调度下 K=0 时 aux 仍需按请求返回。",
        validation="本期未复测。",
    ),
]
