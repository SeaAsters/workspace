# -*- coding: utf-8 -*-
"""Curated editorial content for the vllm-ascend half of the 2026-12-11 report."""

VLLM_ASCEND = [
    dict(
        num=23131, kind="pr", cls="前期补漏续跟", prio="P0", activity="合入（深读：xlite 放开 aux 消费类投机方法）",
        analysis=(
            "[Feature][xlite] Support EAGLE3/extract_hidden_states/dflash/dspark speculative decoding，`2026-11-28T15:10+08:00` 合入"
            "（4 文件，+82/-32）。**本期深读对象**。要点："
            "① **Gate 放开**：`XliteGraphConfig` 现在接受 `eagle3` / `extract_hidden_states` / `dflash` / `dspark`（此前这四类被显式拒绝），"
            "其余仍拒绝并在消息里给出支持列表；② **aux 层解析**：在 adapter 构建时用上游 `get_eagle3_aux_layers_from_config` 解析"
            "（spec-config 优先：`eagle_aux_hidden_state_layer_ids`；DFlash/DSpark 的 target 层带 **+1 捕获语义**；再回落到模型的默认层），"
            "并在 `Model.init` 之前写进 `xlite_config.aux_layer_ids`；③ **捕获缓冲**：每层预分配一个 `[max_tokens, hidden_size]` buffer，"
            "经 `forward_v2` 绑定的 `aux_outputs` 传入（空列表则关闭捕获），返回 `(hidden_states, aux_hidden_states)` 并沿用与 hidden 相同的 **padded-row 契约**；"
            "④ **KV 注册**：用 `is_hidden_state_cache_spec` 把 hidden-state-only 的 cache 排除在 xlite 注册之外。"
            "PR 给出 ceval 416 题在 xlite full / decode-only / aclgraph 三档下的精度（相差 ≤1.93 点）与接受长度"
            "（eagle3 1.47/1.51/1.62、dspark 3.91/4.01/4.20、dflash 2.72/2.69/2.61、extract_hidden_states 1.01）。"
        ),
        npu=(
            "**这条修正了我前几期的一个结论**：我曾在报告里把「xlite 拒绝带中间 hidden states 的投机方法」写成硬约束，"
            "现在它被放开，约束只剩「xlite 不支持 PP（pipeline_parallel_size>1）」。"
            "另外 PR 自述 `extract_hidden_states` 的 drafter 接受率 ≈1.00（惰性），与上游 #65250 的成本结论一致；"
            "eagle3/dspark 在 xlite 路径上相对原生有约 5–10% 接受率下降，属吞吐信号、不是精度问题。"
        ),
        validation="作者侧 aisbench 三档精度与接受长度数据；本期未复测（无 Ascend 设备）。",
    ),
    dict(
        num=24114, kind="issue", cls="本期新建", prio="P0", activity="新建（PCP 缺口）",
        analysis=(
            "[Feature] Support hidden-state extraction with prefill context parallelism (PCP)。报告给出具体环境：Ascend 910B2、`TP=1, PCP=2`、"
            "Qwen3-8B（BF16、eager）、标准 file connector —— 初始化 KV cache 时就停住并抛 `NotImplemented`。"
            "也就是说 **PCP 与 extract_hidden_states 的组合尚不可用**，而这正是 RL 抽特征常开的口子。"
        ),
        npu="这是本期 Ascend 侧最实际的缺口：需要评估是「明确拒绝并给出提示」还是「补支持」。",
        validation="用户环境复现；本期无修复。",
    ),
    dict(
        num=24215, kind="pr", cls="本期新建", prio="P1", activity="新建（PCP 草稿实现）",
        analysis=(
            "[Feature] Support eager hidden-state extraction with PCP。针对上面缺口的初版实现：extract speculator 使用规范槽位做 global batch 还原，"
            "走插件既有 class dispatch 与 connector 注册，不 monkey patch 上游 model runner。仍是 draft。"
        ),
        npu="需实测：PCP 分片下 aux 行数与 global batch 还原必须一一对应。",
        validation="draft；本期未复测。",
    ),
    dict(
        num=13606, kind="pr", cls="前期补漏续跟", prio="P1", activity="持续跟进（12-08 更新）",
        analysis=(
            "[Feature] support eagle3 pp in mrv2：跨 PP 搬运 Eagle3 aux hidden states，使用 **global target-layer 索引**与匹配的 dummy buffer。"
            "与上游 #66177 的「relay 集中化」是同一目标的 Ascend 版本。"
        ),
        npu="需实测：global 层号 + dummy buffer 在 Ascend PP 切分下要与 aux 槽位顺序一致。",
        validation="本期未复测。",
    ),
    dict(
        num=24378, kind="pr", cls="本期新建", prio="P1", activity="新建（图捕获被 hidden 状态代码挡住）",
        analysis=(
            "[BugFix][Model] Enable FULL_AND_PIECEWISE / PIECEWISE ACLGraph for Kimi K3：`_maybe_add_hidden_state` 在 `forward()` 里调用 "
            "`vllm_version_is(\"0.34.0\")`，而 `forward` 被 `@torch._dynamo.disable` 装饰，导致 `torch._dynamo.exc.Unsupported`，"
            "于是图捕获无法启用。属「aux/hidden 状态代码阻塞图模式」的具体案例。"
        ),
        npu="需实测：Ascend 上任何在 forward 里做版本判断/动态分支的 aux 代码都可能同样阻塞 aclgraph。",
        validation="作者侧修复；本期未复测。",
    ),
]
