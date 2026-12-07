# 腾讯混元（Tencent-Hunyuan）开源仓库调研 · Agent 与推理方向

本目录是对 GitHub 组织 [Tencent-Hunyuan](https://github.com/Tencent-Hunyuan) **全部 85 个公开仓库**（2026-10-12 基线）的系统扫描，聚焦其中 **Agent** 与 **推理（infer）** 两条主线。

> **📌 增量更新**：2026-10-26 已完成第二次复扫，组织公开仓库 **85 → 90**。增量报告见 [`agent/2026-10-26/`](agent/2026-10-26/) 与 [`infer/2026-10-26/`](infer/2026-10-26/)，增量总览见本文件 [第八节](#八增量扫描2026-10-12--2026-10-26)。下文第一~七节保持 10-12 基线口径未变。

> **📌 增量更新**：2026-11-09 已完成第三次复扫，组织公开仓库 **90 → 95**（Agent 17 / Infer 61 / 其余 17）。本轮核心事件：**Hy4 正式版发布（11-04，API/产品先行、权重后置）**、稀疏注意力内核 `FlashTopK`、同传模型 `Hy-SimulMT`、两个"程序化 ground truth"评测基准。增量报告见 [`agent/2026-11-09/`](agent/2026-11-09/) 与 [`infer/2026-11-09/`](infer/2026-11-09/)，总览见 [第九节](#九增量扫描2026-10-26--2026-11-09)。

> **📌 增量更新**：2026-11-23 已完成第四次复扫，组织公开仓库 **95 → 99**（Infer 61 → 63）。**Hy4 正式版权重开源三件套**（`Hy4`/`Hy4-FP8`/`Hy4-base`，架构 `HYV4VLForConditionalGeneration` 证实商发分支推断）+ **`Hy4-flash` 发布并两天内开源**（224B/12B 激活，LatentMoE + Engram + 1:3 混合注意力）+ **DFly2 投机解码**替代 MTP + **License 收窄为 Tencent Hy License（MaaS 条款）**。简版/详细版总结见 [`_research/2026-11-23/`](_research/2026-11-23/)，总览见 [第十节](#十增量扫描2026-11-09--2026-11-23)。

> **说明**：本次交付为**调研报告**（不包含仓库克隆）。所有结论均基于各仓库 README / LICENSE 原文，关键数字与命令照抄原文并注明来源；原文未说明的一律标注 `README 未说明`。
> 仓库在持续更新，命令与版本请以仓库当前 README 为准。

---

## 目录结构

```
D:\WorkSpace\workspace\Hunyuan\
├── INDEX.md                              ← 本文件（总索引 + 范围界定 + 许可证风险）
├── 00-agent-vs-infer.md                  ← ⭐ 先读这个：两条线的对比分析（结论性总览）
├── clone-repos.ps1                       ← 按分类批量浅克隆脚本（需要时再跑）
│
├── agent\                                ← Agent 方向交付物
│   ├── 2026-10-12\
│   │   ├── 01-agent-frameworks-and-benchmarks.md   （框架 + 评测，7 个核心仓库）
│   │   └── 04-embodied-and-agentic-3d.md           （具身智能 + Agentic 3D，7 个仓库）
│   └── 2026-10-26\
│       └── 05-agent-memory-and-delta.md            （增量：Hy-Memory 记忆框架 + WorkForge 环境合成 + 平台收缩）
│   └── 2026-11-09\
│       └── 07-agent-benchmarks-and-hy4-agentic.md  （增量：HyperLogic + AppCIF 双基准 + Hy-Memory 高频迭代 + Hy4 正式版 agent 能力）
│
├── infer\                                ← 推理方向交付物
│   ├── 2026-10-12\
│   │   ├── 02-inference-optimization-libs.md       （稀疏注意力 / 高效推理库，8 个）
│   │   └── 03-model-release-deployment-matrix.md   （模型发布库部署矩阵，10 个重点 + 全量索引）
│   ├── 2026-10-26\
│   │   └── 06-infer-world-model-and-serving.md     （增量：Hy-Nomas 世界模型栈 + Hy-Memory GGUF/AuK 蒸馏 + 量化与部署）
│   └── 2026-11-09\
│       └── 08-infer-hy4-final-flash-topk-simulmt.md（增量：Hy4 正式版 + FlashTopK/HyScale 内核 + Hy-SimulMT 同传 + 本地 vllm-ascend-hy4 实测）
│
└── _research\                            ← 原始素材（可溯源）
    ├── repos-classification.csv          ← 85 个仓库完整分类表（2026-10-12 基线，机器可读）
    ├── licenses.csv                      ← 85 个仓库许可证实读结果（含 default branch）
    ├── readmes\                          ← 33 份仓库 README 原文快照（2026-10-12）
    ├── extra\                            ← 68 份补充证据（LICENSE 原文 / HF 模型卡 / 子文档 / 脚本）
    └── 2026-10-26\                       ← ⭐ 本次增量扫描的原始素材（90 仓库快照 / delta / commit feed / HF 卡 / arXiv XML / README diff / 采集脚本）
```

> **阅读顺序建议**：先看 [`00-agent-vs-infer.md`](00-agent-vs-infer.md) 拿到全局结论与两条线的性格对比，再按需深入 `agent/` 与 `infer/` 的明细报告；**要看 2026-10-12 之后的进展，直接读两个 `2026-10-26/` 目录里的增量报告**。
>
> 所有报告结论均可回溯到 `_research\` 下的原始素材：README 快照、LICENSE 全文、HuggingFace 模型卡、仓库内子文档（如 `hy3_rl.md`、`hyocr_llama_cpp.md`）与实际脚本（如 `UniRL__train_agentic.py`、`hyocr_serve_dflash.sh`）。

---

## 一、范围界定

经与需求方确认，本次调研的口径为：

| 方向 | 收录范围 | 仓库数（10-12 基线） | 仓库数（10-26 复扫） |
|---|---|---|---|
| **Agent** | Agent 框架 + Agent 能力评测 + 具身智能（Embodied，服务于物理世界 agent）+ 机器人通信协议 + **Agent 记忆框架** | **14** | **15**（+`Hy-Memory`） |
| **Infer** | ① 推理优化/高效注意力库 ② **全部模型发布库**（含 vLLM / SGLang / TensorRT-LLM 部署路径与量化方案） ③ **世界模型推理栈** | **56** | **59**（+`Hy-Nomas`、`HYDRA`、`OmniCapBench`） |
| 其余 | RL / RLVR 后训练、扩散模型训练算法、代码/上下文评测基准、奖励模型、安全评测、论文项目页等 | 15 | 16（+`DiagSafe`） |
| **合计** | | **85** | **90** |

> 分类明细见 [`_research/repos-classification.csv`](_research/repos-classification.csv)（基线 85 行）；10-26 复扫的组织全量快照见 [`_research/2026-10-26/org-repos-2026-10-26.csv`](_research/2026-10-26/org-repos-2026-10-26.csv)（90 行）。

---

## 二、Agent 方向仓库（14 个）

| 仓库                                                                                    | 子类         | Stars | 定位一句话                                                                 |
| ------------------------------------------------------------------------------------- | ---------- | ----- | --------------------------------------------------------------------- |
| [UniRL](https://github.com/Tencent-Hunyuan/UniRL)                                     | Agent 训练框架 | 1011  | 统一多模态模型的 RL 后训练框架，含 SFT / **agentic** / async 训练模式                    |
| [C3-Benchmark](https://github.com/Tencent-Hunyuan/C3-Benchmark)                       | Agent 能力评测 | 38    | `C^3-Bench`：LLM Agent 工具使用鲁棒性评测（已迁至 WildToolBench）                    |
| [VisualNeedle](https://github.com/Tencent-Hunyuan/VisualNeedle)                       | Agent 能力评测 | 0     | 高信息密度场景的**主动视觉搜索** agent 评测（300 题）                                    |
| [RepoProbe](https://github.com/Tencent-Hunyuan/RepoProbe)                             | Agent 能力评测 | 13    | 仓库级代码理解 agent 评测，checklist 打分（ASE 2026）                               |
| [ExplorationBench](https://github.com/Tencent-Hunyuan/ExplorationBench)               | Agent 能力评测 | 7     | 探索能力评测                                                                |
| [PlanningBench](https://github.com/Tencent-Hunyuan/PlanningBench)                     | Agent 能力评测 | 27    | 规划能力评测                                                                |
| [ArtifactsBenchmark](https://github.com/Tencent-Hunyuan/ArtifactsBenchmark)           | Agent 能力评测 | 279   | `ArtifactsBench`：视觉交互式代码生成评测，1,825 任务 + MLLM-as-Judge + 细粒度 checklist |
| [Hyra-results](https://github.com/Tencent-Hunyuan/Hyra-results)                       | Agent 研究产物 | 159   | 递归自我改进 / AI4Science / AI4Fun 的研究产物                                    |
| [HY-Embodied](https://github.com/Tencent-Hunyuan/HY-Embodied)                         | 具身智能       | 876   | `Hy-Embodied-VLM-1.0`：面向物理世界 agent 的高效 MoE 视觉-语言基座（~3B 激活 / ~30B 总）   |
| [HY-Embodied-0.5-X](https://github.com/Tencent-Hunyuan/HY-Embodied-0.5-X)             | 具身智能       | 67    | 增强版具身基座，聚焦「理解-推理-行动」闭环                                                |
| [Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA)         | 具身智能       | 307   | 从 VLA 模型到真实机器人学习栈（HY-VLA-0.5，2000+ 小时 UMI 数据）                         |
| [Hy-Embodied-RxBrain-1.0](https://github.com/Tencent-Hunyuan/Hy-Embodied-RxBrain-1.0) | 具身智能       | 131   | 联合语言-视觉推理与想象的具身认知基座                                                   |
| [Hy-Embodied-RoboFusion](https://github.com/Tencent-Hunyuan/Hy-Embodied-RoboFusion)   | 具身智能       | 35    | RoboFusion 机器人控制系统 UDP 通信协议规范（PDO/SDO，C 实现）                           |
| [Hunyuan3D-WorldClaw](https://github.com/Tencent-Hunyuan/Hunyuan3D-WorldClaw)         | Agentic 生成 | 1377  | `WorldClaw`：Agentic 3D 开放世界生成（⚠️ 仓库极简，仅 README + 论文）                  |

**观察**：混元的 Agent 工作呈现**「框架少、评测多、具身强」**的结构 —— 唯一可运行的通用 Agent 训练框架是 `UniRL`，但评测类占了 6 个；而**具身智能**是一条独立且投入很重的线（Tencent Robotics X × HY Vision Team，5 个仓库，且已下沉到机器人控制系统通信协议层）。

---

## 三、推理方向仓库（56 个）

### 3.1 推理优化 / 高效注意力库（8 个）— 详见 [`infer/2026-10-12/02-inference-optimization-libs.md`](infer/2026-10-12/02-inference-optimization-libs.md)

| 仓库                                                                                                    | Stars | 定位一句话                                                   |
| ----------------------------------------------------------------------------------------------------- | ----- | ------------------------------------------------------- |
| [HiLS-Attention](https://github.com/Tencent-Hunyuan/HiLS-Attention)                                   | 150   | 层次化稀疏注意力 + **SGLang HSA 后端**（唯一直接面向 LLM 在线服务的）          |
| [flex-block-attn](https://github.com/Tencent-Hunyuan/flex-block-attn)                                 | 132   | 块稀疏注意力 CUDA 库（STA / MoBA / SSTA），Hopper SM90            |
| [Prism](https://github.com/Tencent-Hunyuan/Prism)                                                     | 174   | 2K 联合视频-音频生成的**动态稀疏注意力**（2.5× 训练加速）                     |
| [Rosetta-inference](https://github.com/Tencent-Hunyuan/Rosetta-inference)                             | 9     | 可组合原生多模态预训练（15 个 checkpoint + 全套评测）                     |
| [AuK](https://github.com/Tencent-Hunyuan/AuK)                                                         | 1487  | 语音生成与编辑基座（vLLM-Omni / SGLang-Omni / GGUF / MLX 全覆盖，MIT） |
| [Simple-Attention-Sparsification](https://github.com/Tencent-Hunyuan/Simple-Attention-Sparsification) | 66    | SAS：端到端上下文排序优化的注意力稀疏化（NeurIPS 2026）                     |
| [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM)                                               | 335   | Vecset 扩散模型快速形状生成（ICCV'25 Highlight）                    |
| [DisCa](https://github.com/Tencent-Hunyuan/DisCa)                                                     | 25    | 蒸馏兼容的可学习特征缓存，加速视频 DiT                                   |

### 3.2 模型发布库（48 个）— 详见 [`infer/2026-10-12/03-model-release-deployment-matrix.md`](infer/2026-10-12/03-model-release-deployment-matrix.md)

按代次与模态分组：

| 分组 | 代表仓库 | 推理框架支持要点 |
|---|---|---|
| **旗舰 LLM** | `Hy4-preview`(770B-A49B)、`Hy3`(295B-A21B)、`Hy3-preview` | vLLM + SGLang，均开 **MTP/投机解码**；Hy4 有**官方预构建镜像** |
| **翻译模型** | `Hy-MT2`、`Hy-MT`、`Hunyuan-MT` | vLLM / SGLang + **AngelSlim 1.25-bit → 440MB** + GGUF |
| **中小 LLM** | `Hunyuan-A13B`、`Hunyuan-7B`、`Hunyuan-4B/1.8B/0.5B`、`Hunyuan-TurboS(-3)`、`Tencent-Hunyuan-Large`、`Tencent-Hunyuan-7B-0124` | **部署文档最全**：TensorRT-LLM + vLLM + SGLang + FP8/Int4 |
| **多模态理解** | `HunyuanOCR`、`HunyuanVision` | OCR：**DFlash 投机解码 + llama.cpp PC 端**；Vision：仅 README |
| **图像生成 / 编辑** | `HunyuanImage-3.0/2.1`、`HunyuanDiT`、`iFSQ`、`HY-WU` | 扩散推理；`HY-WU` 含推理代码与权重 |
| **视频生成** | `HunyuanVideo(-1.5/I2V/Avatar/Foley)`、`HunyuanCustom`、`Hunyuan-GameCraft-1.0`、`HunyuanPortrait`、`InstantCharacter`、`OmniWeaving` | 扩散推理 |
| **3D 生成** | `Hunyuan3D-2.1/2/1/Omni/Part/Buffalo1.0`、`bpt` | 扩散推理 |
| **世界模型** | `HY-World-2.0`、`HunyuanWorld-1.0(-Voyager/-Mirror)`、`HY-WorldPlay` | 扩散推理 |
| **其他生成** | `HY-Motion-1.0`、`R-DMesh`、`UniCom`、`HY-SOAR` | 扩散推理 |

---

## 四、未收录（15 个，out-of-scope）

| 分组 | 仓库 |
|---|---|
| RL / RLVR 后训练（8） | `Precise`、`MixGRPO`、`SRPO`、`SAGE-GRPO`、`HY-Video-PRFL`、`GradLoc`、`DRIVE-RLVR`、`Thinking-Free_Policy_Initialization` |
| 生成模型训练算法（2） | `GEAR`、`Twins` |
| 评测基准 / 数据集（4） | `AutoCodeBenchmark`、`CL-bench`、`HY3D-Bench`、`evolve-scaler` |
| 奖励模型（1） | `UnifiedReward` |

> 这些仓库与 Agent 框架/推理部署无直接关系（多为训练算法、数据集或论文 artifact），如后续需要可单独成篇。

---

## 附：无代码仓库清单

以下仓库**只有 README / 论文 / 项目页，没有可运行实现**，扫描时不要期待有代码：

`HunyuanVision`、`Hunyuan-TurboS`、`Hunyuan-TurboS3`、`PlanningBench`、`DRIVE-RLVR`、`Hunyuan3D-WorldClaw`、`evolve-scaler`、`OmniWeaving`（无 README）

> ⚠️ 若目标是「拿到推理代码」，请优先跳过以上仓库。

---

## 五、跨方向关键发现

### 5.1 推理侧的三个明确信号

1. **官方镜像化交付成为新标准，但覆盖不均是明确分水岭**
   `Hy4-preview` 直接给出 `vllm/vllm-openai:hy4-preview` 与 `lmsysorg/sglang:hy4-preview` 官方预构建镜像（后者还是 multi-arch，含 Arm）；`Hunyuan-7B`/`Hunyuan-A13B` 提供 TensorRT-LLM / vLLM / SGLang 的预构建 docker。但 **`Hy3` / `Hy3-preview` / `Hy-MT2` 仍必须源码编译**。
   **TensorRT-LLM 是明显短板**：README 中提供 TRT 路径的只有 `Hunyuan-A13B`、`Hunyuan-7B`、`HY-MT1.5` 等**老产品线**；四代旗舰（`Hy3`、`Hy3-preview`、`Hy4-preview`）与 `Hy-MT2`、`HunyuanOCR` **均无 TRT 路径**。官方一等公民已收敛为 **vLLM + SGLang**。

2. **投机解码（MTP）默认开启**
   `Hy4-preview`（`--speculative-config.method mtp` + `--attention-backend FLASHMLA_SPARSE`）、`Hy3`（`--speculative-config.method mtp`）、`HunyuanOCR`（**DFlash** 投机解码）都把投机解码写进推荐启动命令，而非可选项。

3. **量化工具链统一收敛到 AngelSlim**
   `Hy3`、`Hy4-preview`、`Hunyuan-A13B`、`Hy-MT2` 都指向腾讯自研压缩工具 [AngelSlim](https://github.com/Tencent/AngelSlim)，覆盖 FP8-static / GPTQ-AWQ W4A16 / **1.25-bit 极低比特**；`Hy-MT2-1.8B` 经 1.25-bit 量化后**存储仅 440MB**、推理速度 **1.5×**。

### 5.2 Agent 侧的三个观察

1. **评测先行，框架稀缺** —— **6 个** Agent 能力评测基准（`C3-Benchmark`、`VisualNeedle`、`RepoProbe`、`ExplorationBench`、`PlanningBench`、`ArtifactsBenchmark`）vs **仅 1 个**通用 Agent 训练框架（`UniRL`）。混元在 Agent 上的投入明显偏向「测量能力」而非「提供框架」。
2. **具身智能是独立重线** —— **5 个**具身仓库由 Tencent Robotics X 主导，已下沉到真实机器人学习栈与**通信协议层**（`Hy-Embodied-RoboFusion` 是电机/传感器 UDP 协议规范）。它与「LLM 工具调用型 Agent」是**两套技术栈**：前者是感知-动作闭环，后者是文本工具调用。
   > 最强证据：`Hy-Embodied-0.5-VLA` 在 RoboTwin 2.0 取得 **90.9% / 90.1%**（Clean/Randomized），而**去掉 UMI 预训练的消融塌陷到 38% / 44%** —— 大规模 UMI 语料构成「本体无关的动作先验」。
3. **评测方法论在向「可验证」演进** —— `RepoProbe` 用**加权 checklist + 分级 rubric** 替代 LLM-as-a-Judge 的标量打分（并据此发现 clarity 84.7 vs knowledge 60.3 的「流畅度跑赢正确性」现象）；`ExplorationBench` **完全弃用 LLM judge**，判定全部来自 interpreter / proof checker；`VisualNeedle` 用 **crop-black 消融**（同格式、把返回图换成同尺寸黑图）把「格式合规」与「真用上证据」分开度量（Tool-enabled 56.01% vs No-tool 17.89% vs 人类 63.00%）。这类设计比单一分数更能定位模型缺陷。

### 5.3 ⚠️ 许可证风险提示

对 **全部 85 个仓库**逐一读取了 LICENSE 文件原文（结果存于 [`_research/licenses.csv`](_research/licenses.csv)）。**分布如下**：

| License 类型 | 数量 | 商用判断 |
|---|---:|---|
| **Tencent 社区许可** —— `TENCENT (HUNYUAN/HY/HY-WORLD...) COMMUNITY LICENSE AGREEMENT` | **38** | ⚠️ **中 — 原文含明文地域排除**：`THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA`。在 EU/UK/韩国不可用，商用前必读全文（还含 Acceptable Use Policy 与附加商业条款） |
| **Apache-2.0** | **18** | ✅ 低 |
| **MIT** | **13** | ✅ 低 |
| **CC-BY-4.0**（数据集/benchmark 类） | **3** | ✅ 低（记得署名） |
| **Custom（需人工审阅）** | **1** | ⚠️ 见下 |
| **❌ 无 LICENSE 文件** | **12** | 🔴 **高 — 默认保留全部权利，法律上不可商用** |

**明细**：

- **MIT（13）**：`AuK`、`Prism`、`UniCom`、`UnifiedReward`、`MixGRPO`、`SRPO`、`Precise`、`HY-SOAR`、`HunyuanPortrait`、`InstantCharacter`、`Twins`、`Hyra-results`、`Thinking-Free_Policy_Initialization`
- **Apache-2.0（18）**：`Hy3`、`Hy4-preview`、`Hy-MT2`、`flex-block-attn`、`UniRL`、`RepoProbe`、`VisualNeedle`、`ExplorationBench`、`Rosetta-inference`、`HY-Embodied`、`Hy-Embodied-0.5-VLA`、`Hy-Embodied-RxBrain-1.0`、`AutoCodeBenchmark`、`CL-bench`、`GEAR`、`GradLoc`、`HY-Video-PRFL`、`iFSQ`
  > `flex-block-attn` 的 `LICENSE.txt` 原文：「flex block attn is licensed under **Apache-2.0**, except for the third-party components」——宽松许可只覆盖本项目代码，**第三方组件沿用各自原许可**。
- **CC-BY-4.0（3）**：`ArtifactsBenchmark`、`C3-Benchmark`、`PlanningBench` —— 注意这 3 个**不是** Apache-2.0
- **Custom（1）**：`Hunyuan3D-1`（自定义条款，需人工审阅全文）
- 🔴 **无 LICENSE（12）**：`HiLS-Attention`、`DisCa`、`Simple-Attention-Sparsification`、`R-DMesh`、`Hunyuan3D-Buffalo1.0`、`Hunyuan3D-WorldClaw`、`Hy-Embodied-RoboFusion`、`Hunyuan-TurboS`、`Hunyuan-TurboS3`、`HunyuanVision`、`DRIVE-RLVR`、`evolve-scaler`
  → 含**本次重点关注的 `HiLS-Attention`**。这 12 个仓库若要用在商业产品中，必须先联系作者取得授权。

**两个易踩的坑**（本次实测踩到）：

1. **文件大小写不统一** —— `Hy-MT`、`Hunyuan-MT`、`HY-Motion-1.0`、`Hunyuan3D-Omni`、`HunyuanWorld-Mirror` 等用的是 `License.txt`（而非 `LICENSE`）。只查 `LICENSE` 会**误判为无许可证**。
2. **默认分支不统一** —— ⚠️ **5 个仓库的默认分支是 `master` 而不是 `main`**：`HY-Embodied`、`HY-Embodied-0.5-X`、`HY-Motion-1.0`、`SAGE-GRPO`、`Twins`。任何按 `main` 抓 raw 文件的自动化都会在这 5 个仓库上**静默漏掉所有文件**。
   > 这正是 `HY-Embodied`（实为 **Apache-2.0**）与 `HY-Embodied-0.5-X`（实为 **Tencent 社区许可**）初次扫描被判为「无许可证」的原因，已核实修正。

**关于 README 自述的免责说明**：README 徽章/文字经常与仓库实际 LICENSE 不一致（例如 `HY-Embodied-0.5-X` 的仓库结构树把 `LICENSE` 注释成 `# Apache-2.0`，实际文件却是 Tencent 社区许可）。**一律以 LICENSE 文件与 HuggingFace 模型卡为准。**

> 另注：`LICENSE` 里的宽松许可通常只覆盖**代码**，并常附加「except for the third-party components」；**权重**可能适用单独协议。请以模型卡为准。

---

## 六、如何使用克隆脚本

报告只是扫描结果。若后续需要把代码拉到本地：

```powershell
cd D:\WorkSpace\workspace\Hunyuan

# 只拉 Agent 方向（12 个仓库）
pwsh -File clone-repos.ps1 -Category agent

# 只拉推理方向（51 个仓库）
pwsh -File clone-repos.ps1 -Category infer

# 两个方向都拉
pwsh -File clone-repos.ps1 -Category agent,infer

# 需要完整 Git 历史（占用大、耗时长）
pwsh -File clone-repos.ps1 -Category infer -FullHistory

# 更新已有仓库
pwsh -File clone-repos.ps1 -Category agent -Pull
```

脚本特性：

- **幂等** —— 已存在的目录自动跳过，可反复执行；
- **默认浅克隆** `--depth 1`，且设 `GIT_LFS_SKIP_SMUDGE=1` **跳过 LFS 大文件**（模型权重、演示视频）。⚠️ 注意 `HunyuanWorld-Voyager`（~850MB）、`HY-World-2.0`（~340MB）、`Hunyuan3D-Buffalo1.0`（~294MB）等仓库体积较大，浅克隆 + 跳过 LFS 后仍可能较重；
- 克隆目标路径为 `<分类>\<仓库名>`，即 `agent\UniRL`、`infer\Hy3` 等；
- 失败会在结尾汇总并以退出码 1 结束。

---

## 七、报告索引

| 文件 | 内容 | 规模 |
|---|---|---|
| [`00-agent-vs-infer.md`](00-agent-vs-infer.md) | ⭐ **对比分析（建议先读）**：Agent 线在「定义怎么衡量能力」vs 推理线在「解决怎么把能力跑起来」；`UniRL` 的三个 agentic RL 设计、评测方法论三阶段演进、稀疏注意力双路线、量化/投机解码/部署形态收敛、两条线的唯一交汇点与后续深挖方向 | 全篇 |
| [`INDEX.md`](INDEX.md) | 本文件：范围界定、85 仓库分类、许可证风险、跨方向发现、克隆指南 | — |
| [`agent/2026-10-12/01-agent-frameworks-and-benchmarks.md`](agent/2026-10-12/01-agent-frameworks-and-benchmarks.md) | Agent 框架与能力评测深度分析：`UniRL`（agentic RL 一等路径）、`C3-Benchmark`、`VisualNeedle`、`RepoProbe`、`ExplorationBench`、`PlanningBench`、`Hyra-results` | 780 行 |
| [`agent/2026-10-12/04-embodied-and-agentic-3d.md`](agent/2026-10-12/04-embodied-and-agentic-3d.md) | 具身智能与 Agentic 3D：`HY-Embodied` 系列 5 个 + `Hunyuan3D-WorldClaw` + `Hunyuan3D-Buffalo1.0`，含具身栈全景图与「与 LLM 工具调用型 Agent 的差异」 | 1,108 行 |
| [`infer/2026-10-12/02-inference-optimization-libs.md`](infer/2026-10-12/02-inference-optimization-libs.md) | 推理优化与高效注意力库深度分析：`HiLS-Attention`、`flex-block-attn`、`Prism`、`Rosetta-inference`、`AuK`，含环境/命令/显存/性能原文摘录 | 747 行 |
| [`infer/2026-10-12/03-model-release-deployment-matrix.md`](infer/2026-10-12/03-model-release-deployment-matrix.md) | 模型发布库推理框架支持矩阵（vLLM / SGLang / TensorRT-LLM / llama.cpp）、部署命令摘录、量化与投机解码专题、选型建议 | 1,691 行 |
| [`agent/2026-10-26/05-agent-memory-and-delta.md`](agent/2026-10-26/05-agent-memory-and-delta.md) | ⭐ **增量（Agent）**：`Hy-Memory`/Hy Memory 2.0 三层开源（SDK 架构/scene 路由/记忆写入模型/框架层基准）、`WorkForge` 可验证环境合成、`UniRL v0.2.0` 打版、元器/QClaw 退场与 WorkBuddy×企微落地、公开信息时间线 | ~500 行 |
| [`infer/2026-10-26/06-infer-world-model-and-serving.md`](infer/2026-10-26/06-infer-world-model-and-serving.md) | ⭐ **增量（推理）**：`Hy-Nomas` 世界模型推理栈（54 层 MMDiT/8 步蒸馏/单卡 4090 四件套/serving 拓扑）、`Hy-Memory` vLLM+GGUF 量化配方、`AuK` 4 步蒸馏管线、DSpine/HYDRA/OmniCapBench、量化与部署信号修订 | ~450 行 |
| [`agent/2026-11-09/07-agent-benchmarks-and-hy4-agentic.md`](agent/2026-11-09/07-agent-benchmarks-and-hy4-agentic.md) | ⭐ **增量（Agent）**：`HyperLogic`（执行导出答案 + Hard agent 工具链）与 `AppCIF-Bench`（Prompt-as-Environment + 可执行引擎）双基准深挖、`Hy-Memory` 295 commits 高频迭代（SDK 2.0.14）、Hy4 正式版 agent 能力口径（Computer Use/WorkBuddy 83.18）、Hyra AI4Science 六模型 | ~430 行 |
| [`infer/2026-11-09/08-infer-hy4-final-flash-topk-simulmt.md`](infer/2026-11-09/08-infer-hy4-final-flash-topk-simulmt.md) | ⭐ **增量（推理）**：Hy4 正式版发布口径与"权重后置"节奏、`FlashTopK`/HyScale 稀疏注意力全栈（2.07×@1M、支持 Hy4-preview 32×128 indexer）、`Hy-SimulMT` 同传三路部署、Hy-Nomas TR 落地、**本地 `vllm-ascend-hy4` 商发分支实测**（Hy4-VL 昇腾 day0 适配早于正式版两周） | ~470 行 |
| [`agent/2026-11-09/09-implementation-deep-dive.md`](agent/2026-11-09/09-implementation-deep-dive.md) | ⭐ **实现级深挖（跨 Agent/推理两线）**：`UniRL` agentic RL 闭环代码级（barrier 收集/NaN 剔除/轨迹级 advantage/colocated 换位）、`Hy-Memory` SDK scene 路由与 reconciler 三场景 ops、`HyperLogic` hard_agent 四 solver 后端、`AppCIF` 可执行引擎、`FlashTopK` 五阶段内核（常量级）、`SimulInfer` 边听边译机制（音频块=对话轮/VAD 双策略/预算预检）、商发 iHC 融合算子（adapted from SGLang PR #36805） | ~430 行 |
| [`_research/repos-classification.csv`](_research/repos-classification.csv) | 85 仓库完整分类表（repo / category / subcategory / stars / license / 备注） | 85 行 |
| [`_research/licenses.csv`](_research/licenses.csv) | 85 仓库许可证实读结果（license / license_file / **default branch**） | 85 行 |
| `_research/readmes/` | 33 份仓库 README 原文快照（2026-10-12） | — |
| `_research/extra/` | 68 份补充证据（LICENSE 原文、HF 模型卡、子文档、评测脚本） | — |
| [`_research/2026-10-26/`](_research/2026-10-26/) | 本次增量扫描素材：90 仓库快照、delta 表、11 个仓库 commit feed、HF 模型清单与模型卡、arXiv XML、README diff、星标变化、5 个采集脚本 | — |

---

## 八、增量扫描（2026-10-12 → 2026-10-26）

**复扫结论**：组织公开仓库 **85 → 90**（+5）；期间被推送的既有仓库 **6 个**；HF `tencent` 组织新增模型 **8 个**；窗口内混元署名 arXiv 论文 **2 篇**（另有 1 篇不进仓库的 WorkForge）。两条线的增量极不对称：

| 方向 | 窗口内最重要的三件事 | 详见 |
|---|---|---|
| **Agent** | ① `Hy-Memory`（1,282★）把记忆做成"模型 + SDK + MemHub"三层开源；② `WorkForge` 用真实文件 workspace 合成 **16.7K 可验证环境**（GDPVal 45.5→73.6）；③ 平台收缩：元器 11-09 停服、QClaw 12-24 停运，出口收敛到 WorkBuddy + 企业微信 + 腾讯云 ADP | [`agent/2026-10-26/05-...`](agent/2026-10-26/05-agent-memory-and-delta.md) |
| **Infer** | ① `Hy-Nomas` 交互式视频世界模型：54 层双流 MMDiT + 持久 KV cache + **8 步蒸馏 720×1280@24FPS**，单卡 4090 与 8 卡标准两条路径；② `Hy-Memory` 的 **vLLM v0.31.0** 部署 + **GGUF imatrix/MoE 混合精度 6 档**（8.03 GB 只掉约 1.5 分）；③ `AuK` 开源 **4 步蒸馏训练链**（NFE=4/CFG=0 即 AuK-Flash） | [`infer/2026-10-26/06-...`](infer/2026-10-26/06-infer-world-model-and-serving.md) |

**本轮需要修订的 10-12 结论**：

1. **"框架稀缺"** → 缺口收窄为"**运行时框架仍稀缺**"；记忆层（Hy-Memory）与环境层（WorkForge）已补。
2. **"投机解码默认开"** → 需分线：LLM 侧继续成立；**生成模型（视频/世界模型）的默认加速是少步蒸馏 + 量化**。
3. **"量化收敛到 AngelSlim"** → 已成分轨：LLM 走 AngelSlim；扩散/世界模型走仓库内自研 W8/FP8；记忆模型走 llama.cpp imatrix + MoE 混合精度。
4. **"评测向可验证演进"** → 被同窗口的 `DiagSafe`（prompt-level rubric）、`OmniCapBench`（不报总分、局部字段比对）、`WorkForge`（事实锚点派生双验证器）进一步强化。

**本轮踩到的两个坑（写给下一次扫描）**：

- ⚠️ **时间错位**：网传"混元世界模型 1.1（WorldMirror）2026-10-22 开源"实为 **2025-10** 旧闻（HF `createdAt` 2025-10-16、IT之家原文 2025-10-22），源头是内容农场把旧发布写成新发布。
- ⚠️ **公众号正文不可读**：`mp.weixin.qq.com` 全量返回验证码页，`r.jina.ai` 代理亦失败；本目录所有公众号条目**只作"存在性"证据**，正文内容一律以模型卡/仓库/证券时报等可读源为准。

---

## 九、增量扫描（2026-10-26 → 2026-11-09）

**复扫结论**：组织公开仓库 **90 → 95**（+4 新 + 1 补录）；窗口内被推送的既有仓库 **12 个**；HF `tencent` 窗口内新模型 **1 个**（DSpine 27B，非混元团队）；本轮**最重要的事件不在仓库侧，而在平台侧**——**Hy4 正式版于 11-04 发布**（GitHub/HF 零增量，产品与 API 全量上线，权重承诺"近期开源"）。两条线的增量：

| 方向 | 窗口内最重要的三件事 | 详见 |
|---|---|---|
| **Agent** | ① 评测侧一次补进两个"程序化 ground truth"基准：`HyperLogic`（求解器导出答案 + 30% 公开 + SHA-256 commitment）与 `AppCIF-Bench`（6 个可执行代码仿真引擎，NeurIPS 2026，数据 CC-BY-NC）；② `Hy-Memory` 295 commits / SDK 2.0.5→2.0.14 高频产品化（+730★ 有真实迭代支撑）；③ Hy4 正式版把 Computer Use/长程智能体推向旗舰主线，但学术基准里仍无混元模型 | [`agent/2026-11-09/07-...`](agent/2026-11-09/07-agent-benchmarks-and-hy4-agentic.md) |
| **Infer** | ① **Hy4 正式版**（11-04）：API/产品先行、权重后置，幻觉率 12.95%→7.2%，定价不变；② `FlashTopK`/HyScale：稀疏注意力从架构到内核的全栈开源（GLM-5.1 1M 训练 2.07×；支持 Hy4-preview 32×128 indexer）；③ `Hy-SimulMT` 同传（10-26，恰在上轮扫描后 2 小时）：30B-A3B 六权重、StreamLAAL 约 3 秒、三路部署；④ **本地 `vllm-ascend-hy4` 实测**：Hy4-VL 昇腾 day0 适配早于正式版两周 | [`infer/2026-11-09/08-...`](infer/2026-11-09/08-infer-hy4-final-flash-topk-simulmt.md) |

**本轮需要修订的 10-26 结论**（各报告 §6/§7 有完整证据链）：

1. **"评测向可验证演进"** → 本轮以最强形式强化：两个新基准的核心 ground truth 都由程序产生，LLM judge 降级为最后一公里语义比对。
2. **"Stars 与代码变更脱钩"** → 分仓库修订：`Hy-Memory` +730★ 有 295 commits 支撑；`Prism` +368★ 仍只有署名提交。
3. **"HunyuanOCR-1.5 只在仓库名里"** → **推翻**：1.5 是 2026-07-07 发布的官方真实版本（同仓库升级，不单独建 HF 权重库）。
4. **"UniRL v0.2.0 于 10-19 打版"** → 口径修正：`published_at=10-08`（10-19 是 release 对象创建时间）。
5. **"无 LICENSE 12 个"** → RoboFusion 补 MIT `LICENSE.txt`（11-03），余 11 个。
6. **"Hy-Nomas 技术报告 Coming Soon"** → 解除：arXiv 2610.36729（10-27）。
7. **"没有任何官方延迟数字"** → 分负载修订：Hy-SimulMT 给出 StreamLAAL 3 秒与 SGLang-Omni 6.5×；旗舰 LLM 与世界模型仍无吞吐数字。

**本轮新增判断**（⑩~⑯，完整版见两份报告）：

> **⑩ 评测防污染设计成为标配**（30% 公开子集 / v1.1 不可比声明 / 只放题不放分）；**⑪ 混元造基准、自家模型缺席**（HyperLogic 7 模型、AppCIF 12 模型均无 Hy 系列）；**⑫ Agent 出口收敛到 WorkBuddy 并进入"模型-产品 Co-Design"叙事**；**⑬ "API/产品先行、权重后置"成为 Hy4 正式版新发布模式**（两个月一个大版本节拍）；**⑭ 稀疏注意力完成"架构→系统→内核→NPU"四层全栈开源**（FlashTopK 同时支持 GLM/DeepSeek/Qwen 变体路线图）；**⑮ "30B-A3B 专用小模型"成为可复制模板**（Hy-Memory → Hy-SimulMT）；**⑯ 旗舰模型的昇腾 day0 是制度化动作**（本地商发分支证实，官方 NPU 镜像同步）。

**本轮踩到的坑（写给下一次扫描）**：

- ⚠️ **发布边界**：`Hy-SimulMT` 内容公开于 10-26 12:53，距上轮快照（10:30）仅 2 小时——**扫描当天下午的发布会被窗口切掉**。下次扫描时刻尽量选当天早间，并接受"边界仓库"要在下轮补录的现实。
- ⚠️ **Release 时间双口径**：`published_at` 与 release 对象 `created_at`（atom 的 updated）可以相差 11 天（UniRL v0.2.0）——引用发布时间一律用认证 API 的 `published_at`。
- ⚠️ **LICENSE 文件名变体再 +1**：RoboFusion 用 `LICENSE.txt`（此前已有 `License.txt` 系）——查许可证永远用 GitHub API 的 files 列表或 raw 试探，不要只猜 `LICENSE`。
- ⚠️ **超前叙事**：财联社标题"史上最强开源模型"发布时权重并未开源（"近期开源"）——标题与正文口径不一致时，以正文承诺为准并在时间线标注"未兑现/待兑现"。
- ✅ **`gh` 已认证可用**（`C:\Program Files\GitHub CLI\gh.exe`，账号 SeaAsters）：组织快照、commits、releases、`published_at` 全部走认证 API，60 次/小时限流问题彻底解除（脚本见 `_research/2026-11-09/scan_detail.py`）。
- 素材：[`_research/2026-11-09/`](_research/2026-11-09/)（org 快照 / delta / commits / releases / HF models+datasets / 16 份 README / 3 个可重跑脚本）。

---

## 十、增量扫描（2026-11-09 → 2026-11-23）

**复扫结论**：组织公开仓库 **95 → 99**（+2 新 +2 补录）；HF `tencent` 窗口内新增模型 **34 个**。**本窗口主题：Hy 系权重全部兑现开源**——

| 事件 | 要点 | 详见 |
|---|---|---|
| ⭐ **Hy4 正式版权重开源** | `Hy4`（BF16）+ `Hy4-FP8` + **`Hy4-base` 预训练底座** 三件套上 HF + `AngelSlim/Hy4-GGUF`；架构 **`HYV4VLForConditionalGeneration`** 与本地商发分支逐字一致（上轮推断证实）；**DFly2 投机解码（KV Share + Index Share，5 层 3.3B）替代 MTP**；ViT 1.23B 原生多模态；System Card 已发布；⚠️ **License 从 Apache-2.0 收窄为 Tencent Hy License**（Section 10 MaaS 条款：年营收 >$50M 或产品 MAU >1 亿需书面许可，内部使用豁免）；幻觉率 README 口径 15.76%→5.45%（与 11-04 报道的 12.95%→7.2% 并存，引用需注明出处） | [`_research/2026-11-23/Agent&推理详细版（261109-261123）.md`](_research/2026-11-23/Agent&推理详细版（261109-261123）.md) §二 |
| ⭐ **Hy4 flash 发布并两天内开源**（11-16 上线 → 11-18 开源） | 224B 总参（含 **Engram 63.5B**）/ 12B 激活；**三项新架构**：1:3 稀疏+SWA 混合注意力、**LatentMoE**（512 取 16 潜空间）、**Engram N-gram embedding**（bigram+trigram 哈希）；KV cache 仅 Hy4 的 1/6；megakernel + 4-bit + DFly2 解码 >150 tokens/s；WorkIndex 42.1 略超 preview（39.7），单任务成本 Hy4 的 1/20；定价 0.5/2/0.02 元每百万 tokens | 同上 §三 |
| FlashTopK | **11-09 合入 SM100 支持**（scan/pruning/refine 内核 + 结果）——roadmap 外提前落地 Blackwell | 同上 §4.2 |
| UniRL | 30 commits：**新算法 AROPD**（AR 采样 token 在线蒸馏）+ 训练侧 PE 图像感知改写 | 同上 §4.1 |
| Hy-Memory | 155 commits；SDK **2.0.15**；Kuzu 图内存治理（冻结图隔离重建） | 同上 §4.1 |
| HF 爆量 | **WeMM-Video 家族**（2B/4B/9B/35BA3B × BF16/GGUF/AWQ/FP8/**NVFP4**，`Tencent` org 其他团队）20 仓库 + WePocketModel + WeVisForensics | 同上 §4.3 |
| 新仓库 | `MovieRoll`（北大×混元长视频生成，**SGLang Diffusion 后端**）；补录 `ORAV-Bench`（清华×Hy 音视频生成基准） | 同上 §4.3 |

**上轮判断兑现情况**：⑬"API/产品先行、权重后置"→ **兑现**（11 月中下旬权重转公开）；⑭稀疏注意力全栈 → **扩展到 SM100**；"下次扫描观察点"三项全部命中（Hy4 权重开源 ✓、Hy4 flash ✓、FlashTopK roadmap 部分落地——SM100 属计划外新增）。

**本轮新增判断**：**⑳ 双模型结构成型**（Hy4 保智能上限 / flash 保日常成本，官方明确分工建议）；**㉑ "开源"的开放度在商业维度收窄**（preview Apache-2.0 → 正式版 MaaS 条款 License——权重开放与商用自由是两件事）；**㉒ DFly2 成为稀疏注意力模型的第三条投机路线**（与 MTP/DSpine 并列，KV+Index 共享、常数成本、PD 就绪）。

**本轮踩到的坑（写给下一次扫描）**：

- ⚠️ **提前建仓 + 私有转公开**已是标准模式（Hy4 于 10-28/29 建仓，11 月中才公开）——`created_at` 远早于可见时间，TOUCHED/MISSED 判定要结合 HF `createdAt` 与 README News 综合定性，权重公开的"确切瞬间"往往取不到一手时间戳，标注区间即可。
- ⚠️ **GGUF 可能不在 `tencent` org**（Hy4-GGUF 在 `AngelSlim` org）——查量化版本时 author 过滤会漏，需按模型名搜索。
- ⚠️ **架构名先于权重出现**：本地商发分支的 `HYV4VLForConditionalGeneration` 注册早于正式版权重公开三周——商发/NPU 侧代码是"即将开源什么"的领先指标。

**昇腾侧动作**：P0 = 拉取 Hy4-FP8 / Hy4-flash-FP8 实机验证 + 商发分支重同步（注意视觉塔规格差异：本地 27 层/1,152 vs 正式版 ViT 40 层/1,536，本地规格更接近 flash）；P0 合规 = 对外服务前过 Tencent Hy License MaaS 条款；P1 = DFly2 接受率评估、flash 三架构研究。

素材：[`_research/2026-11-23/`](_research/2026-11-23/)（org/delta CSV、commits/releases JSON、HF JSON、Hy4 系 README、LICENSE 原文、scan_r4.py 可重跑）。

---

## 十一、增量扫描（2026-11-23 → 2026-12-07）

**复扫结论**：组织公开仓库 **99 → 106**（**+5 新**：`RiRoPE`、`Hy-Embodied-Apexio-1.0`、`InfraDev`、`SODA`、`HyBioBench`；**+2 补录**：`Hy-MT3`、`Refrain`，两者建于 11-13、上轮快照后才公开，`Refrain` 首次 push 就在快照后 19 分钟）。星标合计 **102,081 → 103,311（+1,230）**；HF `tencent` 新增 **19 模型 + 1 数据集**。**本轮没有新旗舰 LLM，而是四条不同性质的推进**：

| 主线 | 要点 | 详见 |
|---|---|---|
| ⭐ **注意力层新切口** | `RiRoPE`（arXiv 2611.37952，11-27）：把"选中 key 按原顺序重索引为连续位置"做进**训练**，相对距离上界 = attention budget；OLMo-3-7B 上 RULER 64K **80.24**（稀疏 RoPE+YaRN 74.10）、**512K 72.17 vs 15.21**，不重训保住 ~90% 的 64K 分数；SM90 融合 kernel + 冻结 OLMES 评测。⚠️ 无 LICENSE、checkpoint 未开源、MLA kernel TODO | [`_research/2026-12-07/Agent&推理详细版（261123-261207）.md`](_research/2026-12-07/Agent&推理详细版（261123-261207）.md) §二 |
| ⭐ **翻译线换代 + 许可反向放宽** | `Hy-MT3`（11-24 开源，1.8B/7B/30B-A3B）：**38 → 102 语种**，错译 **−43%**、漏译/增译 **−74%**、指令遵从错误 **−40%**；30B-A3B 非思考模式全场最佳（含 Qwen3.8-Max/Kimi-K3.1-Pro/DeepSeek-V4.1-Flash）；游戏本地化（王者荣耀）与图片翻译（VISTA-Bench）双场景；开源 **TransRubric**；`LICENSE.txt` 明写 **纯 Apache-2.0、无额外限制**（与 Hy4 系 MaaS 条款相反） | 同上 §三 |
| ⭐ **具身线回归：轻快脑 + 可插拔慢脑** | `Hy-Embodied-Apexio-1.0`（11-27 建、**12-03 代码+权重**）：Robotics X · **福田实验室** · Hy Team；PerAction 常开（`nano` 0.47B/7.8 ms、`m` 3.26B/28.1 ms，≥15 Hz）+ Cognition 按需（Sys1 32 goal token、Sys2 可外接）+ Reflex；真机长程 **95%**（Sys2 token **−74%**）、唤醒 95%/100%、RoboTwin 2.0 **79.4%**、真机双臂 **83.3%（+16.6 vs π0.5）**；**任意 OpenAI 兼容 VLM/agent 可作 Sys2**（DeepSeek Harness 已集成）；HF **9 权重** | 同上 §四 |
| ⭐ **评测进入基础设施级 + 自家模型上自家榜** | `InfraDev`（36 个取自 Megatron-LM/vLLM/verl **已合并 PR** 的任务 + hidden probes，8 卡节点，arXiv 2610.36589）；`HyBioBench`（**19 任务**，专家 R−2σ 阈值**评测前锁死**，主指标+全部子指标同时达标；统一 Claude Code + 1M ctx + 5 次试验）：GPT-6 Astra 78.5% > GPT-6.1 Sol 72.3% > Qwen4-Max 56.9% > **Hy4 50.8%（$2.50）** > K3.1 41.5% > DeepSeek-V4.1-Flash / GLM-5.3 36.9% | 同上 §五 |
| 其他增量 | `Hyra` 2.0 产物线（**HyProver** 11-26、**HyFF V1.5** 12-01 力 MAE 4.57 meV/Å@15.5×、**HYM140** 52 个 Hy4 解、HyEEG 三尺度前三，★314）；`FlashTopK` **v0.1.0 上 PyPI**（+SM100 短 q/kv 优化）；`UniRL` Cosmos3 文生图/图生视频 trainside + PE 图像感知；`SODA`（EMNLP 2026 SAC Highlight）；`Refrain`（A²O 单次扩散 + SDC 指标）；`HiLS-Attention` 自曝"chunk-wise 长程仍落后 token-wise DSA" | 同上 §六~§八 |
| Hy4 收尾 | **12-02：Hy4 系单日 Tokens 破 100 万亿**（flash 首日 50 万亿；OpenCode 两周 125 万亿 / 16.48 万用户）；AngelSlim 开源 GGUF，**flash 最小版权重 ≈原版 30%**；**11-26 README 删除"video understanding"**，只保留图文（官方"视觉理解"= 图像）；GitCode 徽章改 AtomGit | 同上 §九 |
| HF 侧 | WeMM-Ecom 五档 **GPTQ**（0.8B/2B/4B/9B/35B-A3B）、WePocketModel **MLX**、OmniEVIE-4B、元宝 Reranker v1.5（0.4B/2B）、Apexio 九权重、数据集 `PMOI-Bench` | 同上 §十 |

**上轮判断兑现情况**：⑳ 双模型结构 → **兑现并量化**（100T/日、成本 1/20、定价 0.5/2/0.02）；㉑ 开源开放度收窄 → **需分产品线修订**（仅旗舰 LLM 收窄，`Hy-MT3`/`Apexio`/`SODA`/`InfraDev` 都是纯 Apache-2.0）；㉒ DFly2 第三投机路线 → **维持但本轮无增量**；**⑪ "混元造基准、自家模型缺席" → 部分推翻**（HyBioBench 中 Hy4 上同一张表）；⑬ API/产品先行 → **再次验证**（Hy-MT3 权重 11-17 建、11-24 官宣）。

**本轮新增判断**：**㉓ 位置编码 × 稀疏注意力成为独立切口**（与"选哪些 key"正交、可叠加：FlashTopK 选 key / RiRoPE 定位置 / DFly2 复用 KV+index）；**㉔ 具身走"轻快脑 + 可插拔慢脑"**（固定 0.47–3.26B PerAction，认知交给任意 agent，首次给出可复用接口层而非再训端到端 VLA）；**㉕ 评测进"基础设施级 + 前置阈值"**（真实合并 PR + hidden probes；阈值在评测前锁定、主/子指标同时达标）；**㉖ 端侧三件套成型**（30% 权重 GGUF / 全系 FP8·GGUF / MLX）。

**本轮踩到的坑（写给下一次扫描）**：

- ⚠️ **边界仓库再现**：`Refrain` 首次 push 在快照后 **19 分钟**、`Hy-MT3` 权重 11-17 建仓 11-24 才公开——**delta 里的 `MISSED-IN-BASELINE` 必须每次跑**，否则会永久漏掉这类仓库。
- ⚠️ **`LICENSE.txt` / 无 LICENSE 并存**：`Hy-MT3` 用 `LICENSE.txt`（API 报 `NOASSERTION`，实为纯 Apache-2.0）；`RiRoPE`/`HyBioBench`/`Refrain` 三仓**根本没有 license 文件**——查许可要读 `contents/` 列表，不能只看 API `license` 字段。
- ⚠️ **README "改动"可能是错字**：三个世界模型仓库 11-25 的提交只是 "Wechat → WeChat"（+1 −1）——`pushed_at` 变化必须落到文件级 diff 才能定性。
- ⚠️ **分支推送 ≠ 主线更新**：`AuK` 的 `pushed_at=12-01` 来自 5 个 `dev-*`/`feat/*` 分支，`main` HEAD 仍是 11-10。
- ⚠️ **评测口径不对等**：`HyBioBench` 中 Hy4 用 `high`、GPT 系用 `max`——引用名次必须带推理强度与成本列。

**昇腾侧动作**：P1 = ①把 RiRoPE 的"位置重索引"思路套到 NPU 稀疏注意力（SFA）路径验证 512K 外推；②Hy-MT3 全系 GGUF/FP8 端侧翻译落地（GGUF 下载已 10 万级）；③FlashTopK 的 NPU 侧 top-k 对应实现。P2 = Hy4-flash 30% 权重与 NPU 量化格式对接、Apexio `nano`(0.47B) 的单步时延评估。

素材：[`_research/2026-12-07/`](_research/2026-12-07/)（org/delta CSV、commits/releases JSON、HF JSON、19 份 README/LICENSE 快照、README 差异、arXiv XML、`scan_r5.py` / `probe_r5.py` / `diff_readmes_r5.py` / `reconcile_r5.py` 可重跑脚本）。
