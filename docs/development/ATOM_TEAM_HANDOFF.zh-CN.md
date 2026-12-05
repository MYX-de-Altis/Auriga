# Atom 团队接口清单｜L3 成功概率 Judge

Atom 团队好，我们正在一起确定供 Atom 和 Auriga 使用的置信度预测器。Atom 提出候选动作块后，Judge 估计按约定执行本次前缀、随后继续由同一 Atom 策略控制时，在剩余原生控制步数内完成整条 L3 指令的概率 `q_l3`。Auriga 用这个分数决定是否接管。

**当前先确定预测器框架。** 第 1–3 节列出当前只读 token 方案使用的接口，供双方讨论。框架定稿后，我们再与 Atom 团队约定首批数据的内容和格式。用约定的数据训练出 Judge 权重后，双方再联调在线评分。

## 当前方案的数据流

实线表示一次 Atom 决策的在线评分，虚线表示离线 Monte Carlo（MC）训练。两条路径使用同一个 Judge。图中的阈值 τ 在 Auriga 启用接管时生效。

```mermaid
flowchart TB
    obs["三视角 RGB、本体状态<br/>完整 L3 指令、当前记忆"] --> atom["冻结的 Atom 生成候选动作块"]

    subgraph judge["只读 Judge"]
        token["共享的可学习 token j0"] --> layers["逐层读取原生 KV 与 token 自身的 KV<br/>冻结的动作专家投影 + token 专用 LoRA"]
        layers -->|"最终 token 特征"| readout["拼接特征，送入读出 MLP"]
        readout --> z["本次候选的标量 logit z"]
    end

    atom -->|"最终动作计算的 full-attention 层 KV<br/>及采样时间条件"| layers
    atom -->|"按时间顺序展平的最终归一化动作块"| readout
    budget["整局剩余原生控制步数 b"] -->|"log(1+b)"| readout

    z --> q["在线概率 q_l3 = sigmoid(z)"]
    q -->|"q_l3 ≥ τ"| run["Harness 执行约定前缀<br/>若继续委托，用新观测重规划"]
    q -->|"q_l3 < τ"| handback["该候选执行 0 行<br/>结束当前委托，交回 Auriga"]

    subgraph mc["离线 MC 训练"]
        outcome["纯 Atom 整局的正式结果<br/>成功 y=1，失败 y=0"] -.-> loss["对每个已执行决策<br/>计算 BCEWithLogits(z, y)"]
        loss -.-> update["更新 j0、各层 LoRA 和读出头"]
    end
    z -.-> loss
```

Atom 侧的 KV、采样时间条件和最终动作块来自**同一次推理**；启用 Refiner 时，取最终候选及其对应的最后一次计算。Runner 用 `(episode_id, index)` 将候选与实际执行回执关联。训练时，同一局中每个已执行决策各有自己的 `z`，共用该局的终局标签 `y`。

## 1. 当前方案的策略接口

| 当前实现使用的资料 | 内容 |
|---|---|
| 冻结专家 `frozen_expert.pt` | 从**已加载目标 checkpoint** 的模型导出。当前格式为 `atom-full-attention-v1`，顶层字段为 `format, policy_id, refiner, layer_ids, blocks`。按原顺序导出最终动作计算使用的各个 full-attention 层。每层包括动作 Q/K/V/O、MLP 的 gate-up/down、Q/K norm 及其 epsilon、动作层前后条件归一化的投影及 epsilon、`head_dim`。保留模块实际存在的 bias。启用 Refiner 时取最后一次计算使用的 Refiner 权重。整批轨迹共用这一份文件。 |
| 策略说明 | `policy_id` 对应一组固定的 checkpoint、源码 commit、模型类和采样入口、Refiner 开关、采样配置、指令与历史记忆配置、动作归一化和后处理版本、重规划及执行前缀规则。指令配置包括 L3 的提供方和后续 L2/L1 的来源。策略或执行协议变化时，用新的 `policy_id` 标记。 |

现有导出函数为 Auriga 的 `services/atom_confidence/wallx.py::export_expert(layers, policy_id=..., refiner=...)`，采集补丁为同目录的 `wallx-cached-sampler.patch`。参考路径是 Wall-X Qwen3.5 MoT 的单观测 cached sampler，commit 为 `70009767`。框架评审时，双方可对照实际服务的模型类、采样入口和 Refiner，确定适合读取候选动作特征的位置。采用下面的缓存格式时，完整 Atom checkpoint 可留在模型服务端。

## 2. 每次决策存一份模型记录，执行后补一条回执

当前参考实现用 `capture_decision` 采集同一次 Atom 推理的最终候选，用 `write_decision` 将下表中的张量保存到 CPU。MC 训练器直接读取这份记录，TD 的接入见第 4 节。

| 决策文件字段 | 取值与含义 |
|---|---|
| `format, policy_id, episode_id, index` | `format="atom-decision-v1"`。`policy_id` 与专家导出一致。`index` 是该局已执行决策的顺序，从 0 起。 |
| `layer_ids, refiner` | 层编号、顺序和最终计算分支与冻结专家一致。 |
| `kv` | 按 `layer_ids` 排列的 `[(K, V), ...]`。取**生成这个候选的最后一次动作计算**中可见的上下文与动作 token。每个张量形状为 `[KV头数, 有效token数, head_dim]`，K 已经过原生 RoPE，K/V 同形状。参考实现按本次 attention mask 去掉 padding，以采集时的精度落盘。 |
| `condition` | 同一次最终计算的采样时间条件向量，去掉单样本的 batch 维后为 `[C]`。 |
| `candidate` | 该请求经过最后一次采样或 Refiner 后、**反归一化之前**的完整动作块，形状 `[H, D]`。客户端每行 16 个控制值，模型内部的 `H,D` 和各动作维含义以实际模型为准。 |
| `remaining_steps` | 决策前整局剩余原生控制步数，正整数。它与上面的采样时间条件是两个独立输入。 |

在这套方案中，Runner 用同一 `(episode_id, index)` 关联决策文件和执行回执。每条包括决策前原生步号 `step`、该候选对应的客户端 `actions`（可给文件引用）、提交执行的前缀行数，以及回执确认的 `executed_native_steps`。若执行提前停止，保留停止原因和实际执行范围。训练清单按顺序列出确认已执行的决策。

## 3. 每局给一条正式结果

当前 MC 训练器读取 UTF-8 的 `episodes.jsonl`，每行一局，路径相对清单。下面的示例表示该局执行两次决策后成功。

```json
{"episode_id":"ep-001","case_id":"taskA/layout2/seed17","split":"train","policy_id":"atom-example-v1","task":"Put both apples in the basket.","step_limit":200,"controller":"atom_only","scored_episode":true,"task_success":true,"end_reason":"task_success","decisions":["ep-001/0.pt","ep-001/1.pt"]}
```

`task` 填完整 L3 原文，`step_limit` 填本局总原生步数上限。`case_id` 标识任务实例，同一布局、变体和随机种子的重试共用该值。`decisions` 列出从首个决策到正式终局的完整有序记录。正式失败（含按任务规则判负的超时）用 `scored_episode=true, task_success=false`。若中途接管、采集断开或结局未知，请单独标记原因并从这份有标签清单排除。终局结果只用于计算训练目标。

## 4. 框架定稿后的首包与训练后的联调

| 阶段与样例 | 双方怎样核对 |
|---|---|
| **首包示例（若采用当前方案）**。一份冻结 Atom 专家导出和策略说明，一局完整短轨迹，至少两个相邻的已执行决策，每个决策有 `.pt` 和对应回执，另附一行整局结果。 | **MC** 用正式 0/1 作为每个已执行决策的目标，检查 logits、BCE 和 judge 梯度，确认专家保持冻结。**TD** 用同一局下一条记录计算冻结 teacher 的概率，验证前一条的 bootstrap 和最后一条的终局目标。teacher 和所有目标值由我们计算。若首包有三次连续决策，还可单独验证在终局之前截取训练窗口时的 bootstrap 边界。 |
| **同一局的指令来源**。约定首包时，双方从该局已有的实际请求或运行记录中选一种，关联到 `episode_id`。记明最初的 L3 由谁下发；若整局沿用该指令，记一次即可。若途中使用或更新了 L2/L1，在对应决策注明来源，例如 Atom 自行生成或 Auriga 下发。 | 我们把指令来源和该局执行回执一起读，确认哪些轨迹代表 Atom 从收到 L3 到终局都独立执行，并据此填写 `controller="atom_only"`。 |
| **同一决策的一次动作对照**。请任选首包中的一步，在同一观测、L3、记忆、采样随机状态和配置下，各跑一次关闭和开启采集的推理。附两份客户端动作，或附形状、最大绝对差及所用数值容差。 | 核对只读采集保持原有动作。该对照可在模型服务端完成，两次结果仅用于比对，训练清单只索引实际执行的那次。 |
| **跑完整训练入口时再补**。现有 MC 命令读取 `train` 和 `val`，各需至少一个不同的 `case_id`。首包若用作 train，再补一个独立 val 实例即可。若还要联调 cross-TD，再提供第二个独立的 train 实例，供两个训练折使用。 | MC 可走完训练、验证、保存和重载。我们负责把同一批缓存接入通用 TD 的 `AtomBackend`、转换清单并分折，用对折 teacher 检查 cross-TD。该适配尚待真实样例验证。首包验收关注字段、时序和梯度，概率校准留给后续独立评测集。 |

**Judge 训练完成后的在线联调。** 双方选同一个 Atom 候选，以 `(episode_id, index)` 关联该决策的落盘记录，记下实际使用的 Atom `policy_id` 和 Judge 权重版本。在线端记录 Auriga 在这次决策中收到的 `q_l3`；我们用同一份 Judge 权重读取这条记录，离线重算 `q_l3`。双方根据届时的推理精度约定数值容差，用两个分数的绝对差核对线上和离线评分是否一致。
