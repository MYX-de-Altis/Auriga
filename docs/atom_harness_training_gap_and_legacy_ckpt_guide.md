# Auriga × StellarVLA-Atom：历史 Harness 推理与训练 Gap 分析及旧 Checkpoint 实测适配指南

> **读者对象**：负责 Auriga Atom 接入、旧 Checkpoint 复现/摸底评测、以及 Atom v2 联合联调的工程师。  
> **文档范围**：纯分析与设计文档，不涉及代码改动。文中所有统计数据、Episode Trace、文件路径与行号均基于以下已验证证据核对：
> - 实测实验归档：`ste-bj-4090-2:/home/shared/yuheng_atom_min2_vs_walloss_10x5_20261204/`（10 任务 × 5 布局 = 50 局 × 3 主对照臂 + 10 组历史模式，含全部 52 次 `atom_min2` 与 46 次 `atom_before` 调用的 `events.sqlite` 及 `policy_prediction` 原始轨迹）
> - 训练数据集与配置审计：RoboDojo SFT（`robodojo_sim_arx_x5` 51,209 atoms / 15,955 L2s；`robodojo_sim_arx_x5_gpt_61_sol_relabeled` 50,207 atoms）及 `StellarVLA-Atom` / `Auriga` 对应分支源码。

---

## 0. 一页速览（TL;DR）

1. **先分清你在测哪个旧 Checkpoint**：团队常测的两个旧 ckpt——**Wave-1 `atomref`**（`origin/refiner_train`，MSE 连续夹爪 + 未屏蔽夹爪本体 + Refiner ON + `l1_overlap=0`）与 **SZ `robodojo_sft`（`new_43k`）**（`origin/pretrain_training`，BCE 夹爪 + **夹爪本体被屏蔽为 `-1`** + 无 Refiner + `l1_overlap=8` + `drop_sub_task=0.0`）——在训练假设上有本质差异，不能混用同一套评测配置。
2. **之前 Harness 跑旧 ckpt 暴露出 7 大结构性 Gap**：其中最隐蔽的包括：
   - 旧 ckpt **78%–85%** 的 L1 训练样本都是**多段未来切换序列**，而 Auriga（包括 `min_motions=2`）在 Motion 1 **从未发过 `atom_task_sequence`**，推理 100% 落在训练只占 **10.4%–17.8%** 的单段格式；
   - `atom_min2` 表面涨了 **+16.2 pts**（有调用局 `35.7% -> 51.9%`），实为两个 Bug **负负得正**：`GripperTracker` 在半开状态（中位 `g=0.651`）拦腰砍断抓取 + 旧 ckpt **87% 无视双臂 `"Keep still"`**（中位乱动 `66.9 mm`、最大 `334 mm`）靠惯性顺手把抓手闭合并抬起；
   - 训练中 **98.9%**（帧加权）的单臂 `"Keep still"` 停在 home+张爪且 `idle_command_probability=0.0`，导致中途（`nat>0`）单臂调用时闲置臂位移从 `0.6 mm` 暴涨至 **140–190 mm（最大 387 mm）**并擅自松爪；
   - 老服务端（`origin/refiner_train`、`origin/pretrain_training`）**静默忽略 `omit_global_task`**；老客户端 `AtomSession` 跨 IK 断帧（`rec=0`）且存在**模 4 `[M_j]` 瞬间归零 Bug**。
3. **现在测试旧 Checkpoint 该切什么分支？**
   - **严格复现历史基线（YuHeng 原版 `atom_min2`）**：Auriga 用 `feat/atom-delegate-rebased`（`0a55aaf`），服务端用 `origin/refiner_train`（`f2228b0`，测 `atomref`）或 `origin/pretrain_training`（`aafbf5a`，测 `robodojo_sft`）。
   - **强烈推荐（先剥离 Harness 硬 Bug，测旧 ckpt 真实上限）**：Auriga 用 **`feat/atom-v2-unified`（`abbb13b`）** + 服务端用 **`StellarVLA-Atom:feat/atom-v2-unified`（`8e42357`）**（100% 向后兼容加载两类旧权重，且补齐了 `omit_global_task`、`explicit_recent_v1`、`hello_ack` 握手与 `replan_steps=16`）。若必须连老服务端，需显式加 `--allow-legacy-server`。
4. **Harness 适配边界**：修复夹爪结算、连续头视缓存、真正生效的 `omit_global_task`、发送真实 `atom_task_sequence` 与调用前闲置臂归 home，可以在不重训的前提下显著榨出旧 ckpt 的上限；但**非 home 持物单臂/双臂 hold、单段静态 L1 原生分布对齐、以及 35-task L3 坐标过拟合**是旧 ckpt 的训练硬天花板，必须靠 v2 重训根治，切勿把针对旧 ckpt 的 workaround 固化成长期架构债。

---

## 1. 旧 Checkpoint 的真实训练逻辑全景（避免误判基座假设）

在排查推理问题前，必须先锚定**模型在训练时到底见过什么**。团队内部目前最常拿来评测的两个历史 Atom Checkpoint 在损失函数、本体输入、记忆/重叠窗口和 Refiner 上差异极大，下面一并给出与基线 `walloss` 的完整对照：

| 维度 | Wave-1 `atomref`（Auriga 10×5 实测所用） | SZ `robodojo_sft`（`new_43k` / 主干 SFT） | 对比基线 `walloss`（`dc22d90` 实测所用） |
| :--- | :--- | :--- | :--- |
| **权重 / 来源分支** | `base50000_refiner20k_ali_fixed_gbs64_20261116/25_20000`<br>训练自 `StellarVLA-Atom:origin/refiner_train` (`f2228b0`) | `new_43k`（及 `100k` 系列）<br>训练自 `StellarVLA-Atom:origin/pretrain_training` (`aafbf5a`) | `stage1_memory.yml` + `stage2_refiner.yml`<br>（`KeyframeMemoryRoboDojoPolicy`） |
| **训练配置 YAML** | `workspace/robodojo/atoms_base_gpt_61_sol_relabeled_50k.yml`<br>+ `scripts/refiner/validation/20261116/restart/formal.yml` | `pretrain_config/robodojo_sft/train.yml` | `stage1_memory.yml` + `stage2_refiner.yml` |
| **训练数据与标注** | `robodojo_sim_arx_x5_gpt_61_sol_relabeled`（50,207 atoms，70 局 held-out）；Base 50k×GBS 80（~79.7 ep）+ Refiner 20k×GBS 64（~25.5 ep） | `robodojo_sim_arx_x5`（51,209 atoms，15,955 L2s，`qwen3.8-flash` 标注 `rd_official_v2`/`rd_l2_m1`，**0 局 held-out**） | RoboDojo 仅 L3 任务指令，无外部 planner |
| **预测目标 & 归一化** | `v_pred`，`norm_key=ex_normal`，`action_alignment=state_t`，25 Hz，`action_horizon=32` | `v_pred`，`norm_key=robodojo_arx_x5`，`action_alignment=state_t_plus_1`，25 Hz，`action_horizon=32` | `v_pred`，`state_t`（`120cd0c` 之前），25 Hz，`action_horizon=32` |
| **夹爪损失 & 本体可见性** | 连续 **MSE** 夹爪；**夹爪本体未屏蔽（UNMASKED）** | **BCE** 夹爪（`train.yml:4`，`new_43k` 评测曾开 `--binarize-gripper`，`aafbf5a` 起默认连续概率）；**夹爪本体 `[9, 19]` 被屏蔽置 `-1`**（`model_wrapper.py:559-565`） | 连续 **MSE** 夹爪；**夹爪本体未屏蔽**（`hidden_grippers=()`） |
| **Stage-2 Refiner** | **ON**（`--refiner checkpoint`：`num_steps=10, refine_loops=4, refine_step_scale=0.25`） | **无 Stage-2 Refiner**（`--refiner off`） | **ON**（4 pass × 0.25 scale，10 ODE steps，位置二阶差分抖动降至 `0.2559×`） |
| **多段 L1 拼接 & 重叠** | `joint_atom_tasks: true`，**`l1_overlap_frames: 0`** | `joint_atom_tasks: true`，**`l1_overlap_frames: 8`**（`train.yml:79-80`） | 无 L1/L2，仅单行 `Instruction: <L3>` |
| **L1 边界动作 Mask** | `mask_actions_after_atom: false`（32 步跨 atom 自由延展） | `mask_actions_after_atom: false`（32 步跨 atom/L2 自由延展） | 全 32 步监督 |
| **反事实静止注入 (`idle`)** | **`idle_command_probability: 0.0`**（`joint_atom_tasks=True` 时代码明文禁止，`origin/refiner_train:atom_dataset.py:153`） | **`idle_command_probability: 0.0`**（`train.yml:78`） | 不适用 |
| **三层 Prompt Dropout** | `drop_global_task=0.2`, `drop_sub_task=0.2`, `drop_atom_task=0.2`（全 drop 时均匀保底 1 层） | `drop_global_task=0.2`, **`drop_sub_task=0.0`**, `drop_atom_task=0.2`（**`L1_only=0%`, `L3_only=0%`**） | 无 dropout |
| **短期 & 长期记忆** | `short_term_max=15 (stride=4)`, `long_term_max=10`（训练 `N~U{0..15}`, `K~U{0..min(10,pool)}` 均匀随机子集） | 同左（`train.yml:70-72`） | 模型自选 `SelectionGrammar`（每 48 帧 16 选 1，`capacity=22`，`<|kf_skip|>` 拒脏帧，特定任务 `box_crop=True`）；`short_term=0`（仅传送带 `(2,4)`） |
| **观测/状态扰动 & 采样** | `state_noise: null`，无 live `ObsAug`，**1/atom 均匀采样**（局内帧权重偏斜中位 `15.4×`、最大 `565×`） | 同左（`1/atom` 均匀采样） | 帧级采样 |
| **实测 `replan_steps`** | 24 步（`0.96 s` 盲跑） | 24 步（老 `worker.py:37` / `checkpoint_contract.py:22` 硬编码） | **16 步**（`0.64 s` 闭环） |

### 关键基座认知纠正（两个最容易踩的误判）

1. **不要把 `atomref` 当成无 Refiner / BCE 屏蔽模型，也不要把 `robodojo_sft` 当成支持无 L2 推理的模型**：
   - 跑 `ste-bj-4090-2` 10×5 实验的 `atomref` 实际上已经开了 **Stage-2 Refiner** 且**没有**屏蔽夹爪本体，因此它暴露出来的崩溃（非 home 弹回、无视双臂 `Keep still`、L3 碾压、过早截断）**不是**“缺 Refiner”或“BCE 夹爪盲区”造成的，而是**数据分布 + Prompt 格式 + Harness 契约错配**的直接产物。
   - 反过来，如果拿 SZ `robodojo_sft`（`new_43k`）上 Auriga 评测，它除了继承 `atomref` 的全部结构性 Gap 外，还会**额外叠加**：(a) 夹爪本体 `[9, 19]` 全置 `-1`（必须靠 RGB 猜夹爪开合）；(b) `drop_sub_task=0.0`（绝对不能省 L2）；(c) `l1_overlap_frames=8` 把单段 L1 训练占比进一步压低到 **10.4%**；(d) 无 Stage-2 Refiner 导致的接触阶段高频抖动。
2. **两个旧 ckpt 共同的底层“训练世界观”**：
   - 模型在训练中看到的**不是**“给我一条当前单段静态 L1，我在当前段内老实执行并在段尾停住”，而是“给我一条涵盖未来 32 步的**多段预告序列**（含重叠/切换步号）+ 完整 L3/L2（经常顺带拼接了下一个 L2），我沿着演示轨迹顺滑地跨过当前 L1 边界继续往下做”。

---

## 2. 之前 Harness 推理与旧 Checkpoint 训练之间的全部 Gap 与未对齐点

下面按根因逐一拆解 7 个核心 Gap，并附上 `ste-bj-4090-2:/home/shared/yuheng_atom_min2_vs_walloss_10x5_20261204/` 的实测数字、代码位置与具体 Episode Trace。

### Gap 1 — Prompt 多段未来序列 vs 推理 100% 单段静态 `Atom Task`（含 `min_motions=2` 假前提揭秘）

#### 训练侧真实分布
在 `joint_atom_tasks=true` 下，训练时给定 `anchor`，系统会把未来 32 步 `[anchor+1, anchor+32]` 内覆盖到的**所有** atom 拼成带步号的多段序列（`wall_x/model/core/atom_memory.py:50-73`）：
- **Wave-1 `atomref`（`l1_overlap_frames=0`）**：
  - 保留 L1 的训练样本中，**约 78%** 都是 `"Execute in order: steps 1-X: ... Then steps (X+1)-32: ..."` 多段格式；**只有约 17.8%** 的总抽样（约 22% 的 L1-present 抽样）是推理时用的单段静态 `Atom Task: Left arm: ...; right arm: ....`。
  - 同时，因为 `subtasks_over(anchor+1, anchor+1+32)` 跨窗查 L2（`atom_dataset.py:374-378`），**28.04%**（`14,359.6 / 51,209`）的训练样本存在未来 L2 泄露：**25.84%** 把未来 L2 拼接进 `Sub Task:`（`L2_k. L2_{k+1}.`），另有 **2.20%** 在 `anchor == l2.end - 1` 时静默把当前 L2 替换成下一个 L2。
- **SZ `robodojo_sft`（`l1_overlap_frames=8`）**：
  - 在全部 51,209 个 atom 期望抽样中：**68.2%** 是 `"Transition between instructions during overlapping steps: steps ..."`（在非 drop 的 L1 样本中占 **85.4%+**），**21.3%** drop/omit L1（且 **13.8%** 含有 `"Motion annotation unavailable."`），**单段静态 `Atom Task:` 仅占 10.4%（`5,338 / 51,209`）**！
  - 未来 L2 泄露同样高达 **23.61%**（`22.65%` 多 L2 拼接 + `0.96%` 静默替换），外加 **`7.18%`（`3,676.9`）的跨 L2 anchor 溢出**——`ov=8` 把 `anchor` 推过 `atom.end` 落进 `L2_{k+1}`，导致 `Sub Task:` 已切换为 `L2_{k+1}`，而 `steps 1-k` 里还残留着 `L2_k` 的过期 L1 文本。

#### 推理侧代码实锤：`min_motions=2` 的前提在代码里根本没成立
`atom_min2` 实验的说明文档（`README.md:27`）声称引入 `atom_l1_min_motions=2` 是为了匹配训练假设（*“一个动作之后总跟着下一个动作”*）。但逐行核对 `feat/atom-delegate-rebased` 代码：
- `auriga/runtime/policy/delegation.py:121-125, 392-397` 仅在客户端本地把 `next_motions` 存成待切换队列；
- `auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py:596-605` 构造 `infer.observation` 时，**只发了单段 `observation["atom_task"] = dict(atom)`，从未填充或发送 `atom_task_sequence`**！

结论：在 Motion 1 执行期间，**`atom_min2` 发给 Atom 的 Prompt 与 `atom_before`（`min_motions=1`）逐字节完全一致**，推理 100% 落在训练仅占 **10.4%–17.8%** 的极少数单段静态格式上。

---

### Gap 2 — `GripperTracker` 半开过早截断 + 假 `"Keep still; Keep still."` 两个 Bug 意外负负得正

既然 `atom_min2` 在 Motion 1 发给模型的输入与 `atom_before` 完全一样，为什么 `atom_min2` 在实际调用 Atom 的 episode 上成功率反而从 **`35.7% (10/28)`** 大涨到 **`51.9% (14/27)`（+16.2 pts）**？对全部 `events.sqlite` 与 `policy_prediction` 原始动作块做运动学还原后，真相完全浮现：

```mermaid
flowchart LR
    A["Motion 1: Grasp"] --> B["Bug 1: GripperTracker 过早截断\ng<=0.80 连续3帧 + settle=2\n截断时中位 g=0.651，扔掉后10帧(已闭合至 0.286~0.404)"]
    B -->|"atom_before: 无后续动作"| C["直接交还 GPT\n物体未夹紧或未离桌 -> 失败"]
    B -->|"atom_min2: 塞入 24 步假 Hold"| D["发送 Left: Keep still; right: Keep still."]
    D --> E["Bug 2: 旧 ckpt 87% 无视双臂 Keep still\n(idle=0.0, mask_after_atom=false)\n顺着演示惯性继续走"]
    E -->|运气好| F["顺手把爪合到 0.05 并抬起 +50~75mm\n(hang_mugs l0/l2/l3, build_tower l3 翻赢)"]
    E -->|运气差| G["中途松爪掉物 / 狂甩 208~334mm\n(sweep_blocks l2/l3/l4, pack_objects l3/l4)"]
```

#### 实测证据 A：`GripperTracker` 拦腰砍断抓取
在老版 Auriga（`feat/atom-delegate-rebased:auriga/runtime/policy/gripper_events.py:35-38` 与 `delegation.py:418,486`）中：
- 只要模型预测的夹爪值落入 `<= CLOSED_AT_MOST (0.80)` 连续 `PERSIST_ROWS = 3` 帧就立刻触发 `closed` 事件，并在 `cut = min(event["row"] + settle + 1, len(rows))`（默认 `settle = 2`）处强行截断当前 24 步 chunk。
- 统计全部 close 截断点（来自 `policy_prediction` 原始块）：
  - **`atom_before`（`n=41` 次 close 截断）**：截断瞬间中位 **`g_at_cut = 0.651`**（仍处于半开闭合斜坡上！），而被直接扔掉的**同一预测块后 10 帧**实际上已经继续闭合到中位 **`0.404`**（残余闭合幅度中位 `0.289`）。高达 **`23/41 (56%)`** 的截断——以及 **`22/31 (71%)`** 的单动作调用——扔掉了 **`> 0.15`** 的进一步闭合量，直接把半闭合的手交还给 GPT（如 `hang_mugs l0 c1` GPT 被迫自己执行 *“Closing grip around cup”*，`c3` 被迫接手 *“I'll lift the center mug”*）。
  - **`atom_min2`（`n=45` 次 close 截断）**：过早截断完全一样——中位 `g_at_cut = 0.645`，被扔掉的后 10 帧最低中位 **`0.286`**（残余闭合 `0.304`），`28/45 (62%)` 丢弃了 `> 0.15` 的闭合量。
  - 在需要立刻转 `Place` 的 2-motion 调用里，过早截断直接引发**空抓/滑脱**：`organize_table l1 c1`（在 `g=0.781` 截断切 M2 `Place clock on drawer`，96 步接管，日志 *“reached drawer top empty”*）；`organize_table l2 c1`（在 `g=0.678` 截断切 M2，116 步接管，日志 *“clock fell onto desk”*）。

#### 实测证据 B：旧 ckpt 87% 彻底无视双臂 `"Keep still; Keep still."`
在 `atom_min2` 的 52 次调用中，34/52 (65%) 塞入了 24 步假 hold 项（`Atom Task: Left arm: Keep still; right arm: Keep still.`），实际执行到 30 个 HOLD chunk。统计这 30 个 HOLD chunk 的真实运动学：
- **中位最大单臂末端位移 = `66.9 mm`**（均值 **`94.3 mm`**，最大 **`334.0 mm`**，出现在 `pack_objects_into_box l3 c1`）；
- **`26/30 (87%)`** 移动 `> 30 mm`，**`22/30 (73%)`** 移动 `> 50 mm`，**`13/30 (43%)`** 移动 `> 100 mm`；
- **`24/30 (80%)`** 改变了夹爪开度 **`> 0.15`**！

原因在于训练时 `idle_command_probability = 0.0` 且 `mask_actions_after_atom = false`（RoboDojo 自然双臂静止仅占 `9.23%` 帧，且几乎都在起止态、从未出现在抓取中途）。模型根本没学过“抓到一半停住”，于是直接无视 `"Keep still"`、按演示惯性往下执行：
- **负负得正的偶然翻盘**：
  - `hang_mugs l0 c1/c2/c3`：M1 分别在 `g = 0.59 / 0.565 / 0.55` 被砍，假 HOLD 顺手闭合到 **`0.059 / 0.050 / 0.047`** 并向上抬起 **`dz = +62.1 / +14.9 / +51.2 mm`**，直接把 `hang_mugs l0` 从 `atom_before` 失败翻成 `atom_min2` 成功（GPT 紧接着记录 *“The white/ochre/yellow mug is lifted”*）；
  - 同样靠假 HOLD 补合/抬起获益的还有 `hang_mugs l2/l3`、`build_tower l3`（位移 `147 mm, dz=+75 mm`）、`sweep_blocks l2/l4`（`dz=+58 / +143 mm`）。
- **不可控的附带破坏**：
  - `sweep_blocks l3 c1`：HOLD 先闭合到 `0.097`，紧接着**自己重新张爪 `0.478 -> 0.999`**（GPT 日志：*“The first grasp reopened”*）；
  - `pack_objects_into_box l4 c1`：HOLD 期间夹爪重新张开 **`0.696 -> 0.995`**；
  - `sweep_blocks l2 c2` 与 `l4 c2`：左臂在 HOLD 期间**松开扫把**（`0.28 -> 1.0`, `0.20 -> 1.0`）；
  - `pack_objects_into_box l3 c1` 与 `play_stacking_toy l3 c1`：HOLD 把手里物体分别猛甩 **`334.0 mm (dz=+241 mm)`** 与 **`208.4 mm (dz=+81.5 mm)`**；`sweep_blocks l0 c1` 在 M2 期间把扫把掉回桌上（96 步接管）。

---

### Gap 3 — 非 Home 单臂 `"Keep still"` 崩溃 + `atom_global_task=send` L3 演示顺序碾压

#### 训练侧根因：98.9% 闲置臂都在 Home + 张爪
全量审计 `robodojo_sim_arx_x5` 的 `29,983` 个有描述单臂运动 atom（`1.14M` 帧）：
- **`98.1%`**（按帧加权高达 **`98.9%`**！）的单臂 `"Keep still"` 样本中，静止臂停在 **HOME 位姿（`p50 = 1 mm, p95 = 3 mm`）** 且 **夹爪完全张开（`98.8%` / 帧加权 `99.4%`）**；
- 只有 `555` 个 atom（`1.9%` / 帧加权 `1.1%`）的静止臂距 home `> 5 cm`；只有 `351` 个（`1.2%` / 帧加权 `0.6%`）的静止臂处于闭爪状态；
- 同时 `idle_command_probability = 0.0` 没有注入任何反事实静止样本。

#### 推理侧实测灾难：`nat == 0` vs `nat > 0` 天壤之别
统计每次调用首个 24 步 chunk（`inf#0`）中，**被明确指令 `"Keep still"` 的那条臂**的末端位移：

| 调用时机 | 实验臂 | 样本数 | 闲置臂中位位移 | 最大位移 | 位移 `> 50 mm` / `> 100 mm` 占比 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`nat == 0`（起点，双臂在 Home）** | `atom_min2` | 22 | **`0.6 mm`** | `1.4 mm` | `0/22` (0%) / `0/22` (0%) |
| **`nat == 0`（起点，双臂在 Home）** | `atom_before` | 22 | **`0.5 mm`** | `1.4 mm` | `0/22` (0%) / `0/22` (0%) |
| **`nat > 0`（中途调用，IK 移过臂且 `rec=0`）** | `atom_min2` | 28 | **`140.0 mm`** | **`345.7 mm`** | **`14/28 (50.0%)` `> 100 mm`** |
| **`nat > 0`（中途调用，IK 移过臂且 `rec=0`）** | `atom_before` | 23 | **`190.2 mm`** | **`387.2 mm`** | **`13/23 (56.5%)` `> 100 mm`** |

具体表现为两类反复触发 24 步 `monitor_takeover` 的致命故障：

1. **L3 演示顺序先验碾压 L2 + L1（`atom_global_task=send`）**：
   - `organize_table` 训练演示固定顺序为 `clock (L) -> figurine (L) -> mouse (R) -> keyboard`。
   - **`organize_table l1 c2`（`nat=245`）** 与 **`organize_table l2 c2`（`nat=335`）**：放完闹钟后 GPT 决定先处理鼠标，下发 `L2: Place the mouse on the mouse pad`、`L1: Left arm: Keep still; right arm: Grasp the red mouse...`——但 `atom_global_task=send` 把包含 *“put the figurine on the stand”* 的整任务 L3 一起喂给模型。Atom **无视 L2 与 `Left arm: Keep still`**，直接把左臂甩出 **`345.7 mm`（`l1`） / `239.6 mm`（`l2`）** 扑向 figurine，第 24 步当场触发 `monitor_takeover`！（`organize_table l0 c2` 左臂同样冲出 `151.9 mm, dz=-136.7 mm`。）
   - 类似的对象指向无视（视觉/演示先验压过 L1 物体指代）在主动臂上也频发：`fill_pen_holder l1 c1`（`nat=224`，指令抓浅蓝马克笔却冲向**白笔** `224 mm`，24 步接管）、`fill_pen_holder l0 c1`（`nat=715`，要抓黑金笔却远离 `164 mm`）、`hang_mugs l1 c2`（`nat=160`，要抓白杯却去**黄杯**）、`fasten_screws l1 c1`（`nat=385`，要抓右侧红螺丝，右爪却张开 `0.208->1.006` 冲向**中间红螺母** `194 mm`）。
2. **非 Home 强行弹回 + 擅自松爪**：
   - 只要 Auriga IK 把闲置臂留在工作区半空或半闭爪，旧 ckpt 会把“停在 home + 张爪”当成 `"Keep still"` 的唯一条件反射，直接把闲置臂拽回 `140–334 mm` 并把爪张到 `1.0`：
   - `hang_mugs l4 c2`（`nat=164`：左爪从 `0.776 -> 1.001` 弹飞 **`333.5 mm`**，立即接管）；
   - `fasten_screws l1 c1`（`nat=385`：左爪从 `0.708 -> 0.996` 弹飞 **`213.3 mm`**，接管）；
   - `make_toast l1 c1`（`atom_before`, `nat=107`：左爪从 `0.096 -> 1.0` 弹飞 **`190.2 mm`**，接管）；
   - `hang_mugs l2 c3`（`atom_before`, `nat=238`：右爪从 `0.598 -> 1.0` 弹飞 **`286.5 mm`**，触发 `safety_stop` IK 失败）；
   - `hang_mugs l0 c2/c3`（`279 / 225 mm`）、`make_toast l0 c2`（`258 mm`, `g: 0.517 -> 1.0`）、`organize_table l3 c3 / l4 c2`（`296 / 282 mm`）。

---

### Gap 4 — `omit_global_task` 在老服务端静默失效

- 在 Auriga 老分支（`feat/atom-delegate-rebased:auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py:600-601, 622-623`）中，配置 `wall_oss.atom_global_task = "omit"` 会在请求体写入 `observation["omit_global_task"] = True`，并在客户端日志记录 `l3=None`。
- **但主干 `StellarVLA-Atom` 的 `origin/pretrain_training`（`aafbf5a`）与 `origin/refiner_train`（`f2228b0`）根本没有实现 `omit_global_task`！**（该字段此前仅存在于未合入主干的本地临时补丁 `ffe003d` 中，见 `start_atomref_server.sh:151`。）
- 老服务端既不报错也不读取该字段，依然把必填的 `obs["instruction"]` 原封不动拼成 `Global Task: ...` 送给模型——导致评测者在 Auriga 日志里看到 `l3=None`，误以为测了“去 L3 消融”，实则模型**100% 一直在吃 L3**。

---

### Gap 5 — `AtomSession` 跨 IK 断帧（`rec=0`）+ 假时钟 `4R+3` 导致模 4 `[M_j]` 归零 Bug

- **老服务端硬校验**（`origin/pretrain_training:wall_x/serving/robodojo/atom_policy.py:218-222`、`origin/refiner_train:atom_policy.py:187-190`）：服务端通过 `recent_frames(now, short_term, stride)` 计算所有满足 `now - 4k >= 0` 的帧号，如果 `raw["recent"]` 缺任何一帧直接报错拒收。
- **老客户端被迫伪造假时钟**（`feat/atom-delegate-rebased:auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py:544-574`）：因为 Auriga 在两次 Atom 调用之间会执行自己的 IK 工具（期间不向 `AtomSession` 喂头视帧），真实 `sim_frame` 出现断层。为了骗过老服务端校验，老客户端每次新调用都重置 `recent=[]` 并用假时钟 `4R+3` 重编帧号，同时计算剩余长期记忆槽位：
  ```python
  # xpolicylab_ws_client.py:565 (feat/atom-delegate-rebased)
  slots = max(0, self.stride - 1 - d)   # stride=4, d = (now - start) % 4
  ```
- **引发三大副作用**：
  1. **中途调用 100% `rec=0` 复合 OOD**：`atom_min2` 全部 **`29/29`** 次中途调用（`nat=72..932`）首帧 `recent=[]`（`rec=0`），而训练中 `(t >= 60, rec=0, lt=0)` 的复合冷启动组合占比仅 **`0.57%`**！
  2. **模 4 `[M_j]` 瞬间归零 Bug**：只要一次 `gripper_event` 提前截断把 `(now - start) % 4` 移到 `3`，`slots = max(0, 3 - 3) = 0`，**所有长期记忆帧 `[M_j]` 瞬间清零（`lt: 3 -> 0`）**，直到凑满 `count == 15` 才重新蹦出来！该 Bug 在 `ste-bj-4090-2` 实测日志中被直接抓到：
     - `hang_mugs l3 c3 inf#3`（`lt: 3 -> 0`）
     - `organize_table l4 c2 inf#3`（`lt: 3 -> 0`）、`organize_table l4 c3 inf#3`（`lt: 3 -> 0 -> 6`）
     - `pack_objects_into_box l0 c3/c4 inf#3`（`lt: 3 -> 0`）
     - `sweep_blocks l2 c2/c3`（`lt: 2/3 -> 0`）
  3. **新段前 60 步 `[M_j]` 上限被腰斩至 3 帧**：即便不是 `d==3`，假时钟窗口在凑满 15 帧近期记忆前也只能放 `<= 3` 帧长期记忆（而非模型容量 `10`）。

---

### Gap 6 — `Recent view` 满窗尾偏移、`[M_j]` FIFO 驱逐、`replan_steps=24` 与 46% 零调用混淆项

1. **`Recent view` 永远卡在训练 5.8% 极端上尾**：训练随机采样 `N ~ U{0..15}`（均值 `7.2`，满窗 `N==15` 仅占 **`5.8%`**），推理只要连续执行超过 60 步（`2.4 s`）就 100% 喂满 `15` 帧（加上最多 `10` 帧 `[M_j]` + `3` 帧当前视角 = **28 张图**），视觉 token 饱和加剧了模型走视觉捷径而忽略 L1 文本。
2. **`[M_j]` 驱逐机制错配**：训练从全部历史 atom 起始帧中抽取**均匀随机子集**（均值 `3.6` 帧，保留早期任务线索）；推理端 `_last(..., 10)`（`atom_policy.py:225, 250-251`）做纯 FIFO 截断，多轮调用后永久丢弃早期关键帧，直接伤害 `cover_blocks`、`imitate_sorting_sequence`、`arrange_largest_number` 等记忆任务。
3. **`replan_steps=24`（0.96 s 盲跑）vs `walloss` 的 `16`（0.64 s）+ 24 步毛刺接管**：
   - RoboDojo 训练集中 **34.3%** 的 joint atom 长度 `< 24` 帧（p10=`7f`, p25=`15f`, med=`32f`），在 `mask_actions_after_atom=false` 下 **77.5%** 的 chunk 在第 24 步前就跨过 `atom.end`；24 步盲跑比 `walloss` 的 16 步多出 50% 开环漂移时间。
   - 同时 `atom_min2` 把 `atom_l1_monitor_every_chunks=1`（24 步查一次）配 `monitor_takeover_consecutive=1`，导致 **6/11 次接管都在 chunk 0 第 24 步就一刀切死**（此时典型宏观 L1 才走了一半，中位时长 39–59 帧）。
4. **46% 零调用混淆项（谨防看错总分）**：在 `ste-bj-4090-2` 的 50 局对照中：

| 实验臂 | 总体成功率（得分） | **未调用 VLA 局**（纯 Auriga IK） | **实际调用 VLA 局** | 共同调用局配对 vs `walloss` |
| :--- | :---: | :---: | :---: | :---: |
| **`walloss` (`dc22d90`)** | **31/49 (63.3%, 78.3)** | 1 (1/1) | **30/48 (62.5%)** | — |
| **`atom_min2` (`87c97bf`)** | 28/50 (56.0%, 69.3) | **23/50 (46%) → 14/23 (60.9%)** | **14/27 (51.9%)** | 14/26 (54%) vs 17/26 (65%) |
| **`atom_before` (`feec5f5`)** | 24/50 (48.0%, 61.6) | **22/50 (44%) → 14/22 (63.6%)** | **10/28 (35.7%)** | 10/28 (36%) vs 18/28 (64%) |
| *历史 `atom whole`* | *22/50 (44.0%, 63.3)* | *4 (4/4)* | *18/46 (39.1%)* | *18/45 (40%) vs 28/45 (62%)* |

   - `atom_min2` 有 **46% 的局根本没调用 Atom**（例如 `fold_clothes` 0/5 调用，2 局失败全是 Auriga IK 自己卡死，而 `walloss` 5/5 270 步通关）；并且即使在不走 L1 拆分的 `atom whole` 模式下，Atom 也落后 `walloss` **-19.3 pts**（44.0% vs 63.3%）。此外，`atom_l1_use=suited` 把插笔/摆放等精密动作全留给 IK，导致 `fill_pen_holder l4`（Atom 5/5 成功）、`organize_table l3/l4`（Atom 3/3 成功）最终仍因 IK 耗尽 500–900 步触发 `actor_no_progress` 而失败。

---

### Gap 7 — 对照 `StellarVLA-Atom` 本地评测 `wall_x/evaluation/robodojo/harness.py` 的坑（防误踩）

如果你的评测同时会用到 `StellarVLA-Atom` 仓库自带的本地评测 Harness（`wall_x/evaluation/robodojo/harness.py` + `worker.py`），**注意老分支（`origin/pretrain_training` / `origin/refiner_train`）里的本地 Harness 还有一套独立的重度漂移**（与 Auriga 不同）：
1. **6 阶段微 L1 vs 训练 2–3 阶段宏 L1**：老 `harness.py:22-54` 强迫 GPT 拆成 `reach -> grasp -> lift -> place -> release -> retract` 6 个微阶段，且使用 `Retract`（训练 `Retreat` 4,075 次 vs `Retract` 368 次，11:1）和 `gripper`（训练仅占 3.0%，74.8% L1 不带臂/夹爪主语）。而训练 `lang_l1.jsonl` 中 **`grasp`（n=14,263，中位 41f，98.4% 已含 reach+descend+close）** 和 **`place`（n=10,058，中位 43f，95.9% 已含 lift+transport+lower+release）** 本身就是宏原语，`grasp -> place` 是头号直接转移（8,979 次），单独的 `reach`/`lift`/`release` 稀少 7–15 倍！
2. **`replan` 强制污染 `[M_j]` + 禁止中途改词**：老 `harness.py:233-245` 在 `atom_status != "completed"` 时禁止调用 `set_atom_task`，逼着 GPT 走 `replan(force=True)`，每次卡住/失败都把 `atom_index += 1` 并立刻把**失败现场帧推入 `[M_j]`**（`worker.py:167-168`），叠加 6 阶段微拆分迅速打爆 `capacity=10`、把早期关键线索帧全部挤出 FIFO。
3. **硬编码 `replan_steps=24` 与 `(15, 4)`**：老 `worker.py:37,169,223`、`deploy.py:78` 和 `checkpoint_contract.py:22` 硬编码了 `24` 步和 `recent_frames(now, 15, 4)`。

> 以上 3 项本地 Harness 漂移已在 `StellarVLA-Atom:feat/atom-v2-unified`（`8e42357`）中全部修复；**不要**直接拿老分支的 `harness.py` 去评估新旧 ckpt 的上限。

---

## 3. 如果要测试“之前的旧 Checkpoint”，应该用哪个分支？

### 3.1 双仓库分支精确对照表

| 仓库 | 分支名 | Commit SHA | 定位与核心行为 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| **Auriga** (`lose4578/Auriga`) | `feat/atom-delegate-rebased` | `0a55aaf` | YuHeng 原版 `dc22d90..87c97bf` 全部 16 个 commit 无损 rebase 到最新 `main`（`85909dd`），`auriga/runtime/policy/**` 与 `harness_87c97bf` **0-byte diff**（保留 `min_motions=2`、假 hold、旧 `GripperTracker`、`4R+3` 假时钟） | **仅用于严格复现历史 `atom_min2` / `atom_before` 基线数字** |
| **Auriga** (`lose4578/Auriga`) | **`feat/atom-v2-unified`** *(推荐)* | **`abbb13b`** | 在 `0a55aaf` 上叠了 4 个原子修复 commit（`c2e2c72`、`c1fcffa`、`db0f8e5`、`abbb13b`）：两阶段夹爪速度平台结算 + 物理确认、删假 hold、跨 IK 64 帧头视环形缓存 + `explicit_recent_v1`、`hello_ack` 能力 fail-fast、按次 `omit_global_task`、`replan_steps=16` + `monitor_every_chunks=2` | **推荐用来测试旧 ckpt 的真实上限**（剥离 Harness 硬 Bug），也是后续接 Atom v2 ckpt 的标准分支 |
| **StellarVLA-Atom** | `origin/refiner_train` | `f2228b0` | Wave-1 `atomref` 原始训练与老服务端（支持 `--refiner checkpoint`；**无 `omit_global_task`，无 `explicit_recent_v1`，无 `allow_overlap`**） | 仅用于严格复现 `ste-bj-4090-2` 历史服务端 |
| **StellarVLA-Atom** | `origin/pretrain_training` | `aafbf5a` | SZ `robodojo_sft`（`new_43k`）原始训练与老服务端（支持 `l1_overlap_frames`；**无 `omit_global_task`，无 `explicit_recent_v1`**） | 仅用于严格复现 `new_43k` 老服务端 |
| **StellarVLA-Atom** | **`feat/atom-v2-unified`** *(推荐)* | **`8e42357`** | **完全向后兼容加载 Wave-1 `atomref`（含 Refiner）与 SZ `robodojo_sft` 权重**；补齐 `omit_global_task`、`explicit_recent_v1`、`hello_ack` 能力与 `policy_meta` 广播、`replan_steps=16`、单臂 `left_described`/`right_described`、以及修复后的本地 `harness.py` | **推荐作为测试所有旧 ckpt 与 v2 ckpt 的统一服务端分支** |

### 3.2 推荐组合与启动注意事项

#### 组合 A（推荐）：测旧 Checkpoint 剥离 Harness Bug 后的真实能力
- **Auriga**：`git checkout feat/atom-v2-unified`（`abbb13b`）
- **StellarVLA-Atom 服务端**：`git checkout feat/atom-v2-unified`（`8e42357`）
- **关键启动参数核对**：
  - **测 Wave-1 `atomref`**：
    - 服务端务必开启 `--refiner checkpoint`（确认 `hello_ack.policy_meta.refiner_enabled == true`），`--replan-steps 16`（如需对比历史 24 步可单独做 `16 vs 24` 消融），建议设 `WALLX_POSE_FP64=1` 对齐评测 `protocol.py`。
    - Auriga 侧：`wall_oss.adapter = atom`、`replan_steps = 16`、`atom_l1_monitor_every_chunks = 2`、`atom_recent_mode = auto`（自动协商 `explicit_recent_v1`）；跨序/自定义子任务可放心启用 `atom_global_task = omit` 或单次 `omit_global_task=True`（服务端已真正生效）。
  - **测 SZ `robodojo_sft`（`new_43k`）**：
    - 服务端务必设 **`--refiner off`**（该权重无 Stage-2 Refiner），连续概率夹爪默认生效（不要随意加旧版 `--binarize-gripper`）。
    - Auriga 侧：**绝不能省略 `Sub Task`（L2）**（该 ckpt `drop_sub_task = 0.0`）；其余记忆与结算参数同上。

#### 组合 B（过渡兼容）：新版 Auriga (`feat/atom-v2-unified`) 连老服务端 (`origin/refiner_train` / `origin/pretrain_training`)
- 新版 `AtomSession`（`auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py:502-506, 673-674`）默认执行 **`hello_ack` 能力 fail-fast**——检测到老服务端缺少 `omit_global_task` 或 `explicit_recent_v1` 时会立刻抛 `policy_server_missing_capability:...` 拒绝静默降级。
- 如果因环境锁定暂时无法升级服务端，必须显式做三件事：
  1. 在 Auriga 配置打开 `wall_oss.atom_allow_legacy_server: true`（或 worker CLI 加 `--allow-legacy-server`）；
  2. 保持 `wall_oss.atom_recent_mode: auto`（或 `strict`，回退到老严格帧号模式，注意此时仍受老服务端 `now - 4k >= 0` 限制）；
  3. 保持 **`wall_oss.atom_global_task: send`**，不要传 `omit`（因为老服务端不会生效）。

#### 组合 C（仅复现历史）：严格复现 `ste-bj-4090-2` 10×5 原始基线
- **Auriga**：`git checkout feat/atom-delegate-rebased`（`0a55aaf`），配 `replan_steps=24`、`atom_l1_monitor_every_chunks=1`、`atom_l1_min_motions=2`（复现 `atom_min2`）或 `1`（复现 `atom_before`）、`atom_global_task=send`。
- **服务端**：`origin/refiner_train`（`f2228b0`）+ `--refiner checkpoint` + `--replan-steps 24`。

---

## 4. 如何改造 Harness 才能最大程度匹配“之前旧 ckpt”的训练逻辑？（设计方案）

> **说明**：本节严格区分 **Part A（已在 `feat/atom-v2-unified` 落地的通用修复）** 与 **Part B（若团队想专门为旧 ckpt 再做定向适配的设计方案，本任务仅提供方案、不改代码）**，最后在 **Part C** 划清“Harness 适配”与“v2 重训”的硬边界。

### Part A — 已落地、直接利好旧 ckpt 的通用 Harness 修复（`feat/atom-v2-unified`）

这 4 项修复消除的是纯工程 Bug，对**旧 ckpt 和未来 v2 ckpt 全部正向收益**：

1. **两阶段速度平台收敛 `GripperTracker` + 物理确认，彻底移除假 Hold**（`c2e2c72`）：
   - `auriga/runtime/policy/gripper_events.py:15-43, 200-311`：Phase 1 触发条件不变（close `<= 0.80` / open `>= 0.90` 持续 `PERSIST_ROWS=3`）；Phase 2 不再固定切 `row + 2`，而是继续执行直到**夹爪指令速度进入平台期**（`|g[t] - g[t-1]| <= 0.015` 连续 3 帧）或达到上限 `atom_l1_max_close_settle_rows=10` / `atom_l1_max_open_settle_rows=6`；若接近 chunk 末尾仍在闭合，则完整执行完当前 16 步块并在下一轮 replan 续接结算。
   - 执行后核对真实 `robot_state` 物理开度与爪速，未确认闭紧时禁止盲切到 `Place`（拦截 `organize_table l1/l2` 式的空抓/掉闹钟）。
   - 删除 `atom_l1_min_motions=2` 与合成 `"Keep still; Keep still."` 假 hold，并在准入层直接拒绝双臂 `Keep still`。
2. **跨 IK 连续头视环形缓存 + `explicit_recent_v1` 消灭断帧与模 4 归零**（`c1fcffa` + `StellarVLA-Atom:8e42357`）：
   - Auriga `Harness` 新增 64 帧 `HeadFrameRing`（RoboDojo `robot_worker.py` 同步记录 `_ik_head_ring`），在 IK 工具执行期间持续采集头视帧喂给 `AtomSession`，让中途调用首帧就能拿到真实的 `Recent view`（不再 `rec=0`）。
   - 配合服务端 `recent_mode="explicit"`，废除 `4R+3` 假时钟重编号，彻底根除 `slots = max(0, 3 - d)` 引发的模 4 `[M_j]` 归零，中途调用第 0 步即可携带完整 `capacity=10` 的 `[M_j]` 长期记忆。
3. **`hello_ack` 能力握手 Fail-Fast + 真正生效的 `omit_global_task`**（`c1fcffa` + `db0f8e5`）：
   - 服务端 `server.py` 广播 `capabilities: ["omit_global_task", "explicit_recent_v1"]` 与 `policy_meta`；客户端启动即验，杜绝静默失效。
   - 支持配置级 `atom_global_task="omit"` 与工具调用级单次 `omit_global_task: bool`，允许在跳序动作时精准剥离 L3。
4. **统一 `replan_steps=16` + `atom_l1_monitor_every_chunks=2`**（`db0f8e5`）：
   - 与 `walloss` 拉齐 16 步（`0.64 s`）闭环频率，把监护检查周期调至 `2 × 16 = 32` 步（`1.28 s`，匹配宏 L1 时长），消除 chunk 0 第 24 步的过敏接管。

---

### Part B — 专门压榨旧 ckpt 训练匹配度的 4 项 Harness 进阶设计方案（仅供旧 ckpt 兼容实验）

如果团队希望在不重训旧 ckpt 的前提下，让 Harness 在协议与调度层面**最大限度贴合旧 ckpt（`joint_atom_tasks=true`, `idle=0`, home-only `Keep still`）的训练分布**，可按以下 4 点设计（**建议全部挂在显式 `legacy_ckpt_compat` 开关下，切勿污染 v2 主路径**）：

#### 方案 1：真正发送 `atom_task_sequence`（把推理输入拉回旧 ckpt 78%–85% 的训练主分布）
- **服务端现成接口**：`StellarVLA-Atom` 的 `wall_x/serving/robodojo/atom_policy.py`（`feat/atom-v2-unified:172-197, 383-388`；`origin/pretrain_training:77-101, 229-237`；`origin/refiner_train:81-105, 197-198`）**原生就支持 `obs["atom_task_sequence"]`**！Wire 协议格式为 1-based 闭区间列表，且必须完整覆盖 `1..horizon`（32）：
  ```json
  {
    "atom_task_sequence": [
      {
        "left": "Keep still",
        "right": "Grasp the yellow mug on the table",
        "start_step": 1,
        "end_step": 16,
        "described": true
      },
      {
        "left": "Keep still",
        "right": "Place the yellow mug onto the mug tree hook",
        "start_step": 17,
        "end_step": 32,
        "described": true
      }
    ]
  }
  ```
- **客户端构造逻辑**：当规划器给出多步动作列表（如 `[M1: Grasp, M2: Place]`，而非假 hold）时，由 `AtomSession` 估算当前动作 `M1` 的剩余步数 `K`（可用动作类型经验中位时长 40f 减去本动作已执行步数 `elapsed`，并钳位到 `[4, 28]`；若 `elapsed` 已接近或预测夹爪开始下落则动态收紧 `K`）：
  - **对 Wave-1 `atomref`（`l1_overlap_frames=0`，`allow_overlap=False`）**：构造**严格首尾相接**的区间 `[1..K]` + `[K+1..32]`，服务端会渲染为旧 ckpt 最熟悉的：
    > `Atom Task: Execute in order: steps 1-K: Left arm: ...; right arm: .... Then steps (K+1)-32: Left arm: ...; right arm: ....`
  - **对 SZ `robodojo_sft`（`l1_overlap_frames=8`，`allow_overlap=True`）**：构造带 **8 步重叠窗口** 的区间，如 `[1..min(32, K+4)]` 与 `[max(1, K-3)..32]`（需满足服务端校验 `last_start <= next.start < prev_end`），服务端会渲染为该 ckpt 占比 **68.2%** 的主格式：
    > `Atom Task: Transition between instructions during overlapping steps: steps 1-20: ... steps 13-32: ...`
  - 若 `M1` 预估剩余步数 `>= 32` 且尚无切换意图，可退回单段 `atom_task`；若跨到了下一个 L2，可按同样规则传 2 元素 `sub_tasks=[L2_cur, L2_next]`。
- **配套风控**：因为 `K` 只是启发式估计，必须配合 `replan_steps=16` 每 16 步滚动重估 `K`，且仅对**真实物理后继动作**（如 `Grasp -> Place`、`Place -> Retreat`）拼接，**绝不**把假 `"Keep still"` 塞进第 2 段；若 `M1` 是精细抓取，建议把 `K` 偏保守估计（例如不小于 16–20）以免模型提前松爪或未抓稳就提前抬起。

#### 方案 2：单臂调用前的“闲置臂 Home 归位 / 持物禁止委派”前置守卫（绕开 98.9% 盲区）
既然旧 ckpt 在 `nat==0`（闲置臂在 home+张爪）时闲置臂漂移仅 **`0.6 mm`**，而在非 home 时暴涨至 **`140–190 mm`** 并松爪，Harness 可以在单臂调用准入层增加一个轻量级前置检查（读当前 `robot_state` 中闲置臂的 `ee_pos` 与 `gripper`）：
- **Case 1：闲置臂在 Home（`||pos - home|| <= 0.05 m`）且张爪（`g >= 0.85`）** → 直接放行调用旧 ckpt（命中训练 98.9% 分布）。
- **Case 2：闲置臂空爪但悬在工作区中（`||pos - home|| > 0.05 m` 且未持物）** → 在进入 `robot_policy_delegate` 前，由 Auriga 先插入一步极短的 IK **回安全 home + 张爪**动作，再把干净状态交给旧 ckpt。这一步开销极小，但可以把单臂调用的闲置臂失控率从 50%+ 压到接近 0%。
- **Case 3：闲置臂正握着物体悬在半空（无法归 home）** → **严禁以单臂 `"Keep still"` 模式委派给旧 ckpt**（必然被旧 ckpt 弹回并松爪掉物！）。路由策略应二选一：(a) 改用双臂协同 L1（两条臂都在执行真实语义动作）；或 (b) 拒绝委派，直接由 Auriga 自身 IK 完成这一步。

#### 方案 3：按 Checkpoint 特性差异化控制 L3 / L2 传入策略
- **Wave-1 `atomref`（`drop=(0.2, 0.2, 0.2)`，支持省略 L3）**：
  - 凡是**跳过演示默认顺序**的调用（如 `organize_table` 先处理 mouse 跳过 figurine）、或**自定义中间态**（如 *“把红螺丝竖直放在桌面空旷处”*），在连接 `feat/atom-v2-unified` 服务端的前提下，**强制打开单次 `omit_global_task=True`**，切断 L3 演示顺序对 L2+L1 的碾压；
  - 凡是**严格顺演示顺序**的多步/整任务调用，保持 `atom_global_task="send"` 以借力全局任务先验。
- **SZ `robodojo_sft`（`drop=(0.2, 0.0, 0.2)`，无 Refiner，BCE 屏蔽夹爪本体）**：
  - **强约束：任何调用都必须提供非空 `Sub Task`（L2）**，禁止 `L1_only` 或 `L3_only` 组合（训练分布为 0%）；
  - 可在跳序时打开 `omit_global_task=True`（它训练了 `drop_global_task=0.2`），但必须保留 `Sub Task` + `Atom Task`（`L2+L1` 组合在训练中占 16%）；
  - 因夹爪本体被置 `-1` 且无 Refiner，应避免让该 ckpt 处理极窄遮挡抓取或纯靠夹爪微调的动作，尽量在视角无遮挡处切入。

#### 方案 4：严格对齐宏 L1 词表与去掉 OOD 修饰语
- **动词与粒度对齐**：所有单臂/双臂 L1 严格使用训练高频宏原语——`Grasp <obj>`（含接近+下降+闭合）、`Place <obj> <loc>`（含抬起+搬运+放下+张开）、`Retreat`（**不用 `Retract`**）；不在条款内重复 `left arm` / `right arm` / `gripper`（服务端 `atom_text` 会自动加 `Left arm: ...; right arm: ....`）。
- **清理 OOD 约束后缀**：训练 `lang_l1.jsonl` 中不存在类似 `"leaving its handle free"`、`"by the torso"`、`"with the silver point"` 等细粒度几何约束，在网关提示词或规划器规范中应要求简洁指代物体颜色+类别+大致方位。
- **用真实 `Lift` 替代假 Hold**：如果确实希望 Atom 抓完后把物体抬离桌面再交回给 Auriga IK（如 `hang_mugs` / `fill_pen_holder`），在多步序列中显式写真实第 2 动作（如 `Lift the white mug clear of the table`，`ends_on=none`，限时 1 个 16 步块），而不要再使用假 `"Keep still"`。

---

### Part C — 明确边界：旧 ckpt 的训练硬天花板 vs Atom v2 重训分工（防架构债警告）

为了避免团队在 Harness 上过度打补丁却碰壁，下表明确划分**哪些问题靠 Harness 适配可以立刻见效，哪些问题必须靠 Atom v2 重训根治**：

| 问题类别 | Harness 适配（对旧 ckpt）能否缓解？ | 真实根治路径（`StellarVLA-Atom:feat/atom-v2-unified` v2 重训） |
| :--- | :--- | :--- |
| `GripperTracker` 半开截断 & 假 Hold 乱甩 | **完全解决**（`feat/atom-v2-unified` 已修） | 通用修复，直接沿用 |
| 跨 IK `rec=0` 与模 4 `[M_j]` 归零 | **完全解决**（`HeadFrameRing` + `explicit_recent_v1` 已修） | 通用修复 + 训练冷启动/满窗混合分布采样（`p_cold_start=0.08`, 50/50 FIFO/随机 `[M_j]`） |
| `omit_global_task` 静默失效 & 24 步过敏接管 | **完全解决**（`hello_ack` 握手 + `replan_steps=16` 已修） | 通用修复，直接沿用 |
| 多段序列格式错配（10.4%–17.8% 单段） | **部分缓解**（可靠方案 1 构造 `atom_task_sequence`，但步数 `K` 估计永远有误差） | **彻底根治**：`joint_atom_tasks: false`, `l1_overlap_frames: 0`，单段静态 `Atom Task:` 训练占比拉到 **100%**，未来 L2 泄露降至 **0%**，`mask_actions_after_l2: true` |
| 非 Home **持物**单臂 / 双臂 `"Keep still"` | **无法在旧 ckpt 上根治**（方案 2 只能靠“先回 home”或“拒绝委派”绕开，无法让旧 ckpt 真的原位持物静止） | **彻底根治**：分层反事实 `idle_command`（`both_moving` 上 `single_arm_prob=0.30` 冻结单臂持物非 home + `both_arms_prob=0.06`）+ `nonhome_idle_boost=3.0` + 必须未屏蔽夹爪本体（MSE + `pin_gripper_unit_range`） |
| 35-task 坐标过拟合 / L3 视觉先验碾压物体指代 | **有限缓解**（`omit_global_task=True` 可减轻 L3 文本偏置，但视觉/场景记忆仍会把笔/杯/螺母抓错） | **彻底根治**：恢复三层 dropout `(0.30, 0.30, 0.25)` + 启用 `state_noise`（5mm / 1.15° / 0.02）+ `ObsAug` + `atom_sqrt` 采样（消除 `565×` 帧权偏斜）+ Stage-2 Refiner |
| SZ `robodojo_sft` 夹爪本体盲区 & 无 Refiner 抖动 | **无法靠 Harness 解决** | **彻底根治**：v2 统一采用 Option B'（`x_pred` + 连续 MSE 夹爪 + 未屏蔽夹爪本体 + Stage-2 Refiner） |

> **工程纪律提醒（避免架构债）**：
> - **Part A**（两阶段夹爪结算、连续头视缓存、`explicit_recent_v1`、`hello_ack` 握手、`replan_steps=16`、按次 `omit_global_task`）属于**永久架构升级**，已在 `feat/atom-v2-unified` 落地并有 170 项单测护航；
> - **Part B 中的方案 1（手搓 `atom_task_sequence` 步数猜测）与方案 2（调用前强行先把闲置臂退回 home）** 属于**纯针对旧 ckpt 训练缺陷的兼容层**。如果短期要做旧 ckpt 摸底实验，请务必将它们隔离在显式开关（如 `legacy_ckpt_compat`）后面，**不要**固化为 Auriga 默认行为，待 Atom v2 权重上线并通过 v4 Probes A/B/C（非 home 单臂静止 `<15 mm`、双臂 hold `<15 mm`、跳序 L2+L1 覆写）后直接关闭下线。
