# Atom 的 L2 Monte Carlo Judge

每个 Atom 决策点生成一个 `q_l2`。它估计在当前剩余步数内，执行这次候选动作块约定的前缀、随后持续使用同一 Atom 策略，完成当前 L2 子任务的概率。该数值只对训练数据所用的 checkpoint、指令与记忆格式、Refiner、动作后处理、执行前缀和任务时限有解释力。

## Review 路径

| 入口 | 核对内容 |
| --- | --- |
| [judge.py](judge.py) | 一个可学习向量 `j0`，每个 full-attention 动作层的 token 专用 LoRA、成功读出头。优化器只持有 Judge 参数。 |
| [wallx.py](wallx.py) 与 [Atom v2 采集安装器](install_atom_hooks.py) | 从已加载的动作专家导出冻结权重，从同一次推理取得最后一次动作计算的可见 KV、时间条件、最终归一化动作块。 |
| [train.py](train.py) | 将纯 Atom 本次 L2 执行的正式成败用作每个已执行决策的 MC 标签，用 `BCEWithLogits` 优化一个 logit。 |
| [客户端](../../auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py) 与 [委托循环](../../auriga/runtime/policy/delegation.py) | 传递正式剩余 native steps 和概率，低于阈值时结束当前委托并将控制权交回 Auriga。 |

### 模型输入和输出

- 上下文来自 Atom 本身收到的当前 L2 原文、相机、本体与因果记忆。Judge 读取它们和当前候选动作在冻结动作专家中产生的 KV。每层输入形状为 `[KV heads, 有效 token 数, head_dim]`，键已经过原生 RoPE，padding 在记录时去除。
- `j0` 在各个 full-attention 层读取 KV 与自身的 KV。用原动作专家的 Q/K/V/O 和门控 MLP 权重，加上专属 LoRA 增量。冻结网络的动作 token 看不到 `j0`。读出头同时接收最终归一化动作 `[horizon, action_dim]` 和 `log1p(剩余 native steps)`。
- 每个输入对应一个 logit。服务端做一次 sigmoid，返回浮点 `q_l2`。训练集和验证集按任务实例分组，验证输出 decision BCE、Brier 和按 L2 实例等权的 10-bin ECE。最优 checkpoint 按验证 BCE 选择。

### 当前支持的模型路径

当前适配对应 Atom v2 的单观测 Qwen3.5 flow 策略，已对照团队的 `feat/atom-v2-unified` 分支。采集覆盖 cached prefill、postfix 和普通 uncached flow。最终归一化候选在可选夹爪解码及 Refiner 完成后取得。带 RTC 前缀固定的决策会报错。旧的公开 Wall-X cached sampler 继续使用单独的 `wallx-cached-sampler.patch`。

## 在 Atom 环境导出与记录

将 Auriga 的 `services` 加入 Atom 进程的 `PYTHONPATH`。在加载模型前执行以下命令。第一条校验本地源码，第二条将采集调用安装到这份 checkout。两条命令都核对采样器和 attention 文件的版本。

```sh
python -m atom_confidence.install_atom_hooks /path/to/Atom
python -m atom_confidence.install_atom_hooks /path/to/Atom --apply
```

`policy` 是已加载 checkpoint 的单观测 Atom RoboDojo policy。每个固定策略及执行协议只导出一次权重。数据采集和评分在服务原有的锁与推理线程内运行。`infer_policy` 依次调用原生的 `update_obs` 和 `get_action`，保留服务的动作与记忆回包。

```python
import torch
from atom_confidence.wallx import capture_decision, export_policy_expert, infer_policy, write_decision

expert = export_policy_expert(policy, policy_id=policy_id)
torch.save(expert, frozen_expert_path)
observation = dict(observation, instruction=subtask, sub_tasks=[subtask], omit_global_task=True)
with capture_decision(expert, remaining_steps, observation) as capture:
    response = infer_policy(policy, observation)
write_decision(decision_path, capture, episode_id=episode_id, subtask_id=subtask_id, index=decision_index)
```

只在一次 L2 执行有正式结果后将其列入训练清单。每行一个 L2 实例；决策索引在父 episode 内唯一，按本次 L2 的执行顺序列出，路径相对于清单。`case_id` 对同一 task、variant、layout、seed 的重复尝试使用同一个值。验证日志列出成功 L2 实例数，可以核对两类结果的覆盖。截断后结局未知、发生人工或 Auriga 接管、候选未获执行的记录不能提供该 MC 标签。缓存包含每层 KV，磁盘配额应先按一条真实 episode 的实际大小估算。

```json
{"episode_id":"example-01","case_id":"taskA/variant0/layout2/seed17","split":"train","policy_id":"your-frozen-policy-protocol-id","controller":"atom_only","subtask_id":"s1","subtask":"Place the red apple in the basket.","scored_subtask":true,"subtask_success":true,"decisions":[{"index":0,"record":"example-01/0.pt"},{"index":1,"record":"example-01/1.pt"}]}
```

## 训练与推理

模型环境中从 Auriga 仓库根目录运行，`--out` 指向新的运行目录。

```sh
export PYTHONPATH="$PWD/services${PYTHONPATH:+:$PYTHONPATH}"
python -m atom_confidence.train --manifest /data/episodes.jsonl --expert-file /data/frozen.pt \
    --out /runs/atom-mc-001 --device cuda --rank 16 --alpha 32 --batch-size 8 --epochs 5
```

旧 L3 Judge 权重与旧决策缓存不兼容；需要在 L2 prompt 下采集候选，并用本次 L2 的成败训练。训练只产出 Judge 权重 `best.pt` 及其配置与验证指标。服务启动时加载 Judge 和同一策略的冻结导出。在服务器已有的**单观测推理处理函数**中，将原 `atom_infer(observation)` 调用替换为下例最后一行，保留原有锁、动作转换和回包，并透传 `q_l2`。该调用须包住实际执行模型 forward 的线程。

```python
from atom_confidence.judge import load_expert, load_judge
from functools import partial
from atom_confidence.wallx import infer_policy, infer_with_judge

expert = load_expert(frozen_expert_path, "cuda", expected_policy_id=active_policy_id)
judge = load_judge(best_checkpoint_path, expert, "cuda")
response = infer_with_judge(partial(infer_policy, policy), observation, judge, expert)
```

Auriga 的 `wall_oss.adapter` 设为 `atom`。`wall_oss.atom_mc_min_probability` 默认为 `null`。设为 `0` 可以记录评分；部署接管时填入用独立验证数据选出的阈值。评分请求使用 `atom_l2_mc_v1` 和已知整局剩余步数。客户端从委托或明确的 Sub Task 取得当前 L2，把原文写入 `instruction` 和单元素 `sub_tasks`，设置 `omit_global_task=true`。只有 L3、或同时下发 L1 动作时，评分请求报错。采集和部署使用相同的 L2 提示协议及对应 policy_id。有效 `q_l2` 大于等于阈值时继续原执行流程，低于阈值时返回 `atom_low_confidence`，该候选执行 0 行。启用后遇到缺分、非法概率或预算未知会返回 `policy_error`。这里接入的是 Auriga 现有委托循环；跨委托的恢复策略由现有 actor 决定。

## 回归验证

```sh
PYTHONPATH=services python -m unittest -v atom_confidence.test_mc atom_confidence.test_diagram
mamba run -n Auriga python -m unittest discover -s tests -p 'test_atom_delegate.py'
# 下面使用安装了 msgpack、msgpack-numpy 和 websockets 的 policy-client 解释器。
python -m unittest discover -s tests -p 'test_atom_client.py'
```

评分会在 sigmoid 前拒绝非有限 logit。合成 fixture 覆盖这一检查、梯度、MC 标签、checkpoint 和读分协议。正式启用前，用团队 checkpoint 在同一观测、记忆和随机种子上逐项比较有无采集时的实际动作，再对比在线分数与落盘重放分数。真实校准和接管收益取决于独立的纯 Atom 与混合系统评测。
