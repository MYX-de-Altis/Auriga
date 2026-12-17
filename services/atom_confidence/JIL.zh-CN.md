# JiL 风格的无 KV 标量 Judge 训练

入口为 [train_jil.py](train_jil.py)。`--mode mc` 调用 [train.py](train.py) 的 `mc_epoch`，
保留深圳训练的多卡分片、批量 Atom 重放、验证和断点恢复。其余模式沿用 JiL 的训练循环。
只读冻结清单、原始记录、Atom 配置和专家权重。无需采集、仿真、规划器或判分 API。

## 输入与监督

- `--data` 指向 MC 输出目录的只读挂载。其中必须有同一批次的 `manifest.json`、
  `manifest.jsonl` 和 `frozen_expert.pt`。不依赖正在变化的 MC 训练进度、优化器或监控文件。
- 清单每行表示一个已完整判分的纯 Atom L2。沿用 `gate.py freeze` 的约定，紧凑清单
  可能省略 `terminal`，每行最后一个决策即该 L2 终点。必须保留原始 SHA、训练和验证拆分。
  不可用截断片段伪装完整 L2。若提供 `terminal`，必须和行尾位置一致。
- [读取器](jil_data.py) 按 `episode_id + subtask_id` 划定轨迹，要求局内决策索引在该段连续，
  仅取 `raw_record` 的 `atom-l2-request-v2`。读取 L2 提示、三路图像、本体、记忆、预算、
  RNG 和末步去噪前的 latent。核对策略、权重 SHA 和固定为 0 的模型、采样及仿真 seed。
  通过 `AtomKVForward` 重放冻结 Atom，临时 KV 只在内存中使用。
- 使用 100k 无 refiner、8 个 full-attention 层、归一化候选动作形状 `[32,26]`、最多执行
  16 个控制步的配置。保持 `MCJudge` 的共享 token、LoRA rank 16、alpha 32 和标量头。
  每个 chunk 输出一个 L2 成功概率。`cross` 表示跨折监督，网络结构仍为 `mc`。

## 训练模式与 EMA 开关

| 参数 | 默认过程 | 优化目标 |
| --- | --- | --- |
| `--mode mc` | 原 MC 5 轮，默认关闭 EMA | 每个 chunk 只使用本条 L2 的真实成败，跳过 TD 窗口和跨折打标 |
| `--mode ema` | 兼容旧命令，沿用 JiL 的 MC 对照循环，默认开启 EMA | 每个 chunk 使用所在 L2 的真实成败 |
| `--mode self` | 1 轮 MC，再做 3 轮 Self-TD | 当前训练模型的 EMA 生成时序软标签 |
| `--mode cross` | 两个独立 Teacher 各做 1 轮 MC 和 3 轮 Self-TD，再用全部跨折软标签从头训练统一 Judge 4 轮 | 每条训练轨迹只接受另一折最终 EMA 的打分 |

| 目标 | 加到统一入口的参数 |
| --- | --- |
| 纯 MC，无额外权重 | `--mode mc --epochs 5` |
| 原 MC 加 EMA 并配对验证 | `--mode mc --epochs 5 --use-ema --ema-decay 0.99` |
| Self-TD 关闭 EMA | `--mode self --no-ema` |
| 双折 TD，保留原有 EMA 配置 | `--mode cross --ema 0.99 --mc-epochs 1 --td-epochs 3 --final-epochs 4` |

所有模式都支持 `--use-ema` 和 `--no-ema`，也可显式传 `--use-ema true` 或 `--use-ema false`。
除 `mc` 以外的模式默认开启。`--ema` 与 `--ema-decay` 均只设置衰减率，设为 0 时仍会维护一份同步副本。
关闭后不分配 EMA 副本、不更新 EMA、不额外验证或保存 EMA。Self-TD 会在更新前用在线权重
以 eval、无梯度方式计算目标。跨折打分使用另一折结束时冻结的在线权重，仍保持场景隔离。

[TD 计算](jil_td.py) 使用 γ=1 和默认 λ=0.8。完整 L2 末项为真实成败 Y，其余项按
`G[t] = (1-λ) q_teacher[t+1] + λ G[t+1]` 倒推。Self-TD 将同一 L2 分成最多 8 个
训练 chunk 的连续窗口并打乱窗口顺序。窗口或全局 batch 提前截断时，读取紧邻的下一个
chunk 作为 bootstrap，窗口最后一项的目标为该预测值。这个额外读取不重复计入损失。
完整轨迹下 λ=1 等价于 MC，截断窗口仍有边界预测，纯 MC 对照应选 `--mode mc`。

所有模式对有效 chunk 求平均 BCEWithLogits。开启 EMA 时，默认在每次全局 AdamW 更新后执行
`θ_ema ← 0.99 θ_ema + 0.01 θ_online`。Teacher 不参与反向传播。
多卡按全局 batch 分配 chunk，只同步标量预测和梯度，尾批按实际训练样本数归一。
在线头与 EMA 在同一个验证 chunk 上共用一次 Atom 重放。

Cross-fitting 仅对 train 按 `layout_sha256` 分组，按 chunk 数尽量平衡两折。
同一布局的重复局、同一局的全部 L2 留在同一折。Teacher 独立初始化，各自只在一折训练，
不按验证集选择 Teacher。冻结后对另一折的完整 L2 生成一次软标签，按训练清单顺序存入
`oof.pt`，绑定清单、折分及两份 Teacher 快照。最终学生可逐 chunk 打乱，验证集始终留出。

## 配置与运行边界

在已有 Shenzhen Atom 运行容器内使用单节点 torchrun。需要相同的 Atom sampler hooks、
`WALLX_POSE_FP64=1`、模型资产和 Python 环境。不要覆盖原作业的工作目录、挂载或 PYTHONPATH。
建议新作业使用以下挂载。这里只说明接线，不含调度、部署和自动启动脚本。

| 容器内位置 | 对应来源与权限 |
| --- | --- |
| `/jil/services` | 本分支的 `services/`，只读，置于 PYTHONPATH 最前 |
| `/baseline` | `/project/xr/myx/MODELS/confidence/mc_scalar_sol62_100k_20261217_r1`，只读 |
| `/work` | 原 MC 代码目录 `~/judge-100k/mc_scalar_sol62_100k_20261217_r1`，只读，保留 atom.json 所需的相对路径 |
| 原始绝对路径 | `/oss/stellaredge-sz/myx/DATA/confidence/judge_sol62_atom100k_3400_20261217_r1`、Atom 源码及 `/project/xr/myx/atom-100k`，只读 |
| `/jil-runs` | 新建的独立模型输出父目录，读写。每个实验单独选择尚不存在的子目录 |
| `/scratch` | 可选独占节点临时盘，存原始请求缓存和运行库缓存 |

检查参数可用 `python -m atom_confidence.train_jil --help`。以下为后续手动启动的容器内示例，
要求 `A` 指向带钩子的 Atom 源码，`N` 等于分配的可见 GPU 数。三种模式分别使用不同输出。
只有在准备好运行时才执行。

```bash
export PYTHONPATH="/jil/services:${A:?}" WALLX_POSE_FP64=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
MODE=cross
/opt/atom-run-venv/bin/python -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node="${N:?}" --module atom_confidence.train_jil \
  --mode "$MODE" --atom-config /work/atom.json --data /baseline \
  --out "/jil-runs/sol62-${MODE}-r1" --scratch /scratch
```

- 保留当前 MC 的可比参数。默认全局 `--batch-size 32`、峰值 `--lr 0.001`、
  `--weight-decay 0`、`--seed 0`。沿用 MC 的 50 步 warmup 和余弦衰减。
  每个 Teacher 和最终学生各自启动独立学习率计划。这些参数与论文中的批大小和学习率有区别。
- 本批清洗数据使用 `--schedule robocasa --atom-batch-size 32`。RoboCasa 模式使用 AdamW
  的 `betas=(0.9,0.99)`，梯度范数裁剪 1。对从零计数的阶段内步数 s、总步数 S，
  学习率为 `lr * min(1,(s+1)/50) * (0.95*(1+cos(π*s/S))/2+0.05)`。
  默认 `--schedule scalar` 保留原 MC 的学习率计划和 AdamW 默认动量。
- `--atom-batch-size` 是每张卡单次 Atom 前向的请求上限，默认 1，可设为 1–32。
  [批量重放](jil_batch.py) 逐条还原提示和图像，左填充并在捕获后移除填充。批量大于 1 时
  在首个优化步之前先用训练样本与标量重放比较，记录动作、时间条件、KV 和预测误差。
  显存分配失败时拆分同一批请求重试。实际批量分布见 `atom_batches_rank0`。
  冻结 Atom 可跨优化步预取，EMA 打分始终使用当前优化步的权重。八卡各预取 32 条时，
  普通 MC 满批仍为每卡 4 条、全局 32 条，计入 8 次参数更新。TD 另有不计入损失的边界读取。
- `--mode mc` 的总轮数由 `--epochs` 或 `--mc-epochs` 设置，默认 5。
  `--ema-epochs 5` 仅控制旧版 `--mode ema` 对照。TD 模式的预热和训练轮次由
  `--mc-epochs 1 --td-epochs 3 --final-epochs 4` 控制。`--lam 0.8` 和 `--window 8` 为默认 TD 参数。
- 仅独立 Self-TD 允许 `--init-mc /baseline/epoch_1.pt` 替代 MC 预热。应选择已经固定、
  与本清单和冻结专家一致的原始标量 MC 快照，也可以用 `--mode mc` 导出的 `final/best-online.pt`。
  优化器重新初始化，开启 EMA 时从该快照复制初值。
  全量 MC 权重禁止用于跨折 Teacher。
- 默认每 100 步及阶段边界保存 `resume.pt`，用 `--save-every` 调整。
  原参数追加 `--resume` 只允许恢复匹配的未完成 JiL 目录。保持代码、输入、GPU 数和参数一致。
  保留各阶段的在线权重、可选 EMA、优化器状态、迭代位置及已生成的跨折标签。
  EMA 开关属于运行配置，切换时使用新实验目录。升级前的实验继续使用原部署代码恢复。
  同一父目录下的文件锁防止多个作业同时写同一实验。

## 输出和比较

`jil-run.json` 保存配置、来源摘要及折分。`progress.json` 标明当前阶段和优化步数。
跨折实验的 `fold-0/`、`fold-1/` 各有冻结的 `latest-ema.pt`，关闭 EMA 时改用
`latest-online.pt`。部署使用 `final/` 的结果。关闭 EMA 时以下输出只含 `online`。

- `loss.jsonl` 记录训练 BCE、真实标签均值、优化目标均值、预测均值、学习率和梯度范数。
- `validation-<step>.json` 同时给出 `online` 与 `ema`。默认每 1000 步和每轮末验证，
  可用 `--validate-every` 调整。均使用真实成败。比较同一步的 BCE、Brier、10 桶 ECE、
  0.5 阈值准确率和召回率，并报告任一 chunk 低于 0.3 即判失败的 L2 准确率。
  `nonoverlapping_layouts` 仅含训练中未见的布局。原拆分存在布局重叠时优先关注这组数字。
- `latest-online.pt`、`latest-ema.pt` 及各轮快照可按相同步数配对比较。
  `best-online.pt`、`best-ema.pt` 各自按全量验证集的 chunk 准确率选择，步数可能不同。
  均可用现有 `load_judge(..., judge_model="mc")` 和原冻结专家加载。
- `COMPLETE.json` 在所有启用的最佳快照都可由当前加载器读回后生成。这里不自动推送 OSS、
  注册监控或覆盖 MC 文件。

CPU 测试见 [test_jil.py](test_jil.py)。在仓库根目录、Auriga 环境里执行
`python -m unittest discover -s services/atom_confidence -t services`。测试使用合成的
单层 Atom 和逻辑分片，真实多 GPU、NCCL、原生产权重和 OSS 挂载仍需单独验证。
