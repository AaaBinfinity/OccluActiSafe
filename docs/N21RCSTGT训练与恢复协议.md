# N21 RC-STGT 的训练、恢复与验证

RC-STGT 使用 TFD 已知历史预测下一段标注轨迹。对项目样本，每段历史和未来各 50 个点，间隔 0.1 s。监督对象和排列沿用 N07/N20，训练集 26,413 个目标，模型验证集 11,808 个目标。可用的车端与路侧历史通过各自掩码输入模型。目标槽 0 的预测回加 N04 的目标历史末位置后再统一评分。数据的坐标质量、来源配对和可用时刻限制应与误差一同解释。

## 预登记的训练配方

seed 17、29、43 各运行 3 轮。每轮逻辑 batch 64、413 次更新，最后一批 45 个目标。每种子共 1,239 次优化更新、79,239 次训练目标曝光。每轮完整验证，以 model_val minADE 最小选择 best，出现相同分数时保留先完成的轮次。

| 项目 | N21 配置 |
| --- | --- |
| 网络 | 隐藏维度 128，8 个注意力头，2 层时间编码，2 层空间交互，1 层地图交互，前馈维度 256，6 个模式，dropout 0.1 |
| 优化器 | AdamW，目标学习率 0.0003，权重衰减 0.01，梯度裁剪 1.0，FP32 |
| 损失 | 当前目标的赢家模式 SmoothL1（米制）加模式交叉熵，权重均为 1 |
| 资源 | 单种子 7,200 s、20,000 更新、GPU 分配器 12,288 MiB、主进程工作集 8,192 MiB，数据加载 worker 0 |
| 物理批次 | 初始物理与逻辑批量均为 64。物理分块按真实目标数加权，所有分块反传后执行一次梯度裁剪和参数更新 |

技术路线 21.6 的学习率先用五轮从目标值的 0.1 倍线性升至 0.0003，随后按名义 80 轮日程做余弦衰减至 0.000001。第 1 步为 0.00003，第 2,065 步达到峰值；前三轮的第 (s) 步为 `0.00003 + 0.00027 × (s−1)/2064`。本次按公平比较的三轮上限封存，所有实际更新处于线性预热期。N20 使用恒定学习率，其目标、曝光和资源预算与 N21 一致，比较时须同时注明调度、架构与信息输入的差异。早停耐心 10 轮，在本次预算中不会触发。

## 运行与回执

在项目 Python 3.11 环境直接运行 `scripts/train_n21_rc_stgt.py`，IDE 默认执行真实输入与 CUDA 前向预检。任务开关及路径位于 `configs/experiments/tfd_rc_stgt.yaml`，终端也可选择。

```powershell
.\.venv\Scripts\python.exe -B scripts/train_n21_rc_stgt.py
.\.venv\Scripts\python.exe -B scripts/train_n21_rc_stgt.py --action train
.\.venv\Scripts\python.exe -B scripts/train_n21_rc_stgt.py --action train --seed 17 --pause-after-step 200
.\.venv\Scripts\python.exe -B scripts/train_n21_rc_stgt.py --action resume --seed 17 --resume 'H:\原任务\seed_17\latest.pt'
```

结果写到移动硬盘 `artifacts/节点资料/N21_可靠性时空图预测/02_运行产物` 的独立 run。数据集绝对根可由 `OCCLUACTISAFE_DATASET_ROOT` 覆盖。训练校验 N21 图输入及继承的 N20 目标/标签资产哈希，实际训练与预检均使用项目 CUDA 进程锁。

每步记录进入该批的目标索引、目标数、损失分项、minADE、梯度、实际学习率、耗时和内存/显存。每轮另行记录验证指标。`中文图集` 保存原值的 8 份 PNG/SVG 训练与验证图及来源哈希。`best.pt` 保存最佳原生 RCSTGT 的模型参数，`latest.pt` 同时保存末步优化器、全部 RNG、下一批次、调度步号、下一次学习率和逐步日志前缀指纹。受控暂停会先完整写入该步，再退出。续训在新 run 核验并继承旧前缀，记录墙钟和实际曝光；尚未核算的异常尾部保留原样。

最佳检查点重载后，对首批前 8 个目标的全部轨迹及 logits 逐字节复核，然后保存 `validation_predictions.npz` 与 `per_agent_metrics.csv`。完整验证集按 N05 同一口径计算 ADE、FDE、minADE、minFDE、2 m MissRate 和有效分母。三种子实测、运行版本与限制见[项目节点计划](项目节点实施与验收计划.md)。
