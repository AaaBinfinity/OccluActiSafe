# N20 官方 HiVT 三种子训练与评测

本实验在 TFD 合法的历史标注轨迹上比较预测模型。每个监督对象使用 50 个历史点预测未来 50 个点，间隔 0.1 s，输出 6 条轨迹。用于横向比较的单位是同一物理通行样本中的目标。TFD 标注坐标的一致性限制沿用 N04。视频定位、实际车辆控制及碰撞结果需分别引用其所在节点的证据。

## 本机运行

在本机 Python 3.11 项目环境中打开 `scripts/train_n20_hivt.py` 可直接运行。IDE 默认执行配置 `configs/experiments/tfd_hivt.yaml` 的 `action: check`。预检核验作者源码、缓存清单和资产 SHA，再取第一个真实 model_val 目标做一次 GPU 前向并保存结果。可在配置内把 action 设置为 train；终端的等效命令如下。

```powershell
.\.venv\Scripts\python.exe -B scripts/train_n20_hivt.py
.\.venv\Scripts\python.exe -B scripts/train_n20_hivt.py --action train
.\.venv\Scripts\python.exe -B scripts/train_n20_hivt.py --action train --seed 17 --pause-after-step 200
.\.venv\Scripts\python.exe -B scripts/train_n20_hivt.py --action resume --seed 17 --resume 'H:\实际任务目录\seed_17\latest.pt'
```

训练命令分别用于完整三种子队列、受控暂停和续训。每次执行创建唯一 `n20_hivt_<操作>_<UUID>`，原有目录继续留作复核。默认输出根目录为 `H:/OccluActiSafeDataset/artifacts/节点资料/N20_官方HiVT基线/02_运行产物`。换盘后通过 `OCCLUACTISAFE_DATASET_ROOT` 或配置指定数据集绝对根目录；作者源码位置由适配器的 `N20_HIVT_ROOT` 管理。GPU 复用 N17/18 的同一把进程锁。

## 模型、数据与预算

清华作者的 DAIR-V2X-Seq 官方 TFD HiVT 插件固定提交为 `8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c`。项目适配器输出相对目标最后历史位置的米制轨迹。训练器先取历史图并前向，随后才从独立标签接口取未来进行作者版 Laplace 回归及软目标分类损失计算。验证在加回该目标的 N04 锚点之后调用 N05 的 `score_target`。每个目标等权，ADE/FDE 取最高 logit 模态，minADE/minFDE 分别取 6 个模态的最小值，2 m MissRate 以最佳终点误差计算。

训练与 N07 采用同一批 26,413 个目标、11,808 个 model_val 目标、相同种子和每轮样本排列。每种子 3 轮，逻辑 batch 64，每轮 413 个更新，合计 1,239 次更新、79,239 次监督目标曝光。三个 seed 按 17、29、43 独立初始化。AdamW 学习率 0.0003、权重衰减 0.01、梯度裁剪 1.0，使用 FP32。作者编解码器使用嵌入维度 64、dropout 0.1。每轮完整验证，以 model_val minADE 严格下降选 best，平分沿用最早一轮。

N06 的单种子资源上限由 `configs/runtime/n06.yaml` 读取。耗时 7,200 s、最多 20,000 次更新、最多 60 轮、GPU 分配器 12,288 MiB、主进程工作集 8,192 MiB，数据加载 worker 为 0。正式三轮也受上述约束，训练和验证均检查预算。数据 preparation、源与输入校验按整组记录，单 seed 的计时包含建模、优化、逐轮验证、best 重载导出和最终制图。实现仅以 CUDA 设备进入正式训练。

## 结果和恢复

运行根目录的 `manifest.json` 记录实际源码/配置版本、作者代码与依赖、设备、输入缓存及清单哈希；`status.json` 记录真实终态；`evidence_index.json` 对已落盘文件逐件计算 SHA-256。每个 `seed_<种子>` 保存以下原值。

| 文件 | 内容 |
| --- | --- |
| `step_metrics.csv` | 每次真实参数更新的监督目标数及索引、总损失、回归/分类损失、训练 minADE、裁剪前梯度、学习率、同步耗时、GPU 分配/预留及主进程工作集 |
| `epoch_metrics.csv` | 每轮完整 model_val 的有效/缺失分母、ADE/FDE、minADE/minFDE、MissRate、累计步数和当轮训练损失 |
| `best.pt`、`latest.pt` | 按验证选择的最佳轮和最后一致训练状态。另以 best 内容哈希保留不可变权重引用；支持硬链接的卷不复制其数据块 |
| `validation_predictions.npz`、`per_agent_metrics.csv` | best 独立重载后的 `predictions[B,6,50,2]`（N04 局部轴绝对位置，m）和 `logits[B,6]`，逐目标 source_file/group_id/track_id/category 依 N07 原序 |
| `中文图集/` | 逐步损失与训练误差、逐步梯度与资源、逐轮完整验证，各存 PNG/SVG，并记录原始 CSV 与每幅图 SHA |
| `result.json` 或 `failure.json` | 完成、受控暂停或停止原因、实际预算与校验依据 |

首步前、每 200 个已完成更新、每轮及受控暂停均发布一致检查点，写临时文件后在同一目录原子替换。检查点含模型、优化器、Python/NumPy/PyTorch/CUDA 随机状态、下一批次、历史最佳、累计耗时和逐步日志前缀哈希。恢复会验证同种子、数据、模型、训练配置、源和环境，从旧日志复制已核实的前缀到新 run。批次边界发生错误时尝试保全最后完整更新。若进程在一次更新中退出或缺少可信运行回执，未确认的图像或目标曝光不能混入原三轮结果，旧权重与所有日志保留，用于单列核算恢复预算。

实际运行版本、耗时、指标、失败与独立复评分数以同一项目节点计划 N20 实际结果为准。

每次验证同时保留首批前八个目标的身份、六模态全轨迹和 logits 字节摘要。最终 best 重载再算同一批时，两类摘要都须精确吻合，完整验证 minADE 也须复现。此核对复用已执行的验证前向。

当批次没有同时具备合法历史和未来标签的监督点，训练器跳过本次参数更新，留存该批索引及有效点数。正式 N20 的冻结清单只含完整监督，遇到这种情形会按分母异常停止。
