# N20 官方 HiVT 来源与样例复核

项目正式训练使用清华 DAIR-V2X-Seq 的 HiVT 适配。代码固定在提交 `8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c`。运行环境保留完整模型的局部车辆与车道编码、时间注意力、全局交互、六模式解码及官方 Laplace 和软目标交叉熵损失。项目适配器在同一场景内建立图，只对 N07 指定目标监督。方向取最后两个可用历史点，静止时采用零方向。项目缓存额外限制 8 个邻车和 32 段车道，显式处理缺失。输出先逆转目标方向，再由训练与评分入口加回场景目标锚点。模型源码保留 Zikang Zhou 的 Apache-2.0 声明，清华数据读取文件另保留作者原始声明。[清华固定源码](https://github.com/AIR-THU/DAIR-V2X-Seq/tree/8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c/projects/HiVT_plugin)

原生复核另用 HiVT 作者发布的 Argoverse 版 `6876656ce7671982ebdc29113aaaa028c2931518`。作者仓库附 Apache License 2.0。本机使用官方 HiVT-64 的 epoch 63、step 411903 权重，SHA-256 为 `626c5442a9f6388b959d7618e03c3dc979a9ef9674e35cec5322d83e33e2a350`。两个版本均按原文件保留源码，独立兼容副本对三个旧 torchmetrics 构造调用移除过期参数，给时间编码层补上现代 PyTorch 的 `is_causal` 形参，保留原注意力掩码。其中 `torch=2.11.0+cu128`、`torch-geometric=2.7.0`、`pytorch-lightning=2.5.5`、`torchmetrics=1.8.2`。每个来源与兼容文件均有文件级哈希。[原作者固定源码与许可](https://github.com/ZikangZhou/HiVT/tree/6876656ce7671982ebdc29113aaaa028c2931518) · [HiVT 原论文](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.html)

## 样例结果

| 数据与权重 | 实际输入和断言 | H 盘 N20 的 `04_开发与复核` 子目录 |
| --- | --- | --- |
| 清华发布的 TFD-Example，固定初始化权重 | `10000.csv` 与训练原件 SHA 相同。轨迹 `100019`，50 步历史接 50 步未来，100 点世界坐标最大绝对误差 0.000000751 m。28 个地图 SHA 核验，独立还原车道 `23180192_1_-1` 的第 4 段，9 个参与者、288 条车道边 | `n20_tfd_examples_683ef8d6d5e44dd4a73a88a713bcec24` |
| 项目独立模型验证组，固定初始化权重 | `10026.csv` 的轨迹 `100001`，50+50 步，7 个参与者、198 条车道边。两次项目样例的 6 模式解码与直接上游前向最大差均为 0 m | 同上 |
| Argoverse 1.1 官方小样例，作者已训练权重 | MIA/PIT 两城真实地图。对 5 段样例使用作者完整 `process_argoverse` 和 `get_lane_features`，只传入前 20 步的 CSV，保留 30 步未来用于事后评分。6 个模式归一化，5 个目标的 minADE/minFDE 均值为 0.9485/1.5547 m | `n20_argoverse_524e454696104b0f9a17de5b9d8e9dfc` |

两组图均以黑线画实测历史、蓝线画各预测模式、红色画事后实测未来。每组同时保存 PNG、SVG、原始 NPZ 和图源哈希。样例前向及独立复核使用 CPU，三种子项目正式训练使用 CUDA。Argoverse 指标仅对应五个样例，清华发布样例与项目训练集重合。正式项目验证指标和训练权重见节点计划。[两种数据源官方发布](https://www.argoverse.org/av1.html) · [清华下载说明](https://github.com/AIR-THU/DAIR-V2X-Seq#dataset-download)

## 机制与失败记录

| 测试 | 项目实测 |
| --- | --- |
| M01 多目标输出 | 分别把每个槽指定为监督目标后还原 `[2,3,6,40,2]`。有效目标模式概率和近似 1，填充目标为 0 |
| M02 历史资格和空地图 | 无历史、仅首帧、仅锚帧的轨迹均无有效预测。HiVT 沿用至少两个观测的资格。两个静止实测点仍有效。上游原始输出有限，适配器置无效轨迹权重为零。足够历史且无地图时仍有效 |
| M03、M04 掩码与时序 | 填充值从 0 换到 1,000,000、替换未来标签、追加晚到元数据，输出均相同。输入只传历史与静态地图。HiVT 不含 RC-STGT 的双源门控，TFD 样例不含在线传输 |
| M07 损失 | 构造六模式中索引 2 精确命中，官方 Laplace 尺度 0.5 时回归 NLL 为 0、软标签交叉熵为 0.00014427。无效标签 NaN 或 9999 不改变损失，全部无监督可识别并跳过。有效标签 NaN 的真实训练更新被拒绝，参数和优化器均无更新 |
| M08 梯度与权重 | 机制夹具更新一次，梯度范数 6.6620，保存恢复后预测和 logits 逐元素相同，错误模式数被拒绝。正式队列恢复和逐目标评估有独立回执 |

原生样例第一次执行因原 2022 Lightning 权重携带 `ModelCheckpoint` 类型，被现代 PyTorch 的受限加载器拒绝。核验唯一待授权类型并继续使用 `weights_only=True` 后运行成功。首次失败 ID 为 `n20_argoverse_3e416eea72af4edea1f8f63c257628bc`，错误已重新复现。独立程序复算 7 个样例原值及全部 4 个图文件，结果在 `03_验收证据/n20_examples_audit_dc1a95b63d81449a8df89c58777a3cdc/官方样例独立复算与错误留证.json`，SHA-256 为 `81b05229de1036e85ad364ca28ea5ea1abc36d2231dd2103bf8184f6c8dbc7fc`。

## 重跑入口

`scripts/prepare_n20_hivt.py --dependencies` 准备清华源码与隔离依赖。`scripts/prepare_n20_hivt_native.py --weight --dependencies` 准备作者源码、原生权重和读取器。`scripts/prepare_n20_official_sample.py` 与 `scripts/prepare_n20_tfd_example.py` 获取两个真实公开样例。随后分别运行 `scripts/check_n20_argoverse.py`、`scripts/check_n20_tfd_examples.py`。每次生成新的开发目录。独立复核入口 `scripts/audit_n20_hivt_examples.py` 默认指向上述已封存的两次样例，可显式指定新的目录。
