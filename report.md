# 统计与写作部分（Hao Wang）

本部分把两条实验线汇总成可报告的数字：单一扰动 4×4 迁移矩阵，以及等权/加权 PPO 的配对对照。两条实验线的统计口径、脚本与结果均已完成并入库。

## 一、单一扰动 4×4 迁移矩阵（已完成）

12 次百万步训练（4 个训练条件 × 3 个种子）、960 个评估回合的逐回合数据在
`results/main_matrix/full-4x4/`，训练运行在 `results/main_matrix/runs/`。
`summarize_transfer_matrix.py` 按「先汇总每个训练种子的 20 个回合，再跨 3 个种子取均值」的口径产出矩阵、热图、迁移比与负迁移表。

### 回报矩阵 R[A,B]（A 下训练、B 下评估的平均回报）

| 训练 \ 测试 | NONE | OBS | ACT | DYN |
| --- | ---: | ---: | ---: | ---: |
| NONE | 1,440.69 | 703.49 | 1,060.07 | 1,082.19 |
| OBS | 1,224.27 | 1,339.38 | 894.30 | 815.67 |
| ACT | 2,503.40 | 901.12 | 1,846.44 | 1,572.08 |
| DYN | 1,423.92 | 525.75 | 891.05 | 1,176.66 |

热图见 `results/main_matrix/summary/heatmap.png`。

### 六个有向迁移比 TR(A→B) = (R[A,B] − R[NONE,B]) / (R[B,B] − R[NONE,B])

| 方向 | 分子 | 分母 | 迁移比 | 负迁移 |
| --- | ---: | ---: | ---: | :---: |
| OBS→ACT | −165.78 | 786.37 | −0.211 | ✓ |
| OBS→DYN | −266.52 | 94.47 | −2.821 | ✓ |
| ACT→OBS | +197.63 | 635.90 | +0.311 | |
| ACT→DYN | +489.90 | 94.47 | +5.186 | |
| DYN→OBS | −177.74 | 635.90 | −0.280 | ✓ |
| DYN→ACT | −169.02 | 786.37 | −0.215 | ✓ |

配对 bootstrap 置信区间（三个训练种子，2.5%–97.5% 分位）：

| 方向 | 95% 区间 |
| --- | ---: |
| OBS→ACT | [−0.43, +1.50] |
| OBS→DYN | [−3.36, −0.52] |
| ACT→OBS | [−0.14, +2.27] |
| ACT→DYN | [+2.97, +5.61] |
| DYN→OBS | [−0.90, −0.13] |
| DYN→ACT | [−5.30, +0.13] |

### 负迁移表

R[A,B] < R[NONE,B] 的有向跨扰动对共 4 个：OBS→ACT、OBS→DYN、DYN→OBS、DYN→ACT。完整见 `results/main_matrix/summary/negative_transfer.csv`。

### 解读与注意点

- ACT 训练整体迁移最有利：ACT→NONE 回报最高（2,503.40），ACT→DYN、ACT→OBS 迁移比为正。
- OBS 与 DYN 训练对多数测试条件呈负迁移。
- DYN 列的匹配训练增益很小（R[DYN,DYN] − R[NONE,DYN] ≈ 94.47），使该列迁移比被放大（如 ACT→DYN +5.19、OBS→DYN −2.82）；报告时应同时给出原始回报差，避免只看比值。
- 三个训练种子的样本量小，bootstrap 区间较宽；OBS→ACT 与 DYN→ACT 的区间跨零，方向不稳健。

## 二、PPO 更新权重对照（已完成）

六次百万步训练、480 个评估回合的结果汇总在 `results/ppo_transfer/summary.json`，逐回合与逐次权重在 `results/ppo_transfer/runs/`。每个种子先在测试条件内取回合均值，再对三个训练种子取平均。

| 测试指标 | 等权 PPO | 加权 PPO | 配对均差 |
| --- | ---: | ---: | ---: |
| DYN（训练时留出） | 1,162.60 | 1,569.91 | +407.30 |
| NONE | 2,008.81 | 3,057.12 | +1,048.31 |
| OBS | 2,380.69 | 1,594.90 | −785.79 |
| ACT | 1,783.63 | 1,705.55 | −78.09 |
| 已见两类中的较低回报 | 1,698.88 | 1,476.32 | −222.56 |

DYN 三个种子的配对收益为 +268.31、+668.97、+284.64，均值 +407.30（约 +35%）。结论：在这组 Hopper-v5 配置里，按近期回报加权的策略损失改善了向留出 DYN 的迁移，但以 OBS、ACT 等已见条件的表现下降为代价。局限：三个训练种子、一个留出家族、一个测试强度。`plot_ppo_paired.py` 生成逐种子配对图 `results/ppo_transfer/paired_dyn.png`。

## 三、统计脚本与交付物

- `summarize_transfer_matrix.py`：读取 `eval_<family>.csv`，输出矩阵、热图、六个迁移比、负迁移表与配对 bootstrap 区间。
- `plot_ppo_paired.py`：生成逐种子 DYN 配对图。

用法：

    python summarize_transfer_matrix.py results/main_matrix/full-4x4 --output results/main_matrix/summary

交付物清单：

- [x] 4×4 回报热图：`results/main_matrix/summary/heatmap.png`
- [x] 六个有向迁移比 + 负迁移表：`results/main_matrix/summary/`
- [x] 配对图：`results/ppo_transfer/paired_dyn.png`
- [x] 报告：本文档
