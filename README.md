# Cross-Perturbation Transfer in Hopper-v5

Yiding Wang 负责环境、扰动验证和强度校准。Huale Dong 负责训练和评估。Hao Wang 负责统计和写作。

## 安装和复现

使用 Python 3.12，在项目根目录执行 `python -m venv .venv`。PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境，Linux/WSL 用 `source .venv/bin/activate`。也可以直接用虚拟环境中的 Python 执行下列命令。

```sh
python -m pip install -r requirements.txt
python verify_env.py
python train_reference.py --steps 1000000 --seed 42 --output runs/reference.zip
python calibrate.py --checkpoint runs/reference.zip --episodes 20 --eval-seed 10000 --output runs/calibration
```

`train_reference.py` 训练一个替代用的无扰动 SB3 PPO 参考策略。参考 checkpoint 只用于选强度。主矩阵的五种训练条件应由训练负责人用同一 PPO 实现和超参数重新训练。若统一训练管线更换 PPO 实现，请在其名下做一次校准复核，再冻结强度。校准脚本加载本组可信的 SB3 PPO ZIP。

## 环境契约

```python
from hopper_env import make_env

env = make_env("OBS", 0.04)  # 此处仅演示接口，实验值以校准 JSON 为准
obs, info = env.reset(seed=10000)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

底层环境是 Gymnasium 的 Hopper-v5，观测 11 维、动作 3 维，默认每回合最多 1,000 步。训练和评估使用同一构造函数。显式 reset seed 同时固定初始状态与独立扰动随机流。OBS 的初始观测保持原样，扰动从第一次 step 的输出开始。

| 家族 | Proposal 字段 | 实现 |
| --- | --- | --- |
| NONE | 无 | 标准 Hopper-v5 |
| OBS | `state / noise_sigma` | 每步一个零均值高斯标量，广播到完整观测 |
| ACT | `action / noise_sigma` | 每步一个零均值高斯标量，广播到输入动作，保留 MuJoCo 原生 actuator 限幅 |
| REW | `reward / noise_sigma` | 每步将零均值高斯标量加到返回奖励 |
| DYN | `robust_force / robust_force_sigma` | 每步采样零均值高斯标量 ε，三台电机的传动系数横跨该步同步乘以 max(0.05, 1 + ε)，随后恢复 |

Robust-Gymnasium 0.1.4 的配置定义有 `robust_force`，但核对该 wheel 中 Hopper-v5 的 `step` 后，仅看到 OBS、ACT、REW 分支。项目以原生 Gymnasium-MuJoCo 为底层，按 wheel 的高斯处理复现这三类，DYN 使用上表的项目自定义电机传动扰动。报告应写明这个实现决定。验证脚本检查同种子重放、零强度回归、OBS 和 REW 的作用位置，以及 ACT 与 DYN 对同一初始状态的物理轨迹影响。

上游参考：[Robust-Gymnasium Hopper-v5](https://github.com/SAIL-Research-Lab/Robust-Gymnasium/blob/main/robust_gymnasium/envs/robust_mujoco/hopper_v5.py) · [Robust-Gymnasium 0.1.4](https://pypi.org/project/robust-gymnasium/0.1.4/)

## 校准与交接

已用仓库中的 [100 万步参考策略](results/reference.zip) 完成两组九档扫描。每组 20 个不同的评估种子，同组内所有强度复用相同种子。基准组均值 1,154.59，复核组均值 1,303.83。

| 家族 | 主矩阵强度 | 基准组回报降幅 | 复核组回报降幅 |
| --- | ---: | ---: | ---: |
| NONE | 0 | 0% | 0% |
| OBS | 0.32 | 25.3% | 42.2% |
| ACT | 0.16 | 22.1% | 28.3% |
| DYN | 0.64 | 24.4% | 42.2% |
| REW | 未纳入 | 最高 1.4% | 最高 3.8% |

主矩阵配置采用两组都达到 20% 降幅的最小网格值。DYN 在基准组首次交叉于 0.005，但复核组未重现该档降幅。两组第一个共同交叉值为 0.64。这个复核规则比单组初次交叉更严格，且离散网格与回报波动会使实际降幅有差异。REW 保留为校准结果，当前主矩阵覆盖 NONE、OBS、ACT、DYN，共 4×4 单元格和 6 个有向跨扰动对。

[主矩阵配置](results/experiment_conditions.json) · [基准组图](results/calibration/calibration.png) · [复核组图](results/holdout/calibration.png)

从仓库 checkpoint 复跑两组扫描：

```sh
python calibrate.py --checkpoint results/reference.zip --episodes 20 --eval-seed 10000 --output runs/calibration
python calibrate.py --checkpoint results/reference.zip --episodes 20 --eval-seed 20000 --output runs/holdout
```

1. 对同一个固定参考 checkpoint，用同一组 20 个 episode seed 评估 NONE 和每类的九档正强度。策略用确定性预测。每类选择均值首次达到或低于 NONE 均值 80% 的最小网格值。未经插值的网格选点可能超过 20% 的目标降幅。
2. 输出 `calibration.json`、`episodes.csv` 和 `calibration.png`。JSON 包含 checkpoint 哈希、依赖版本、种子、阈值和各档均值。JSON 中 `did_not_cross` 的家族强度为 `null`，表示在这份网格和参考策略下没有达到阈值。用新 seed 复核边界，扩大网格或注明排除后再确定实验条件。
3. REW 的加性零均值噪声只改变策略收到的奖励。在固定、无历史奖励输入的策略下，同 seed 的真实轨迹与无扰动轨迹相同，因此不能把带噪回报的有限样本下降解读为控制能力下降。CSV 同时保留 `nominal_reward_sum` 供复核。未通过校准的家族会减少可校准的矩阵规模，报告里要标明实际覆盖。

正式评估逐回合建议固定字段 `train_family`、`test_family`、`train_seed`、`eval_seed`、`episode_return`、`nominal_reward_sum`、`terminated`、`truncated`、`end_torso_height`、`gait_regularity` 和 `gait_detected`。使用 `info["clean_torso_height"]` 和 `info["clean_root_angle"]` 计算诊断。Hopper 的 unhealthy termination 可计入跌倒，单纯时限截断不计入。回报按测试条件交付的奖励累加，同时单列未叠加奖励噪声的回报。对同一个训练 seed，各单元格复用 evaluation seed 配对方案，便于下游计算置信区间。

## 单一扰动主矩阵

已归档正式实验。见 [4×4 数据与运行清单](results/main_matrix/full-4x4)、[2×2 接口样例](results/main_matrix/pilot-2x2)、[checkpoint、配置与训练日志](results/main_matrix/runs) 和 [依赖版本](results/main_matrix/environment.txt)。归档清单中的相对路径从 `results/main_matrix/` 起算。

在 Linux/WSL 的仓库根目录安装并验证上面的依赖后，运行：

```bash
bash run_main_matrix.sh
```

批处理并行运行 12 个 CPU 训练，每个进程限制为一个计算线程。每种训练条件
(`NONE`、`OBS`、`ACT`、`DYN`) 各使用种子 11、22、33，训练 100 万环境步。
PPO 沿用 `train_reference.py` 的 SB3 `MlpPolicy`、单环境 1,000 步 rollout、
100 样本 minibatch、学习率 0.0003 和其他默认参数。评估使用确定性动作，
所有策略和测试条件复用 40000–40019 的 20 个回合种子。强度读取
`results/experiment_conditions.json`。

- `runs/main-matrix/runs/` 保存每次训练的模型、实际配置和 Monitor 日志。
- `runs/main-matrix/pilot-2x2/` 保存种子 11 的正式 `NONE/OBS` 样例，共 80 行逐回合数据。
- `runs/main-matrix/full-4x4/` 保存正式运行清单和按测试条件导出的逐回合 CSV，每份 240 行，
  共 960 行。清单内 checkpoint 和配置路径相对于 `runs/main-matrix/`。
- `runs/main-matrix/logs/` 保存各次运行日志；`environment.txt` 记录实际依赖版本。

步态规律性使用清洁根角度序列的归一化自相关峰值。只考虑滞后 10–200 步、
且滞后不超过回合长度一半的局部峰。有效序列至少 40 步，峰值达到 0.5 时记为检测到步态。
跌倒标记使用 Hopper 的失稳终止；只有时间截断的回合不计为跌倒。

可用 `.venv/bin/python main_matrix.py --help` 查看单次训练、评估和汇总入口。
重跑批处理会复用经过配置、版本、checkpoint 校验的正式训练以及通过字段与种子检查的评估单元。
短步数测试需要通过 `--output` 指定独立的结果目录。

### 矩阵统计结果

`summarize_transfer_matrix.py` 汇总 4×4 矩阵，产出回报矩阵、热图、六个有向迁移比、负迁移表和配对 bootstrap 区间，见 [统计结果](results/main_matrix/summary)。4×4 回报矩阵（先按训练种子取回合均值，再跨 3 个种子平均）：

| 训练 \ 测试 | NONE | OBS | ACT | DYN |
| --- | ---: | ---: | ---: | ---: |
| NONE | 1,440.69 | 703.49 | 1,060.07 | 1,082.19 |
| OBS | 1,224.27 | 1,339.38 | 894.30 | 815.67 |
| ACT | 2,503.40 | 901.12 | 1,846.44 | 1,572.08 |
| DYN | 1,423.92 | 525.75 | 891.05 | 1,176.66 |

六个有向迁移比（TR(A→B) = (R[A,B] − R[NONE,B]) / (R[B,B] − R[NONE,B])）：OBS→ACT −0.21、OBS→DYN −2.82、ACT→OBS +0.31、ACT→DYN +5.19、DYN→OBS −0.28、DYN→ACT −0.21。ACT 训练迁移最有利；DYN 列的匹配训练增益仅约 94，比值被放大，需结合原始回报差解读。

## PPO 更新权重对照

研究问题是给近期回报较低的扰动增加策略更新权重，能否改善向未见动力学扰动的迁移。两组共享 PPO 网络、超参数、训练步数和采样比例，每次更新都从 OBS 和 ACT 各收集 500 个转移。PPO 的 minibatch 优势标准化先照常计算，再把每个样本的 clipped surrogate 贡献乘以其家族权重的两倍。值函数和熵损失保持等权。

- `uniform` 的两个权重始终为 0.5。
- `weighted` 使用每个家族最近最多 20 个完整训练回合的平均回报。对负均值除以 1,000 后做 softmax，再混入 20% 的均匀权重。两类都有完整回合后开始加权。

预定的训练种子为 11、22、33，每次 100 万步。每个训练种子的两种方法复用 30,000 至 30,019 的评估种子，分别评估 NONE、OBS、ACT 和 DYN。DYN 不参与训练、权重计算和模型选择。主指标是 DYN 平均回报的配对差值，辅助指标是 NONE 和两个已见扰动中表现较差一项的平均回报。该实验比较一个固定的加权规则，只覆盖 Hopper-v5 上一个预先留出的扰动家族。

```sh
for seed in 11 22 33; do
  for method in uniform weighted; do
    python ppo_transfer.py --method "${method}" --seed "${seed}" --output "runs/ppo-transfer/${method}-${seed}"
  done
done
python summarize_ppo_transfer.py runs/ppo-transfer --output runs/ppo-transfer/summary.json
```

### 完整对照结果

六次训练均完成 100 万步，共评估 480 个回合。下表先在每个种子和测试条件内计算回合均值，再对三个训练种子取平均。已见扰动的最低回报在每个种子内取 OBS、ACT 两项均值的较低者。

| 测试指标 | 均匀混合 PPO | 加权 PPO | 配对均差 |
| --- | ---: | ---: | ---: |
| DYN（训练时留出） | 1,162.60 | 1,569.91 | +407.30 |
| NONE | 2,008.81 | 3,057.12 | +1,048.31 |
| OBS | 2,380.69 | 1,594.90 | -785.79 |
| ACT | 1,783.63 | 1,705.55 | -78.09 |
| 已见扰动的最低回报 | 1,698.88 | 1,476.32 | -222.56 |

加权 PPO 在三个训练种子的 DYN 测试中分别提高 268.31、668.97 和 284.64，平均提高约 35%。NONE 的提升出现在三个种子中的两个，OBS 的平均回报下降。结果显示，在这组 Hopper-v5 配置中，针对训练回报的策略损失加权伴随更高的 DYN 迁移回报，以及已见扰动表现的代价。实验只包含三个训练种子、一个留出家族和一个测试强度。

[完整结果与配对差值](results/ppo_transfer/summary.json)可从 [逐回合记录和训练权重](results/ppo_transfer/runs)重新汇总。六个 checkpoint 保存在本机 `runs/ppo-transfer/` 中的对应运行目录。

### DYN 强度扫描

对六个 PPO 对照 checkpoint 做确定性评估，强度为 0 加上原 DYN 九档网格。每个 checkpoint 和强度使用相同的 40 个新种子（40000–40039），共 2,400 回合。绝对回报为逐种子回合均值再跨训练种子取均值。保留率先用每个 checkpoint 的该档均值除以其零扰动均值，再跨三个训练种子取均值。图中浅线为单个训练种子，粗线为方法均值，竖虚线标出原实验强度 0.64。

加权 PPO 的平均绝对回报在全部十档都更高。零扰动均值从 2,265.24 提高到 3,004.71。在 0.64 档，绝对回报从 1,255.82 提高到 1,537.47，三个种子均提高，但平均保留率从 56.96% 降至 51.64%。在 0.08–0.64 的四个网格点，加权组的平均保留率较低。最高档 1.28 时保留率略高（25.38% 对 24.11%），三个种子方向不完全一致。

在 0.64 档，用回报 = 无扰动基线 × 保留率做逐种子对称分解，然后跨种子平均。差值约 +282 分，其中基线项约 +366 分、保留率项约 −84 分。这个算术分解支持零扰动表现是该档绝对收益的主要来源。它无法单独识别训练过程中形成优势的因果机制。

```sh
python scan_dyn.py --checkpoints runs/ppo-transfer --output runs/dyn-scan
```

[曲线](results/dyn_scan/dyn_scan.png) · [带分解的汇总](results/dyn_scan/summary.json) · [逐回合数据](results/dyn_scan/episodes.csv)

### 地面摩擦、躯干负载与外力评估

对原有四个单扰动训练组和两个 PPO 加权对照组的 18 个 checkpoint 追加评估。每个 checkpoint 在无扰动和三个新扰动条件下，用同一组 30 个新评估种子（53000–53029）各跑 30 回合，共 2,160 回合。回报保留率先除以各 checkpoint 自身的无扰动回报，再对三个训练种子取平均。

| 新条件 | 最终评估强度 | 参考策略的两组平均回报降幅 |
| --- | --- | ---: |
| FRIC | 地面和机器人几何体的切向摩擦系数都乘 0.98，使有效接触摩擦同步降低 2%。整回合固定。 | 22.9% / 45.2% |
| MASS | 躯干质量与转动惯量都乘 1.175，几何和质心位置固定。整回合固定。 | 20.7% / 23.6% |
| PUSH | 第 50、150、250… 步给躯干一个向后 17 N·s 的冲量，施力持续一个控制步。 | 58.0% / 39.1% |

先用原无扰动参考 checkpoint 的两套 20 种子评估扫粗网格，再在较轻的区间细扫。选参考策略在两轮都掉分至少 20% 的最小网格值。不同环境的实际降幅仍有差异。FRIC 缩放双方的摩擦系数，使默认的接触摩擦混合规则保留同一缩放比例。MASS 相当于增加躯干密度，近似中心负载。PUSH 保持观测、动作通道和奖励函数原样，直接向躯干施加外力。

ACT 训练相对 NONE 的平均回报差在 FRIC、MASS、PUSH 下分别为 +448、+867、+137 分，三个条件各有两个配对种子提高。加权 PPO 相对等权 PPO 的平均回报差分别为 +1,235、+371、+95 分，保留率差分别为 +10.3、−17.7、−5.5 个百分点。原 DYN 训练组在 PUSH 中的回报均值最高（约 617 分）。每个新扰动只挑了一档完整评估，三个训练种子的比较适合描述方向和异质性。

```sh
python verify_env.py
python validate_physical_shifts.py --output runs/physical-shifts
```

[对照图](results/physical_shifts/physical_shifts.png) · [逐种子汇总](results/physical_shifts/summary.json) · [逐回合数据](results/physical_shifts/episodes.csv)

### 未见物理变化下的随机强度 PPO

三种方法都在 OBS 和 ACT 上各采 500 步后更新，训练种子为 11、22、33，各 100 万步。随机强度组在每次重置时分别从 U(0, 0.64) 和 U(0, 0.32) 抽取 OBS、ACT 的噪声标准差，回合内固定该值，每步重新采样噪声。等权和加权对照使用固定标准差。每个策略冻结后在 NONE、FRIC、MASS、PUSH、DAMP 下使用相同的 30 个评估种子（62000–62029），共 1,350 回合。

前三个物理扰动沿用探索实验的强度。新增留出条件 DAMP 将三处驱动关节的被动阻尼系数乘以 4。参考策略在两组独立的 20 种子扫描中分别下降 26.7% 和 32.2%，该档是两组都达到 20% 降幅的首档。测试时各策略仅获得常规观测。

| 方法 | 无扰动回报 | 四种变化平均回报 | 平均保留率 | DAMP 回报 |
| --- | ---: | ---: | ---: | ---: |
| 等权 PPO | 2,117 | 1,123 | 55.5% | 862 |
| 加权 PPO | 3,029 | 1,630 | 54.0% | 1,197 |
| 随机强度 PPO | 1,318 | 712 | 69.8% | 694 |

四类变化等权，保留率先按每个 checkpoint 的无扰动均值归一化。随机强度组在四种变化下的平均绝对回报均低于另外两组。种子 11 的无扰动回报仅 253.5 分，四种变化的平均保留率为 101.3%。仅用种子 22、33 做敏感性分析时，随机强度组平均保留率为 54.0%，等权组为 54.1%，加权组为 59.9%。主表保留所有种子。

```sh
for seed in 11 22 33; do
  python randomized_ppo.py --seed "$seed" --output "runs/randomized-ppo/randomized-$seed"
done
python evaluate_generalization.py --output runs/generalization
```

评估需先按前文训练等权和加权的六个 checkpoint。[对照图](results/generalization/generalization.png) · [逐种子汇总](results/generalization/summary.json) · [逐回合数据](results/generalization/episodes.csv)
