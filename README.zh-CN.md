<p align="center">
<a href="https://paoshou-china.github.io/aerospace-rl-benchmark/"><img src="docs/assets/aerospacerl-cover.webp" alt="AerospaceRL Benchmark" width="100%"></a>
</p>

<p align="center"><strong>航空航天控制 · GPU 并行仿真 · 强化学习</strong></p>

<p align="center">
  <a href="https://paoshou-china.github.io/aerospace-rl-benchmark/"><img src="https://img.shields.io/badge/项目主页-高清回放%20%26%203D%20遥测-00549d?style=flat-square" alt="项目主页"></a>
  <img src="https://img.shields.io/badge/任务数-10%20(6%20大气%20%2B%204%20航天)-0ea5e9?style=flat-square" alt="10 个任务">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.11%20CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
  <img src="https://img.shields.io/badge/Genesis-1.4.4%20PBR-10b981?style=flat-square" alt="Genesis 1.4.4">
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#可视化与-3d-诊断">可视化与诊断</a> ·
  <a href="#任务概览">任务概览</a> ·
  <a href="#benchmark-实验">基准实验</a> ·
  <a href="#文档">文档</a> ·
  <a href="#致谢">致谢</a>
</p>

<p align="center"><a href="https://paoshou-china.github.io/aerospace-rl-benchmark/"><strong>访问项目主页、高清 PBR 回放与 3D 交互诊断 ↗</strong></a><br><sub>封面为品牌插画；任务演示为离线 PBR 仿真回放与交互式 GNC 遥测。</sub></p>

---

**面向航空航天控制的 GPU 并行强化学习环境。**
十个单智能体任务——六个大气飞行器基于 URDF 刚体后端，四个航天任务基于显式张量动力学——共用同一套批量设备张量接口，不依赖 Gym / Gymnasium 封装。

所有任务遵循相同的 `step` / `reset` / 缓冲区约定，在同一奖励与成功判据下各配一个经典 GNC 基线；物理、接触、奖励、重置与随机数均为带掩码的张量核。回合结束判断等主机决策仍可能触发 CPU/GPU 同步；加速路径通过缓存与分段 CUDA Graph 减少重复调度。

[九个环境的优化与验收](docs/environment-validation.md) · [E4 / E5 实验与实时监控](docs/E45.zh-CN.md)

## 快速开始

```bash
git clone https://github.com/PaoShou-China/aerospace-rl-benchmark.git
cd aerospace-rl-benchmark
python -m pip install -r requirements.txt

python environments/multirotor/train_quadx.py   # 训练（参数写在文件内）
python scripts/eval.py quadx                     # 评测检查点
python scripts/baseline_eval.py quadx            # 评测经典基线
python scripts/visualize.py quadx                # 渲染高清 PBR 3D 回放视频（MP4）
python scripts/plot_diagnostics.py quadx --pdf   # 生成 3D 轨迹 + GNC 诊断图与交互 HTML
```

六个 Genesis 任务在 GPU 后端上需要 CUDA 版 PyTorch；四个张量动力学任务与全部经典基线也可在纯 CPU 版 PyTorch 上运行。精确版本、环境契约与可选的 Dryden 风扰接口见
[environment-contract.zh-CN.md](docs/environment-contract.zh-CN.md)；完整训练入口、运行产物与目录结构见下方[仓库结构](#仓库结构)一节。

## 可视化与 3D 诊断

仓库内置两套覆盖全部 10 个环境的互补可视化工具链：

| 模块 | 入口脚本 | 输出产物 | 核心特性 |
|---|---|---|---|
| **高清 PBR 3D 任务回放** | `scripts/visualize.py` | `results/<task>/vis.mp4`（`1440×810` H.264） | 精细气动/航天器建模（NACA 翼型固定翼与复合翼、开放格栅钛合金栅格舵、AIM-120D 与双垂尾隐身靶机）与定制 3D 场景（动捕实验室、玻璃幕墙广场、高山河谷机场、ASDS 海上驳船、云海拦截），程序化 PBR 贴图、地球反照光、深度遮挡发光轨迹丝带、马赫环尾焰、ACES Filmic 调色与紧凑型 HUD |
| **GNC 遥测与交互式 3D 面板** | `scripts/plot_diagnostics.py` | `diagnostics.png`、`diagnostics.pdf`、`diagnostics.html`、`traj.npz` | 按任务定制的三维飞行/轨道/姿态球视图 + 达标阈值跟踪曲线 + 具名执行器饱和监测 + 控制平滑度（$\|\Delta u\|_2$）+ Baseline vs RL `--compare` 同图对比 + 深色航天监控交互面板 |

<table>
  <tr>
    <td width="50%"><a href="https://paoshou-china.github.io/aerospace-rl-benchmark/#tasks"><img src="showcase/assets/posters/rocket.jpg" alt="Rocket-Landing 高清 PBR 回放"></a><br><sub><b>Rocket-Landing</b> · 晚霞海面 ASDS 无人回收船、开放式钛合金栅格舵与马赫环着陆羽流</sub></td>
    <td width="50%"><a href="https://paoshou-china.github.io/aerospace-rl-benchmark/#tasks"><img src="showcase/assets/posters/missile.jpg" alt="Missile Intercept 高清 PBR 回放"></a><br><sub><b>Missile Intercept</b> · 4 km 高空云海之上 AIM-120D 拦截双垂尾隐身战机靶标</sub></td>
  </tr>
  <tr>
    <td width="50%"><a href="https://paoshou-china.github.io/aerospace-rl-benchmark/#tasks"><img src="showcase/assets/posters/docking.jpg" alt="Space Docking 高清 PBR 回放"></a><br><sub><b>Space Docking</b> · 轨道强太阳光 + 地球反照光、晶硅帆板 PBR 与发光丝带轨迹</sub></td>
    <td width="50%"><a href="https://paoshou-china.github.io/aerospace-rl-benchmark/#tasks"><img src="showcase/diagnostics/rocket/diagnostics.png" alt="Rocket GNC 3D 诊断图"></a><br><sub><b>3D + GNC 五联诊断图</b> · 论文级矢量图与单页弹窗 3D 交互遥测</sub></td>
  </tr>
</table>

```bash
# 渲染高清 PBR 任务回放（加 --ckpt 可回放训练好的 RL 策略）
python scripts/visualize.py rocket --clip-frames 240 --fps 30

# 生成 GNC 诊断图与交互式 3D HTML（单任务或 --all）
python scripts/plot_diagnostics.py docking --backend cpu --pdf
python scripts/plot_diagnostics.py quadx --checkpoint results/quadx/checkpoint.pt --compare
```

## Benchmark 实验

[0.2 版协议与验证范围](docs/verified.zh-CN.md)覆盖九个民用研究任务。以下命令先在 CPU 上跑对接小样本，再按相同初值配对汇总。开发结果保存到单独的目录。

~~~bash
python -m scripts.run_experiment --smoke
python -m scripts.aggregate_5seed --smoke
~~~

正式实验使用任务内固定 PPO 预算，包含从头训练、BC 暖启动、残差 PPO 和默认经典控制器。每个学习方法用 5 个训练种子，每个最终检查点在 5 个评估种子上各跑 1024 个副本。省略下方的任务筛选会启动九个任务，合计 135 次训练。

~~~bash
python -m scripts.run_experiment --tasks docking --backend gpu
python -m scripts.aggregate_5seed --tasks docking
python -m scripts.benchmark_space
~~~

结果位于 `results/verified/`。只有完整且校验通过的产物才会复用。旧表格和旧报告对应历史协议，不能与新结果合并。

## CUDA 加速

十个任务均支持可选的执行加速，覆盖专家数据采集、行为克隆（BC）与 PPO 训练。任务方程、奖励、模型精度与训练预算保持原有配置；代码中没有按 GPU 型号或显存容量分支。

在仓库根目录通过任务原有的 `main` 函数开启训练加速（以 Rocket-Landing 为例）：

```python
from environments.rocket.train_rocket import main
main(performance=True, out_dir="results/cuda_rocket", clean=False)
```

评估得到的检查点：

```bash
python scripts/eval.py rocket --performance --out results/cuda_rocket
```

这些选项默认关闭；不受支持的 PPO 配置沿用上游更新实现。

### 性能测量

四个纯张量航天任务将积分器录入 CUDA 图。复位和统计留在图外。大气环境可用的加速路径取决于 Genesis 后端。用 `python -m scripts.benchmark_space` 检查预热耗时、重放次数、峰值显存和稳态步进中位数。训练另计推理、采样和梯度更新。

## 任务概览

### 大气飞行 · 6 个任务

| 任务 | 观测维度 | 动作维度 | 策略频率 / 步长 | 成功判据摘要 |
|---|---:|---:|---|---|
| QuadX-Waypoints | 37 | 4 | 40 Hz | 4/4 航点误差 < 0.2 m |
| QuadX-Track | 25 | 4 | 40 Hz | 可见时间占比 ≥ 0.85，未坠毁 |
| Fixedwing-Waypoints | 39 | 4 | 30 Hz | 4/4 航点误差 < 10 m |
| Quadplane-VTOL | 47 | 8 | 40 Hz | 4/4 航点误差 < 15 m |
| Rocket-Landing | 30 | 7 | 40 Hz | 连续停稳 2 s；完整 v2 判据见任务说明 |
| Missile-Intercept | 34 | 3 | 60 Hz | 脱靶距离 < 15 m |

### 航天器 · 4 个任务

| 任务 | 观测维度 | 动作维度 | 策略频率 / 步长 | 成功判据摘要 |
|---|---:|---:|---|---|
| Satellite attitude (CMG) | 27 | 4 | 40 Hz | 姿态误差 < 0.05 rad，\|ω\| < 0.02 rad/s |
| Low-thrust transfer | 8 | 3 | 300 s/步 | 末端轨道根数回报 |
| Docking | 6 | 3 | 1 s/步 | 距离 < 1 m，速度 < 0.1 m/s |
| Rendezvous | 6 | 3 | 1 s/步 | 距离 < 10 m，速度 < 0.5 m/s，遵守禁飞球 |

完整动力学、回合长度、观测布局与奖励分解见
[tasks.zh-CN.md](docs/tasks.zh-CN.md) 与
[method/README.zh-CN.md](docs/method/README.zh-CN.md)。

基线成功率及其评测条件见
[baselines.zh-CN.md](docs/baselines.zh-CN.md)。数值按任务、按控制器分别报告，不构成跨任务排名。历史 v1 瞬时成功率应单独报告。当前两个版本均要求连续稳定接触 2 秒，各自采用不同的物理阈值。

## 仓库结构

```text
environments/               # 任务定义
├── multirotor/             # QuadX-Waypoints + QuadX-Track
├── fixedwing/              # Fixedwing-Waypoints
├── vtol/                   # Quadplane-VTOL
├── rocket/                 # Rocket-Landing
├── missile/                # Missile-Intercept
├── satellite/              # attitude_control, orbit_transfer, rendezvous_docking
└── common/                 # plant, dynamics, aero, contacts, disturbances
algorithms/                 # 动作生成
├── train_utils.py          # 各入口共用的 run_training()
├── ppo/                    # rsl-rl PPO 配置构造器
├── warmstart/              # 从基线做行为克隆 warm start
├── residual/               # residual-RL 动作包装
└── baselines/              # 经典 GNC 控制器，每任务一个
experiments/                # controller-prior 研究（BC、residual、增益调度）
scripts/                    # train / eval / baseline / 高清 PBR visualize / 3D GNC plot_diagnostics
docs/                       # 方法级文档、协议
showcase/                   # GitHub Pages 高清 PBR 回放视频与 10 环境交互式 3D 诊断
tests/                      # 单元、环境契约与基准测试
```

任务级深度 harness 与各自环境同目录（如
`environments/missile/eval_missile_scenarios.py`、
`environments/rocket/rocket_pdg_test.py`、
`environments/satellite/rendezvous_docking/eval_docking_lqr.py`）。

### 训练入口

训练入口自包含：所有参数硬编码在文件中，无 CLI 参数。修改常量后运行：

```bash
python environments/multirotor/train_quadx.py
python environments/multirotor/train_quadx_track.py
python environments/fixedwing/train_fixedwing.py
python environments/vtol/train_quadplane.py
python environments/rocket/train_rocket.py
python environments/missile/train_missile.py
python environments/satellite/attitude_control/train_satellite.py
python environments/satellite/orbit_transfer/train_transfer.py
python environments/satellite/rendezvous_docking/train_docking.py
python environments/satellite/rendezvous_docking/train_rendezvous.py
```

评测 checkpoint 或经典基线：

```bash
python scripts/eval.py quadx                # 恢复 results/<task>/config.json
python scripts/baseline_eval.py quadx       # 任意已注册任务
python scripts/baseline_eval.py satellite --baseline quat_pd_mp_pinv_cmg
python scripts/aggregate_5seed.py           # 多种子协议汇总
```

旧版 CLI 聚合器仍可用于快速扫描
（`python scripts/train.py quadx`；注册 quadx、fixedwing、rocket、missile、
satellite、transfer、docking、rendezvous —— `quadx_track` 与 `quadplane`
使用上面的任务级入口）。

### 运行产物

每次运行写入 `results/<task>/`：`run.json`（配置、真实转场数、物理步计数、
设备端完成指标）、`config.json`、`checkpoint.pt`，评测后还有 `eval.json`。
基线产物为 `baseline.json`（默认控制器）与
`baselines/<controller>_seed7.json`（任务内消融）。

## 文档

| 文档 | 内容 |
|---|---|
| [tasks.zh-CN.md](docs/tasks.zh-CN.md) | 任务表、动力学、观测与动作布局 |
| [baselines.zh-CN.md](docs/baselines.zh-CN.md) | 经典控制器结果（含多种子数据与复现命令） |
| [method/README.zh-CN.md](docs/method/README.zh-CN.md) | 各任务、各算法的论文式方法文档（符号、方程、常量） |
| [environment-contract.zh-CN.md](docs/environment-contract.zh-CN.md) | 张量契约、安装、风扰 |
| [evaluation_protocol.zh-CN.md](docs/evaluation_protocol.zh-CN.md) | 评测协议与报告规则 |
| [benchmark_report.zh-CN.md](benchmark_report.zh-CN.md) | 基准技术报告 + 基础设施/可复现性附录 + 参考文献 |

## 致谢

> ### 特别致谢 · [百度伐谋](https://cloud.baidu.com/product/famou.html)
> 特别感谢 **百度伐谋**。[访问官方网站 ↗](https://cloud.baidu.com/product/famou.html)

感谢以下老师与同学对本项目的支持与帮助。

**老师：** 程林 · 龚胜平 · 师鹏

**同学：** 王翰 · 史运翰 · 龚钰轩 · 代雨航 · 祁科羽

**相关项目：** [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) ·
[PyTorch](https://pytorch.org) ·
[rsl-rl](https://github.com/leggedrobotics/rsl_rl) ·
[PyFlyt](https://github.com/jbpalmer/PyFlyt) ·
[TorchRL](https://github.com/pytorch/rl) ·
[gym-satellite-trajectory](https://github.com/zampanteymedio/gym-satellite-trajectory) ·
SpaceGym（Supreeth & Mehta，CVPR 2026 Workshop on AI4Space）

任务定义与默认参数沿用基准技术报告的[参考文献](benchmark_report.zh-CN.md#8-参考文献)一节列出的公开工作；相应模型与基准的上游许可及引用要求适用。
