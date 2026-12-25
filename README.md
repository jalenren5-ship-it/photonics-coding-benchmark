# Silicon Photonics & Computational Spectroscopy Coding Benchmark

[![Verify Photonics Coding Benchmark](https://github.com/jalenren5-ship-it/photonics-coding-benchmark/actions/workflows/verify.yml/badge.svg)](https://github.com/jalenren5-ship-it/photonics-coding-benchmark/actions/workflows/verify.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![Docker Ready](https://img.shields.io/badge/Docker-Containerized-2496ED)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**Author**: 任乐然（Leran Ren） · 天津大学精仪学院 电子信息（光学工程）研究生  
**Domain**: 硅基集成光子学（Silicon Integrated Photonics）· 片上计算光谱仪（On-Chip Computational Spectrometer）· 光学数值建模与反演算法

---

## 项目定位 / Overview

本仓库面向大模型 **垂类行业 Coding 能力评测与训练任务构建**，完整演示了从 **真实光学科研工程场景出题 → 无歧义任务规范撰写 → Docker 可复现运行环境搭建 → 自动化客观验证脚本（`pytest`）→ 标准参考解法与 CI 持续验证** 的全链路工程能力。

> **数据说明**：仓库中所有输入数据均由确定性物理合成脚本（`generate_data.py`）生成，完全复现真实器件建模、光谱反演与扫参质检的数学物理特性与工程边界陷阱，不含任何未公开的课题组原始实验/仿真数据。

---

## 评测任务总览 / Benchmark Tasks

| 任务 ID | 任务名称 | 核心垂类物理与算法考点 | 环境与验证 |
| :--- | :--- | :--- | :--- |
| [`task_01_peano_smatrix_opt`](tasks/task_01_peano_smatrix_opt/TASK.md) | **硅基波导网络散射矩阵建模与热光电极布局筛选** | 硅波导群折射率色散模型、$2\times 2$ 耦合器级联传输矩阵、$\binom{10}{4}=210$ 种四电极（81 态）布局向量化搜索、$0\text{–}10\text{ nm}$ 互相关峰值与自相关 HWHM 计算、无源功率守恒校验 | `Dockerfile` + 独立物理参考 `pytest` |
| [`task_02_spectral_reconstruction`](tasks/task_02_spectral_reconstruction/TASK.md) | **噪声条件下 81 态片上光谱仪正则化重构与 0.1 nm 双峰分辨** | 欠定逆问题 $y = Tx + \varepsilon$（$81\times 401$）、物理非负约束有界最小二乘（$L_1$+平滑正则与二阶 Tikhonov 偏差原理）、三次独立加噪下的 0.10 nm 双峰亚像素寻峰、宽带连续谱保真度 | `Dockerfile` + 隐藏真值 `ground_truth.npz` `pytest` |
| [`task_03_coupler_sweep_qa`](tasks/task_03_coupler_sweep_qa/TASK.md) | **硅基定向耦合器多源扫参轴校验与 3 dB 器件筛选** | 跨仿真器导出数据质检（`frequency_THz` / `wavelength_um` / `wavelength_nm` 混合单位、精确 $c/f$ 频率-波长轴反转、乱序与重复点合并）、无源性超界与 C 波段覆盖审计、PCHIP 保形插值与 3 dB 指标排序 | `Dockerfile` + 20 组扫参全量 `pytest` |

---

## 仓库架构 / Repository Structure

每道任务均遵循终端 / Docker 评测标准目录规范，清晰隔离 **任务输入（`/workspace/data`）**、**标准解法（`solution/`）** 与 **评测脚本/隐藏真值（`tests/`）**：

```text
photonics-coding-benchmark/
├── .github/workflows/verify.yml          # GitHub Actions：Python 套件 + 3 个 Docker 容器端到端验证
├── scripts/run_all_benchmarks.py         # 一键运行全部参考解法与 pytest 自动化评测
└── tasks/
    ├── task_01_peano_smatrix_opt/
    │   ├── TASK.md                       # 清晰无歧义的数学模型、I/O 契约与验收标准
    │   ├── Dockerfile                    # 自包含可复现容器环境
    │   ├── data/                         # 合成数据生成脚本与输入配置
    │   ├── solution/solve.py             # 向量化标准参考解法
    │   └── tests/test_outputs.py         # 客观 PASS/FAIL 自动化测试脚本
    ├── task_02_spectral_reconstruction/
    └── task_03_coupler_sweep_qa/
```

---

## 能力映射 / Alignment with Vertical Coding Task Authoring

1. **真实垂类出题设计**：题目直接提炼自硅基集成光子学高频科研/工程痛点（波导网络组合优化、病态光谱反演、多源仿真器导出数据质检），拒绝脱离物理背景的泛化算法题。
2. **无歧义任务说明（`TASK.md`）**：对色散公式、单位换算（$\mu\text{m}$/$\text{nm}$/$\text{THz}$）、相关函数离散边界约定、JSON/NPZ Schema 与排序平局规则逐项精确定义，确保模型理解零歧义。
3. **Docker 可复现环境**：每道任务配备独立 `Dockerfile` 与锁版本 `requirements.txt`，并在 GitHub Actions 中实测容器构建、解法执行与容器内测试。
4. **客观自动化验证（`pytest`）**：结合独立物理公式复算、隐藏真值比对、无源性/非负性物理守恒校验及边界异常用例拦截，杜绝硬编码与脆弱校验。
5. **标准参考解法（`solution/solve.py`）**：提供结构清晰、向量化高效、全部通过 CI 校验的标准工程实现。

---

## 快速本地复现 / Quickstart

### 方式一：本地 Python 一键验证全部 3 道任务

```bash
pip install numpy==1.26.4 scipy==1.13.1 pytest==8.3.2
python scripts/run_all_benchmarks.py
```

### 方式二：Docker 容器端到端验证单道任务（以 Task 01 为例）

```bash
docker build -t bench-task01 tasks/task_01_peano_smatrix_opt
docker run --rm \
  -v "$(pwd)/tasks/task_01_peano_smatrix_opt/solution:/solution:ro" \
  -v "$(pwd)/tasks/task_01_peano_smatrix_opt/tests:/tests:ro" \
  bench-task01 \
  bash -lc "python /solution/solve.py && pytest -v /tests/test_outputs.py"
```
