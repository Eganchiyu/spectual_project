# 项目整理归档日志

> 科研项目：CNN 谱分析（Spectral Analysis of Deep Networks）
> 整理时间：2026-08-11 15:39:36 (+08:00)
> 合并时间：2026-08-11 16:09 (+08:00)（第二期：统一管线合并）
> 整理原则：只做重命名与整理，未修改任何代码内容与逻辑；第二期按需求新增统一训练管线（新增文件，不改动既有代码逻辑）。

---

## 一、整理前结构（2026-08-11 整理前）

```
d:\Projects\spectual_project\                        (总大小约 607 MB)
├── .idea\                            PyCharm 配置
├── data\                             重复数据集 FashionMNIST + MNIST (145.3 MB)
├── spectral_logs\                    7 个旧版运行结果 (4.2 MB / 262 文件)
├── Jacobian\                         Jacobian 谱分析实验（自包含）
│   ├── config.py / main.py / model.py / plotting.py / spectrum.py / trainer.py
│   ├── data\FashionMNIST\
│   └── jacobian_logs\20260222_201652\
├── spectual_project\                 当前主项目
│   ├── config.py / model.py / spectrum_analyzer.py / train_and_monitor.py
│   ├── GPUCode\                       (config.py / main.py / spectrum_analyzer.py)
│   ├── scripts\flatten_project_codes.py
│   ├── data\                         数据集副本 (145 MB)
│   ├── spectral_logs\                10 个运行 (20260222_*)
│   ├── experiment_results\20260407_111311\
│   ├── __pycache__\
│   └── project_for_ai.txt
├── spectual_project_legacy\          旧版代码快照 (186.4 MB)
└── train_analyse.py / train_data.py  早期原型脚本（根目录入口）
```

---

## 二、整理动作记录

| 时间 (+08:00) | 动作 | 说明 |
|---|---|---|
| 2026-08-11 15:38 | 创建 `_archive/` 目录 | 用于集中归档非活跃内容 |
| 2026-08-11 15:38 | 移动 `data/` → `_archive/data/` | 根目录重复数据集（与主项目 data/ 完全相同），归档保留 |
| 2026-08-11 15:38 | 移动 `spectual_project_legacy/` → `_archive/spectual_project_legacy/` | 旧版代码快照归档备份 |
| 2026-08-11 15:38 | 移动 `train_analyse.py`、`train_data.py` → `_archive/` | 早期原型脚本（已被主项目 train_and_monitor.py 取代） |
| 2026-08-11 15:38 | 合并根目录 `spectral_logs/`（7 个 20260221_* 运行）→ `spectual_project/spectral_logs/` | 全部实验结果集中管理，无重名冲突 |
| 2026-08-11 15:38 | 删除根目录空 `spectral_logs/` 目录 | 合并完成后清理 |
| 2026-08-11 15:38 | 重命名 `20260221_121513_fasionMNIST` → `20260221_121513_FashionMNIST` | 修正拼写错误 |
| 2026-08-11 15:39 | 删除 `__pycache__` 缓存（3 处 / 13 个 .pyc 文件） | 可再生成 |

### 第二期（2026-08-11 16:09）：统一管线合并

| 时间 (+08:00) | 动作 | 说明 |
|---|---|---|
| 2026-08-11 16:09 | 复制 `Jacobian/spectrum.py`、`plotting.py` → `spectual_project/jacobian/` | Jacobian 埋点工具并入主项目（内容未改动） |
| 2026-08-11 16:09 | 新增 `spectual_project/train_unified.py` | 统一管线：一个模型，同时启用谱分析（每100步）+ Jacobian（每轮）两组埋点，结果统一存 `experiment_results/<时间戳>/` |
| 2026-08-11 16:09 | 移动 `Jacobian/` → `_archive/jacobian/` | 原独立实验整体归档（完整保留，含 data 与 jacobian_logs） |
| 2026-08-11 16:10 | 烟雾测试（1 轮）验证统一管线 | 通过：输出 training_dynamics.jpg / metrics_data.csv / kernel_importance_epoch00.png / class0_kernel_maps_epoch00.png / effrank_vs_acc.png / singular_values_evolution.png |
| 2026-08-11 16:28 | 清理烟雾测试产生的临时结果目录 | 保留正式结果 20260407_111311 |

---

## 三、整理后结构（当前）

```
d:\Projects\spectual_project\
├── .idea\                            PyCharm 配置
├── .gitignore
├── PROJECT_ARCHIVE_LOG.md            本归档日志
├── spectual_project\                 当前主项目（统一管线）
│   ├── config.py / model.py / spectrum_analyzer.py / train_and_monitor.py
│   ├── train_unified.py              统一训练管线（主入口，谱分析 + Jacobian 埋点）
│   ├── jacobian\                     Jacobian 埋点工具（spectrum.py / plotting.py）
│   ├── GPUCode\
│   ├── scripts\
│   ├── data\                         数据集（唯一在用副本）
│   ├── spectral_logs\                17 个运行 = 原 10 个(20260222_*) + 合并 7 个(20260221_*)
│   ├── experiment_results\           统一结果输出（metrics_data.csv、training_dynamics.jpg、Jacobian 图）
│   └── project_for_ai.txt
└── _archive\                         归档区
    ├── data\                         重复数据集备份（145 MB）
    ├── spectual_project_legacy\      旧版代码快照（186 MB）
    ├── jacobian\                     原 Jacobian 独立实验完整快照（含 data、jacobian_logs）
    ├── train_analyse.py              早期原型脚本
    └── train_data.py                 早期原型脚本
```

---

## 四、运行方式

| 实验 | 命令（在对应目录下执行） | 依赖的相对路径 |
|---|---|---|
| **统一管线（推荐主入口）** | `cd spectual_project && python train_unified.py` | `./data`、`experiment_results/` |
| 谱分析（原主入口） | `cd spectual_project && python train_and_monitor.py` | `./data`、`experiment_results/` |
| GPU 版谱分析 | `cd spectual_project/GPUCode && python main.py` | `./data`、`SAVE_BASE`(Kaggle) |
| 原 Jacobian 独立实验（已归档） | `cd _archive/jacobian && python main.py` | `./data`、`jacobian_logs/` |

- 统一管线 `train_unified.py` 输出到一个时间戳目录 `experiment_results/YYYYMMDD_HHMMSS/`，包含：谱分析（training_dynamics.jpg、metrics_data.csv）与 Jacobian 分析（kernel_importance_epochNN.png、class0_kernel_maps_epochNN.png、effrank_vs_acc.png、singular_values_evolution.png）。
- 所有代码使用 CWD 相对路径，只要从各自目录运行即可，无需改动。
- 数据集若被删除，代码 `download=True` 会自动重新下载。

---

## 五、归档说明（按流程与进展）

1. **当前实验进展**：主项目 `spectual_project/spectral_logs/` 中 17 个运行按时间顺序记录实验流程
   （20260221_* 早期谱分析 → 20260222_* 谱演化/MP/有效秩/Jacobian 热图系列）。
2. **统一管线**：`spectual_project/train_unified.py` 一次训练同时产出谱分析与 Jacobian 两组埋点数据，
   后续实验统一使用该入口，结果集中在 `spectual_project/experiment_results/`。
3. **历史快照**：`_archive/spectual_project_legacy/` 保留旧版代码，`_archive/jacobian/` 保留原 Jacobian 独立实验完整快照，可追溯演进。
4. **后续归档建议**：新实验结果继续按 `experiment_results/YYYYMMDD_HHMMSS/` 与 `spectral_logs/YYYYMMDD_HHMMSS_描述` 命名输出；
   定稿后可依据本日志将 `_archive/` 整体打包留存。
