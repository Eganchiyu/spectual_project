# 项目整理归档日志

> 科研项目：CNN 谱分析（Spectral Analysis of Deep Networks）
> 整理时间：2026-08-11 15:39:36 (+08:00)
> 整理原则：**只做重命名与整理，未修改任何代码内容与逻辑**。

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

---

## 三、整理后结构（当前）

```
d:\Projects\spectual_project\
├── .idea\                            PyCharm 配置
├── PROJECT_ARCHIVE_LOG.md            本归档日志
├── Jacobian\                         Jacobian 谱分析实验（自包含，未改动）
│   ├── config.py / main.py / model.py / plotting.py / spectrum.py / trainer.py
│   ├── data\FashionMNIST\
│   └── jacobian_logs\20260222_201652\
├── spectual_project\                 当前主项目（代码位置未变）
│   ├── config.py / model.py / spectrum_analyzer.py / train_and_monitor.py
│   ├── GPUCode\
│   ├── scripts\
│   ├── data\                         数据集（唯一在用副本）
│   ├── spectral_logs\                17 个运行 = 原 10 个(20260222_*) + 合并 7 个(20260221_*)
│   ├── experiment_results\
│   └── project_for_ai.txt
└── _archive\                         归档区
    ├── data\                         重复数据集备份（145 MB）
    ├── spectual_project_legacy\      旧版代码快照（186 MB）
    ├── train_analyse.py              早期原型脚本
    └── train_data.py                 早期原型脚本
```

---

## 四、运行方式（与整理前完全一致，代码未改动）

| 实验 | 命令（在对应目录下执行） | 依赖的相对路径 |
|---|---|---|
| 主项目谱分析 | `cd spectual_project && python train_and_monitor.py` | `./data`、`experiment_results/` |
| GPU 版谱分析 | `cd spectual_project/GPUCode && python main.py` | `./data`、`SAVE_BASE`(Kaggle) |
| Jacobian 实验 | `cd Jacobian && python main.py` | `./data`、`jacobian_logs/` |

- 所有代码使用 CWD 相对路径，只要从各自目录运行即可，无需改动。
- 数据集若被删除，代码 `download=True` 会自动重新下载。

---

## 五、归档说明（按流程与进展）

1. **当前实验进展**：主项目 `spectual_project/spectral_logs/` 中 17 个运行按时间顺序记录实验流程
   （20260221_* 早期谱分析 → 20260222_* 谱演化/MP/有效秩/Jacobian 热图系列）。
2. **历史快照**：`_archive/spectual_project_legacy/` 保留旧版代码与结果，可追溯演进。
3. **后续归档建议**：新实验结果继续按 `spectral_logs/YYYYMMDD_HHMMSS_描述` 命名输出；
   定稿后可依据本日志将 `_archive/` 整体打包留存。
