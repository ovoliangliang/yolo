# Git 发布与隐私 / 数据许可说明

- 日期：2026-12-23
- 目标：把 GVision 代码和文档安全地传到 Git；不把本机路径、模型权重、原始数据、运行结果或受限制的数据集传上去。

## 1. Git 不提交的内容（已写入 `.gitignore`）

| 路径 | 原因 |
|---|---|
| `data/` | 6.8GB+ 数据；包含公开数据衍生版、MVTec（CC BY-NC-SA 4.0 非商业）、Kvasir-SEG（研究/教育、非商业）、CVC-ClinicDB（研究/教育、含医学图像）、样本图等。**不应随代码仓库公开分发**。 |
| `models/*.pt`、`models/*.onnx`、`models/pretrained/` | 权重体积大；部分权重训练用了非商业研究数据（MVTec/Kvasir），公开再分发有许可问题。 |
| `models/*.onnx.meta.json` | 导出元数据里含本地路径，且对应 ONNX 不在仓库中；一并忽略。 |
| `runs/` | 训练输出/checkpoint/日志，体积大且含本地路径。 |
| `reports/` | 实验结果、可视化、日志、SQLite 复核库、自检输出；可能含医疗数据示例、本地路径。 |
| `exports/` | 人工复核 Bad Case 导出，可能含原图/标注图。 |
| `gvision_env.local.bat`、`.env`、`*.local` | 本机 Python 路径 / 环境私有配置。 |

**仍会保留在仓库里的：** 代码、配置、文档、测试、`models/README.md`、`docs/assets/` 下两张安全图片（合成数据预测预览 + 桌面截图）、`requirements.txt`、`start_gvision.bat`、`gvision_env.local.example.bat`。

## 2. 已做的本地路径清理

- 从 README/docs/code 中移除了项目根目录、本机 Python 解释器路径等绝对路径；
- 文档里的路径改为 `<project-root>` 或相对项目根的路径；
- README 中失效的本地 reports 链接已移除/改为说明；合成预测预览图复制到 `docs/assets/`；
- `start_gvision.bat` 不再写死本机 Python 路径：
  - 优先读取环境变量 `GVISION_PYTHON`；
  - 读取本机忽略文件 `gvision_env.local.bat`；
  - 否则尝试 PATH 中的 `py` / `python`；找不到会给出清晰提示；
- **本机的** `gvision_env.local.bat` 已生成（里面有本机解释器路径），被 `.gitignore` 忽略，**不会进 Git**；
- 公开示例 `gvision_env.local.example.bat` 只有 `%USERPROFILE%` 占位符，没有个人用户名/路径；
- 扫描了可能被 Git 跟踪的文本文件：未发现本机用户名、邮箱、API key/token；没有残留项目根路径或本机环境路径。

## 3. 当前仓库应该包含/不包含的数量级

- 跟踪文件：约 70–80 个文本/文档/两张预览图；代码自身约 42 个 `.py`（不含 `data/` 下的镜像代码）。
- 不跟踪：`data/`（含数千张图片/掩码/下载档）、`runs/`、`reports/`、`exports/`、所有 `.pt/.onnx`。
- 仓库体积应该在 **几 MB 以内**，可以使用普通 GitHub 仓库，不需要 Git LFS。
- 如果以后确实要公开权重或数据：先核对每个数据集许可证（尤其是 MVTec/Kvasir/CVC），再用 Release / Git LFS / 数据托管页面，**不要直接 `git add` 整个目录**。

## 4. 首次上传命令

```powershell
Set-Location <project-root>
git init -b main
git add .
git status
git commit -m "GVision v2.0: vision detection toolkit with desktop app, docs, and workflow services"
git remote add origin https://github.com/<your-account>/<your-repo>.git
git push -u origin main
```

> 上传前请先用 `git status --short` 看一遍；正常应只看到 `app.py`、`gvision/`、`tools/`、`tests/`、`docs/`、`configs/`、`README.md`、`requirements.txt`、`start_gvision.bat`、`gvision_env.local.example.bat`、`models/README.md` 等，**不应出现 data/、models/*.pt、reports/、runs/、gvision_env.local.bat**。

## 5. 本机桌面端如何继续运行

`start_gvision.bat` 已改，可在本机照常双击（它会读取被忽略的 `gvision_env.local.bat`）。  
别人克隆仓库后：

1. 建一个含 ultralytics / opencv / PyTorch 等依赖的环境；
2. 把 `gvision_env.local.example.bat` 复制为 `gvision_env.local.bat`，改成自己的 Python 路径（或用 `set GVISION_PYTHON=...`）；
3. 自己准备权重和测试图片（`models/`、`data/` 不在仓库里），再运行 `app.py`。

## 6. 数据/医学内容边界（必须保留）

- **MVTec AD**：CC BY-NC-SA 4.0，仅非商业研究/教育；
- **Kvasir-SEG**：研究/教育用途、非商业；不是诊断、非临床；图像可能含检查日期/设备信息；
- **CVC-ClinicDB**：研究/教育用途、禁止商业；外部未训练测试集，未用于训练/评测；
- **NEU-DET / GC10-DET**：公开数据衍生加噪版，需保留原始署名与许可；
- 任何医学数据/权重**不要直接公开上传**到 GitHub；本仓库只保留说明文档，不包含图像和权重。
- 若以后要公开数据集或训练权重，请单独做许可审查和脱敏。
