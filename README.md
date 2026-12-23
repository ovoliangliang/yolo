# GVision 2.0 — 通用视觉检测与定位工作台

**状态：v2.0 已重构并实际运行验证（2026-12-23）。** 能力：YOLO11 检测/实例分割、自动场景路由、真实环境模拟、医学科研分割（非诊断）、ONNX 部署。本轮重点是工程结构与数据目录整理：桌面入口、服务层（SQLite 记录/复核、EDA、Bad Case 导出）、工具集和文档分层；所有数据统一归到 `data\`。

> 边界：合成 Mask mAP 近 1.0 只证明流程；NEU-DET/GC10-DET/MVTec AD 为公开数据衍生用法，不代表真实产线精度；MVTec AD 为 CC BY-NC-SA 4.0（非商业研究）；Kvasir-SEG 仅研究/教育、非诊断。**多模态 VLM（如 Qwen-VL）仅为后续想法，当前未实现，也没有调用任何在线 API。**

## 目录结构（数据统一归到 `data\`）

```text
<project-root>\
├─app.py                     # 唯一桌面入口：桌面窗口 / --self-test
├─start_gvision.bat          # 双击启动 app.py
├─requirements.txt
├─configs\
│  ├─gvision.yaml            # 测量/流程配置
│  └─datasets.yaml           # 数据集索引
├─gvision\                   # 产品代码
│  ├─核心算法：pipeline / preprocess / quality / geometry / matching / visualize / router
│  ├─services\               # SQLite 记录与复核、EDA、Bad Case 导出
│  └─ui\desktop_app.py       # Tkinter 桌面工作台
├─tools\                     # 24 个命令行工具（准备/预标注/校验/10轮训练/评估/ONNX）
├─tests\                     # unittest（19 项）
├─docs\                      # 16 份文档
├─data\
│  ├─datasets\
│  │  ├─industrial\          # NEU-DET、GC10-DET、MVTec AD（原始与 YOLO 版）
│  │  ├─synthetic\           # gvision_synth、sim_realistic
│  │  ├─medical\             # Kvasir-SEG、kvasir_seg_yolo、cvc_clinicdb_untrained
│  │  ├─custom_steel\        # 自定义钢材标注模板（neu_det、gc10_det）
│  │  └─downloads\           # 原始压缩包/下载记录/MVTec 原档
│  └─samples\                # 1154 张测试图 + annotated_previews 预览 + README.txt
├─models\                    # 已训练权重（桌面端自动场景路由 + 各领域模型）
├─reports\                   # 实验 JSON、EDA、日志、自检、SQLite 记录库
├─runs\                      # Ultralytics 训练输出
└─exports\                   # 导出的 Bad Case（人工复核后导出）
```

- 所有数据、样本、下载档都收在 **`data\`** 下；根目录的旧 `datasets\`、`sample_images\`、`未训练的\` 已移除。
- 原 `未训练的` CVC-ClinicDB 612 张外部医疗测试图现在在 `data\datasets\medical\cvc_clinicdb_untrained\`（`参考掩码\`、`README.txt`、manifest 均保留；未参与训练/评测）。
- 所有代码中的数据集/样本路径、data.yaml、文档链接已同步更新为 `data\...`；`data\datasets\*` 下共 10 个 data.yaml 的 `path` 已验证可指向 train 目录。
- `models`、`runs`、`reports`、`exports` 是产出资产，保留在根目录；`tools/` 中的 `ROOT` 仍指向 `<project-root>`。
- UI 继续用 Tkinter：已安装、离线运行、无新增依赖；Gradio / 多模态未使用或未实现。
- 截图可能仍显示早期版本号/菜单；运行以 `app.py` 为准。
- **Git 仓库不包含**：`data/`、`models/*.pt`、`models/*.onnx`、`models/pretrained/`、`runs/`、`reports/`、`exports/`、`gvision_env.local.bat`。这是为了避开数据集许可/医学图像隐私和体积；只提交代码、配置、文档、测试和 `docs/assets/` 安全预览。详见 [docs/16_Git发布与隐私说明](docs/16_Git发布与隐私说明.md)。
- 本地路径已清理；`start_gvision.bat` 通过 `GVISION_PYTHON` / 被忽略的 `gvision_env.local.bat` / PATH 查找 Python，不再写死本机路径。

## 桌面端一键启动

**双击 `start_gvision.bat`** 或执行：

```powershell
Set-Location <project-root>
& python app.py
# 带图片：--image "path\to\image.jpg"（默认 auto 自动识别场景）
# --mode 可选：auto（默认）/ composite / realistic / neu_det / gc10_det / mvtec_seg / medical_seg
& python app.py --self-test
```

- 桌面端仍支持打开图片、载入示例、切换场景方案、重新推理、保存标注图 + 同名 JSON。
- **数据菜单 → 记录与复核**：保存结果后自动写入本地 SQLite（`reports\gvision_records.db`），可标记“确认正确 / 误报 / 漏检 / 错例 / 忽略”并填写备注。
- **数据菜单 → 导出 Bad Case**：把误报/漏检/错例连同原图、标注图、记录 JSON 导出到 `exports\bad_cases_...`。**不会自动生成训练标签**；需人工复核后再用于训练。
- 无界面自检实际覆盖 7 个选项（auto + 6 个具体场景方案），结果写入 `reports\desktop\self_test.json`。

```powershell
# 记录与复核（命令行也可用）
& python -m gvision.services.db_manager list --limit 20
& python -m gvision.services.db_manager set --id 1 --review false_positive --note "反光误报"
& python -m gvision.services.data_export --out exports\bad_cases_review

# 数据 EDA（示例）
& python -m gvision.services.eda_analysis --data data\datasets\industrial\neu_det_yolo\data.yaml --out reports\eda\neu_det_yolo --title NEU-DET
& python -m gvision.services.eda_analysis --data data\datasets\industrial\gc10_det_yolo\data.yaml --out reports\eda\gc10_det_yolo --title GC10-DET
```

**测试图片库**：`data\samples\` 现有 1154 张原始测试图（顶层 11 张快速示例 + `real_NEU_DET` 269 + `real_GC10_DET` 459 + `real_MVTec_seg` 75 + `sim_realistic_hard` 240 + `medical_Kvasir_SEG` 100）；`annotated_previews\` 另有 7 张预览。原 `未训练的\` 已移到 `data\datasets\medical\cvc_clinicdb_untrained\`（CVC-ClinicDB 612 张 + 参考掩码，**未训练、非诊断**）。

**自定义钢材标注**：`data\datasets\custom_steel\{neu_det,gc10_det}` 模板已建好（`raw\`、`images/{train,val,test}`、`labels/{train,val,test}`、`classes.txt`、`data.yaml`）。推荐用 X-AnyLabeling 标注后导出 YOLO 格式；校验用 `tools\validate_custom_dataset.py`。详见 [docs/12_手工标注与10轮微调指南](docs/12_手工标注与10轮微调指南.md)。

README 后面的版本记录（v1.0–v1.4）仍然有效；仅代码/工具/入口/数据路径按 v2.0 更新。更多文件地图与操作见 [docs/13_v2.0_工程结构与部署](docs/13_v2.0_工程结构与部署.md)。

## v1.4 新增：统一入口的自动场景路由（默认）

- 默认 `auto`：ResNet18（ImageNet 冻结特征 + 线性头，160×160）先识别图像领域（realistic / neu_det / gc10_det / mvtec_seg / medical_seg），再调用该领域权重；**不是合并模型，也不是缺陷/诊断分类器**。
- 训练：每类 450 张 train（共 2250）；val 595、test 全量 1183 张（280/269/459/75/100）。**test Top-1 准确率 0.9932（8 个错误全部是 NEU↔GC10，且全部置信度 <0.80 被转人工）**；阈值 0.80 下 test 接受 1155/1183 张（97.6%），接受部分全部正确；val 接受 578 张，其中 1 个错误（接受准确率 99.83%）。置信度不足时只提示手动选择，不自动猜。
- 桌面端现有 7 个选项：1 个 auto + 6 个具体方案；`auto` 下“载入示例”轮换 6 个领域样本；自检 `auto → realistic (0.999)`，其余具体方案全部通过。结果中带 `auto_route`、`resolved_mode`，界面显示自动路由与域置信度。
- 未知黑图/随机噪声的域置信度 0.443/0.593，低于阈值被拒绝；但自动路由只适用于已支持的场景清单，未知图像仍可能被误归入已知域，必须保留手动覆盖，不能当安全关键决策。
- 详见 **[v1.4 自动场景路由说明](docs/11_自动场景路由说明.md)**；证据 `models/scene_router.pt`、`reports/router/router_summary.md`、`reports/router/router_metrics.json`。

## v1.3 新增：Kvasir-SEG 医学科研息肉分割（非诊断）

> **仅研究/教育演示，不是医疗器械、不是诊断工具，不能用于临床决策。** Kvasir-SEG 数据许可限非商业研究/教育用途；无患者 ID，使用随机图像级划分，未做临床验证。

- 数据：官方 Kvasir-SEG 1000 张结肠镜图 + 掩码（46.2MB，SHA256 `03b30e21…478f7`）；转 YOLO-seg 单类 `polyp`；随机 80/10/10 划分：**train 800 / val 100 / test 100**；实例 856/105/102；独立 test 100 图/102 实例。
- 模型：`yolo11n-seg.pt` 预训练，512、30 epochs、batch16、seed42，实际用时 266.4s；权重 `models/kvasir_seg_best.pt`，训练输出 `runs/segment/kvasir_seg_512`。
- 独立测试：**Mask P 0.934 / R 0.892 / mAP@0.5 0.929 / mAP@0.5:0.95 0.777**（Box mAP@0.5 0.951 / 0.788）；conf=0.25 时像素并集 **Dice 均值 0.8915（中位 0.9572，标准差 0.1744）、IoU 均值 0.8357**；100 张中 6 张 Dice<0.5，需人工看失败案例。
- 预测可视化：`reports/medical/kvasir_predictions.jpg`（绿线=GT掩码，红色=预测）；Dice 细节 `reports/medical/kvasir_dice_metrics.json`；数据卡 `data/datasets/medical/kvasir_seg_yolo/DATASET_CARD.md`。
- 桌面端新增第 6 场景方案 **`medical_seg`：“医学科研 · Kvasir-SEG 息肉分割（非诊断）”**；示例 `data/samples\11_medical_kvasir_polyp.jpg` 与 `data/samples\medical_Kvasir_SEG\` 100 张；自检输出 1 个候选区域（置信度 0.926），界面有“非诊断、非临床”警示。
- 完整来源/条款、掩码转换、指标、限制与命令见 **[v1.3 Kvasir 医学科研分割说明](docs/10_Kvasir医学科研分割说明.md)**。

## v1.2 新增：更多测试图片 + 真实环境模拟难条件

- 新增 `data/datasets/synthetic/sim_realistic`（**800 张：train 480 / val 80 / test 240**，det/seg 两视图）：在干净合成零件上模拟偏暖/偏冷光、亮度不均、眩光、软阴影、运动模糊、失焦、噪声、JPEG 压缩、欠曝、灰尘/纤维干扰；几何标签沿用原数据。**仍是合成零件，不是实拍图**。
- 旧检测模型零样本在难测集明显掉点：mAP@0.5-0.95 **0.7443（干净）→ 0.6303**，Recall 0.9965→0.8372；目标分割 Mask mAP@0.5-0.95 0.9837→0.9704。
- 在模拟难条件 train 上微调（仍用 GPU）后：**检测 mAP@0.5-0.95 0.6303→0.7379、Recall 0.8372→0.9761、mAP@0.5 0.9081→0.9870**；原干净 test 还从 0.7443 升到 **0.7744**（未出现明显遗忘）。**目标分割 Mask mAP@0.5-0.95 0.9704→0.9844**，干净 test 0.9837→0.9912。
- 新模型 `models/sim_det_best.pt` + `models/sim_seg_best.pt`；240 张模拟难测集端到端演示：状态 **240/240** 一致、目标 **720/720**、缺陷框 **552/552**，延迟均值 31.51ms / P50 30.18ms / P95 38.80ms（RTX 5060、batch=1、含质量/预处理/双模型/几何）。
- 桌面端新增模式 **“真实环境模拟 · 难条件（检测 + 分割 + 尺寸）”**（key=`realistic`）；`data/samples\` 增加 6 张顶层风格示例 + `sim_realistic_hard\` 240 张 + `annotated_previews\` 对比图。
- 完整说明、实际命令、逐项指标与限制见 **[v1.2 真实环境模拟数据说明](docs/09_真实环境模拟数据说明.md)**。

![真实环境模拟：同一图 6 种风格与实际预测](docs/assets/sim_realistic_predictions.jpg)

## v1.1 新增：真实缺陷分割 + 部署

### 真实 MVTec AD 四类别缺陷分割（metal_nut / pill / leather / wood）

- 来源：[MVTec AD 官方下载页](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)；四类压缩包共约 1.46GB，已下载并校验 SHA256（`data/datasets/downloads/mvtec/download_manifest.json`）；许可证 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
- 派生数据：`data/datasets/industrial/mvtec_seg_yolo`，官方 test 缺陷图+像素掩码转 YOLO 多边形，按（类别、缺陷类型）分层：**train 535 / val 75 / test 75**；缺陷实例 **450 / 105 / 89**；train 另含每类 50 张官方正常图做负样本。类别 id=对象类别，掩码=缺陷区域。**不是官方无监督异常检测协议**。
- 模型：`yolo11n-seg.pt` 预训练初始化，640、30 epochs、batch 8、seed 42、用时 291s，权重 `models/mvtec_seg_best.pt`、`models/mvtec_seg_best.onnx`（权重文件不随 Git 仓库分发）。

| MVTec 测试集（75 图 / 89 缺陷实例） | Mask P | Mask R | Mask mAP@0.5 | Mask mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| metal_nut | 0.676 | 0.736 | 0.646 | 0.486 |
| pill | 0.844 | 0.688 | 0.802 | 0.493 |
| leather | 0.718 | 0.765 | 0.788 | 0.414 |
| wood | 0.874 | 0.913 | 0.962 | 0.535 |
| **all** | **0.778** | **0.775** | **0.800** | **0.482** |

对照合成分割 Mask mAP@0.5=1.000 / 0.9837，真实数据降到 0.800 / 0.482，才是比较可信的真实难度。本地运行后可生成预测对比图（`reports/public/mvtec_test_predictions.jpg`，随数据/结果目录忽略，不随 Git 分发）。

### ONNX FP32 导出、一致性与延迟

- 新增安装：`onnx 1.24.0`、`onnxruntime 1.32.0`、**`onnxruntime-gpu 1.32.0`**（未升级 torch）。导出 5 个模型：合成检测/分割、NEU 检测、GC10 检测、MVTec 分割，ONNX 文件在 `models/*.onnx`，sidecar 元数据 `models/*.onnx.meta.json`。
- 一致性（实际用 CPUExecutionProvider 与 **CUDAExecutionProvider** 两套测试）：合成检测 mAP50-95 PyTorch .7443 → ONNX CPU .7399 / CUDA .7403；合成分割 Mask mAP50-95 .9837 → .9868 / .9868；NEU mAP50 .7617 → .7555 / .7558；GC10 mAP50 .6857 → .6712 / .6715；**MVTec 真实分割 Mask mAP50: PyTorch .7996 → ONNX CPU .8190 / CUDA .8190；mAP50-95: .4819 → CPU .4826 / CUDA .4809**。CPU 与 CUDA ONNX 几乎一致；与 PyTorch 非逐位相同，GC10 mAP50 低约 1.4pp 已如实记录。
- 延迟（Ultralytics `predict()` 端到端，batch=1，12 图×3 轮，预热 2 次，单位 ms，均值 / P50 / P95）：

| 模型 | PyTorch GPU | ONNX CUDA GPU | ONNX CPU | PyTorch CPU |
|---|---|---|---|---|
| 合成检测 S1 448 | 9.77 / 9.16 / 13.66 | **7.41 / 7.10 / 10.11** | 9.53 / 9.44 / 10.51 | 17.08 / 17.11 / 18.44 |
| 合成分割 S2 448 | 12.00 / 11.06 / 17.15 | **7.69 / 6.92 / 10.39** | 14.34 / 14.30 / 15.62 | 23.04 / 22.69 / 26.40 |
| NEU 检测 N1 448 | 9.62 / 9.04 / 13.10 | **6.42 / 5.93 / 8.79** | 10.37 / 10.38 / 11.22 | 17.60 / 17.61 / 19.35 |
| GC10 检测 640 | 10.60 / 10.25 / 14.13 | **9.91 / 9.78 / 13.14** | 22.27 / 21.10 / 30.55 | 19.35 / 19.10 / 21.22 |
| MVTec 分割 M0 640 | 15.09 / 13.21 / 23.83 | **12.64 / 12.25 / 16.82** | 27.98 / 27.47 / 30.79 | 37.16 / 36.60 / 40.43 |

**GPU 上 ONNX Runtime CUDAExecutionProvider 比 PyTorch GPU 更快**（Ultralytics 端到端均值，如 MVTec 分割 15.09→12.64ms、合成检测 9.77→7.41ms）；CPU 回退也多数比 PyTorch CPU 快（GC10 例外）。这是 RTX 5060 Laptop 的本机结果，不是 Jetson/工控机实测，也未做 FP16/INT8 量化或 TensorRT 引擎。

### 阈值分析（val 选阈值，test 只报告）

`tools/threshold_analysis.py` → `reports/threshold/threshold_summary.md`：

- NEU-DET：默认 0.25 的 test 汇总 F1 **0.712**；val 逐类阈值得到 **0.704**——阈值校准未提升（出现验证集过拟合/分布差异），如实保留。
- GC10-DET：默认 0.25 F1 **0.575**（P .616/R .540）；val 逐类阈值 F1 **0.603**（P .606/R .599）——有提升但 Precision 略降，小样本类阈值不稳定。例：welding_line F1 .488→.761，silk_spot .493→.459，crease 仍约 .11。

完整内容、逐类表、复现命令和限制见 **[v1.1 真实缺陷分割与 ONNX 部署](docs/07_v1.1_真实缺陷分割与ONNX部署.md)**。

---

## 数据总览（均为本项目实际使用）

| 数据 | 本项目划分（train/val/test） | 内容 | 出处/许可 |
|---|---|---|---|
| 合成通用零件 | 160 / 40 / 40 图 | 711 个目标实例、545 个缺陷框（scratch/stain/pit） | 本项目生成，seed=42 |
| NEU-DET 热轧钢带 | 1261 / 269 / 269 图；2987/577/619 框 | 6 类真实缺陷检测框 | Zenodo 16882077，CC-BY-4.0，加噪衍生版；本项目去重+主类分层重划分 |
| GC10-DET 钢材 | 1650 / 185 / 459 图；2585/272/706 框 | 10 类真实缺陷检测框 | Zenodo 16882077，CC-BY-4.0，加噪衍生版；原 val 作 test，原 train 90/10 分层 |
| MVTec AD 四类别 | 535 / 75 / 75 图；450/105/89 缺陷实例 | metal_nut、pill、leather、wood 的真实缺陷像素掩码 → YOLO-seg 多边形 | [官方下载](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)，CC BY-NC-SA 4.0；官方 test 再分层 + 200 张正常 train 图仅作训练负样本 |
| **真实环境模拟**（v1.2，`sim_realistic`） | **480 / 80 / 240 图**（det/seg 两视图） | 由合成零件叠加偏色/不均光/眩光/阴影/模糊/噪声/压缩/灰尘；test 240 张含 552 缺陷框、720 目标；几何标签沿用原数据 | 本项目派生；**仍是合成图，不是实拍**，见 docs/09 |
| **Kvasir-SEG（v1.3，医学科研）** | **800 / 100 / 100 图**；856/105/102 息肉实例 | 结肠镜图像息肉像素掩码 → YOLO-seg 单类 polyp（102 测试实例） | 官方 https://datasets.simula.no/kvasir-seg/ ；仅研究/教育、非商业；**不是诊断工具**；无患者 ID，随机图像级划分，见 docs/10 |

下载 URL/校验：NEU/GC10 见 `docs/06_实测结果与复盘.md` 第 2 节；MVTec 见 `docs/07` 第 2 节；Kvasir 见 docs/10。官方预训练权重 `yolo11n.pt`/`yolo11n-seg.pt` 来自 Ultralytics GitHub release v8.3.0。

## v1.0 检测/分割/端到端实测（保留）

| 实验 | 数据（test） | imgsz | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|
| 合成检测基线 S0 | gvision_synth，40 图/92 框 | 320 | 0.9793 | 0.9520 | 0.9915 | 0.6416 |
| 合成检测调优 S1 | 同上 | **448** | 0.9835 | **0.9965** | **0.9993** | **0.7443** |
| NEU-DET 基线 N0 | 269 图/619 框，6 类 | 320 | 0.6993 | 0.6936 | 0.7371 | 0.4189 |
| NEU-DET 调优 N1 | 同上 | **448** | 0.6632 | **0.7618** | **0.7617** | **0.4373** |
| GC10-DET 基线 G0 | 459 图/706 框，10 类 | 640 | 0.7054 | 0.6400 | 0.6857 | 0.3547 |

- **合成目标分割 S2**：Mask mAP@0.5 = 1.0000，Mask mAP@0.5:0.95 = 0.9837（仅合成数据，不能代表真实能力）。
- **调优对照（只改 imgsz 320→448）**：合成检测 mAP50-95 +0.1027、Recall +4.45pp；NEU-DET mAP50 +0.0246、Recall +6.82pp，但 Precision −3.61pp。NEU `crazing` AP@0.5 0.333→0.483；GC10 弱类为 inclusion / rolled_pit / crease / oil_spot / silk_spot。
- **端到端合成 test（40 张）**：状态判定 40/40 正确（TP_NG=35、TN_OK=5）；120/120 目标匹配；中心误差均值 0.577px，长/短边误差均值 1.061/1.188px，角度误差均值 0.280°（43 个细长目标），多边形 IoU 均值 0.973；含质量/预处理/两模型/几何的延迟 P50 31.45ms / P95 39.89ms（batch=1、RTX 5060 Laptop；演示延迟，不是部署保证）。
- **传统视觉**：板件 18.293×10.426mm（名义 18×10mm），角度 14.89°（名义 15°）；SIFT 45 内点、ORB 23 内点、模板 NCC=1.0000；Hough 12 线/4 圆（名义 2 环，有多余检测）；SURF 在当前 OpenCV 不可用，已记录。
- **环境/工具**：doctor 通过；17 项 unittest 全部通过；预标注小样本跑通；图像质量报表 160/160 pass（合成图过干净，仅说明流程）。

## 环境

| 项目 | 结果 |
|---|---|
| 解释器 | `python`，Python 3.11.18 |
| 核心包 | ultralytics 8.4.237、torch 2.13.0+cu132、torchvision 0.28.0+cu132、opencv-python 5.1.0.95、numpy 2.4.6、Pillow、PyYAML、matplotlib、pandas、tqdm |
| v1.1 新增 | onnx 1.24.0、onnxruntime 1.32.0、**onnxruntime-gpu 1.32.0**（CUDAExecutionProvider 已实测）、flatbuffers 26.12.11、ml_dtypes 0.7.0 |
| GPU | NVIDIA RTX 5060 Laptop，8151 MiB，CUDA 可用 |
| 未安装 | scipy、skimage、tensorrt、pytest；测试用标准库 unittest |
| 用户提到的 zhetian | 缺 torch/cv2/ultralytics，未使用、未改动 |

## 文档与证据

| 文档 | 内容 |
|---|---|
| [README.md](README.md) | 本页总览 |
| [01_需求与项目手册](docs/01_需求与项目手册.md) | 背景、需求、架构、选型理由、原理 |
| [02_数据与标注规范](docs/02_数据与标注规范.md) | 类别、标签格式、标注/复核规范 |
| [03_实验与调优计划](docs/03_实验与调优计划.md) | 实际实验记录、分辨率调优、限制 |
| [04_参考资料与数据资源](docs/04_参考资料与数据资源.md) | 官方文档、公开数据、论文 |
| [05_安装与操作手册](docs/05_安装与操作手册.md) | 实际复现命令、安装、排错 |
| [06_实测结果与复盘](docs/06_实测结果与复盘.md) | v1.0 全部实测/逐类/误差分析 |
| [07_v1.1_真实缺陷分割与ONNX部署](docs/07_v1.1_真实缺陷分割与ONNX部署.md) | v1.1 MVTec 分割、ONNX、阈值分析 |
| [08_桌面端使用说明](docs/08_桌面端使用说明.md) | **桌面端启动方式、界面、五种模式、快捷键与排错** |
| [09_真实环境模拟数据说明](docs/09_真实环境模拟数据说明.md) | v1.2 模拟难条件数据、微调对照、测试图库与限制 |
| [10_Kvasir医学科研分割说明](docs/10_Kvasir医学科研分割说明.md) | **v1.3 Kvasir-SEG 来源/条款、掩码转换、Mask mAP、Dice/IoU、非诊断边界、桌面端用法** |
| [11_自动场景路由说明](docs/11_自动场景路由说明.md) | **v1.4 统一入口 auto、ResNet18 域路由器、阈值/弃权、准确率与边界** |
| [12_手工标注与10轮微调指南](docs/12_手工标注与10轮微调指南.md) | **预标注→人工复核→加入 train→最多10轮微调→评估替换的完整命令** |
| [13_v2.0_工程结构与部署](docs/13_v2.0_工程结构与部署.md) | **v2.0 新目录结构、桌面 workbench、SQLite 复核、EDA、Bad Case 导出与边界** |
| [14_项目结构图](docs/14_项目结构图.md) | **v2.0 实际目录树、运行时数据流图、7 场景方案、边界** |
| [15_算法与模型清单](docs/15_算法与模型清单.md) | **当前实际算法栈、模型权重/指标、YOLO11/ResNet18/OpenCV 细节与未使用项** |
| [16_Git发布与隐私说明](docs/16_Git发布与隐私说明.md) | **Git 忽略清单、隐私/许可说明、本机路径清理、首次上传命令** |

**证据文件：**

- 测试指标：`reports/experiments/*_test.json`（+ `summary.md`）；MVTec：`M0_mvtec_seg_640_test.json`；ONNX：`reports/onnx/summary.md`、`*_onnx_test.json`、`benchmark.json`；阈值：`reports/threshold/threshold_analysis.json`、`threshold_summary.md`
- 训练：`runs/{detect,segment}/*/weights/best.pt`、`results.csv`、`args.yaml`；模型副本：`models/*.pt`、`models/*.onnx`、`*.onnx.meta.json`
- 可视化：`reports/traditional/*.png`、`reports/demo/*_pred.jpg`、`reports/public/{neu,gc10,mvtec}_test_predictions.jpg`、`reports/public/sim_realistic_predictions.jpg`、`reports/demo_realistic/*_pred.jpg`（240 张）
- 桌面端：启动器 `start_gvision.bat`、界面 `gvision/ui/desktop_app.py`、实际截图 `reports/desktop/desktop_screenshot.jpg`、自检 `reports/desktop/self_test*.json/jpg`、使用说明 `docs/08_桌面端使用说明.md`、**`data/samples/`（1154 张测试图 + 7 预览）**
- v1.2 实验：`reports/experiments/R0_*.json`（零样本）、`R1_*.json`（检测微调难测集）、`R2_*.json`（检测微调干净集）、`R3_*.json`（分割微调难测集）、`R4_*.json`（分割微调干净集）；`data/datasets/synthetic/sim_realistic/`；`models/sim_det_best.pt`、`models/sim_seg_best.pt`
- v1.3 医学：`reports/experiments/K0_kvasir_seg_512_test.json`、`reports/medical/kvasir_dice_metrics.json`、`reports/medical/kvasir_predictions.jpg`、`data/datasets/medical/kvasir_seg_yolo/`、`data/datasets/medical/Kvasir-SEG/`、`models/kvasir_seg_best.pt`、`runs/segment/kvasir_seg_512/`
- v1.4 自动路由：`models/scene_router.pt`、`gvision/router.py`、`tools/train_scene_router.py`、`reports/router/router_summary.md`、`reports/router/router_metrics.json`、`reports/logs/router_accept_check.log`、`reports/desktop/self_test.json`（7 个选项）
- 日志：`reports/logs/`；单测/医生：`reports/environment/`；数据卡：`data/datasets/**/DATASET_CARD.md`

**代码规模（v2.0）**：`app.py` 1 个统一桌面入口；`gvision/` 14 个 `.py`（8 个核心算法 + 4 个 services + 2 个 UI 包文件）；`tools/` 24 个可运行工具 + `__init__.py`；`tests/` 2 个测试文件，19 项 unittest（17 项核心 + 2 项服务层）。项目自身共 42 个 `.py`（不含 `data/datasets/downloads/` 的第三方镜像代码）。

## 已知限制（不要省略）

1. 公开真实数据均经过本项目或 Zenodo 的衍生处理（重划分/加噪/四品类），不能与论文结果直接比较；GC10 类别名 4–9 按常见公开顺序记录，0–3 做过样本核对。
2. MVTec AD 是四个类别的 **缺陷分割** 真实验证；不等同于布卷/布匹**目标实例分割**，后者仍仅合成数据。MVTec 许可是非商业研究，不用于医疗/临床。
3. 每个测试集规模有限、仅 seed=42 单次、没有多 seed 置信区间；GC10/MVTec 的弱类仍需针对性补数据/调优。
4. ONNX 为 FP32、静态输入、无融合 NMS；已实测 **ONNX Runtime CUDAExecutionProvider（RTX 5060）与 CPU**，CUDA 比 PyTorch GPU 端到端更快；**FP16/INT8 量化和 TensorRT 引擎仍未做**；ONNX 与 PyTorch 非逐位一致（GC10 mAP50 约 −1.4pp）；本机延迟不是 Jetson/工控机结果。
5. 真实相机、镜头、光源、手眼/平面标定、PLC/机器人联调均未做；`mm_per_px=0.1` 是合成假设，测量不是计量级结论。
6. Halcon 仅设计调研；SURF 在当前 OpenCV 不可用，未伪造结果。
7. v1.2 的 `sim_realistic` 仍是**合成零件加光照/相机退化**，不是实拍；240 张端到端状态/计数一致不代表真实产线精度；模型计数的缺陷数一致不等于每个缺陷框 IoU 全对（mAP50-95 0.7379）。
8. v1.3 Kvasir-SEG 仅医学科研/教育演示：**不是诊断、不是医疗器械、未做临床验证**；随机图像级划分（数据集无患者 ID，无法保证患者级隔离）；100 张 test 中 6 张 Dice<0.5；许可为非商业研究/教育，不能用于临床决策或商业用途。

下一轮若要继续：MVTec 错误样本分析 + ROI/更高分辨率或多 seed 稳健性；真实布匹/耗材图片自标注分割；医学分割失败案例复核/外部数据验证（仍只做科研、不做诊断）；在真正目标边缘设备上测试 FP16/INT8/TensorRT 与端到端集成。
