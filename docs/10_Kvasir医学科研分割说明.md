# GVision v1.3：Kvasir-SEG 医学科研息肉分割演示（非诊断）

> **重要声明（先读）**
>
> - 本项目新增的是 **医学科研/教育用途的图像分割演示**，**不是医疗器械，不是诊断工具，不提供任何诊断、筛查、良恶性或治疗建议，不能用于临床决策**。
> - Kvasir-SEG 的使用条款限 **研究和教育用途**，商业用途需事先书面许可。项目仅是公开数据上的算法验证，未经临床验证，未做患者级隔离，没有法规/伦理审批。
> - 医学图像可能包含设备叠加的检查日期/参数文字；桌面端在本机离线处理，不上传任何图像或结果。请勿把私人医疗影像随手上传到第三方服务。
> - 本演示只输出“图像上模型分割出的候选区域轮廓/置信度”，不预测疾病、不做分类诊断。

- 日期：2026-12-22
- 环境：`python`（torch 2.13.0+cu132、ultralytics 8.4.237、CUDA 可用；RTX 5060 Laptop）
- 证据：`data/datasets/medical/Kvasir-SEG/`（原始解压）、`data/datasets/medical/kvasir_seg_yolo/`（派生 YOLO 数据）、`runs/segment/kvasir_seg_512/`、`reports/experiments/K0_kvasir_seg_512_test.json`、`reports/medical/kvasir_dice_metrics.json`、`reports/medical/kvasir_predictions.jpg`、`reports/logs/train_kvasir_seg_512.log`、`reports/logs/eval_kvasir_dice.log`。

---

## 1. 数据：Kvasir-SEG

- 官方页面：https://datasets.simula.no/kvasir-seg/
- 下载地址：https://datasets.simula.no/downloads/kvasir-seg.zip
- 实际下载：`data/datasets/downloads/kvasir-seg.zip`，46,227,172 bytes；SHA256 `03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7`
- 内容：**1000 张结肠镜息肉图像 + 对应像素级二值掩码**（JPG），尺寸从约 332×487 到 1920×1072，共 333 种尺寸；所有 1000 张都有非空掩码。
- 条款（官方页原文摘要）：仅限研究和教育用途；未经事先书面许可不得商业使用；使用该数据集须引用其论文。引用：Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020（arXiv:1911.07069）。
- 项目提取到 `data/datasets/medical/Kvasir-SEG/images/`、`masks/`、`kavsir_bboxes.json`（原始文件；不修改）。

### 1.1 转成 YOLO-seg 数据（实际执行）

脚本：`tools/prepare_kvasir_seg.py`（seed=42）：

- 读每张掩码 → 阈值 `>127` → 提取外轮廓 → `approxPolyDP`（epsilon=max(1.0px, 0.0018×周长)）→ 归一化多边形，类别 `0 polyp`；只保留面积 ≥50px 的轮廓；
- 1000 张图按 **随机图像级 80/10/10** 划分：train 800 / val 100 / test 100；
- 输出 `data/datasets/medical/kvasir_seg_yolo/{images,labels}/{train,val,test}`、`data.yaml`、`preview_train.jpg`、`summary.json`、`DATASET_CARD.md`。

| split | 图像 | 多边形实例 | 多实例图 | 平均息肉面积占图比 |
|---|---:|---:|---:|---:|
| train | 800 | 856 | 42 | 15.03% |
| val | 100 | 105 | 4 | 17.95% |
| test | 100 | 102 | 2 | 14.52% |

**重要限制**：

- 该归档**没有患者 ID**，只能随机按图像划分；无法保证患者级隔离，可能存在同一患者图像泄漏，不能与论文中采用患者级/官方划分的数字直接比较。
- 掩码源为 JPG（有损压缩），阈值与多边形近似会引入边界误差。
- 这是“息肉区域分割”，**不是良恶性分类或疾病诊断**；不同医院/设备/人群的外部泛化未验证，也未做任何临床评价。

---

## 2. 模型训练 K0

- 初始化：`models/pretrained/yolo11n-seg.pt`（COCO 预训练，通用实例分割；不是医学专用基础模型）
- 任务：instance segmentation，单类 `polyp`；输入 512，epochs 30，batch 16，workers=2，seed=42，`amp=False`，默认增强，`deterministic=True`；实际 GPU 训练 **266.4s**（显存约 3.97GB）；权重 `runs/segment/kvasir_seg_512/weights/best.pt`，复制为 `models/kvasir_seg_best.pt`。
- 命令：`tools/train_yolo.py --task segment --model models/pretrained/yolo11n-seg.pt --data data/datasets/medical/kvasir_seg_yolo/data.yaml --name kvasir_seg_512 --imgsz 512 --epochs 30 --batch 16 --device 0 --workers 2 --seed 42`

### 2.1 测试集真实指标（`tools/evaluate_yolo.py --split test`）

| 指标 | Mask | Box |
|---|---:|---:|
| Precision | 0.9341 | 0.9341 |
| Recall | 0.8922 | 0.8922 |
| mAP@0.5 | **0.9288** | 0.9507 |
| mAP@0.5:0.95 | **0.7774** | 0.7877 |

验证集（val 100 图/105 实例）参考：Mask P 0.893 / R 0.905 / mAP50 0.939 / mAP50-95 0.747；Box mAP50 0.935 / 0.742。测试集 100 图 / 102 实例。

### 2.2 像素级 Dice/IoU（`tools/evaluate_kvasir_seg.py`，conf=0.25）

为了补充医学分割常用重叠指标，实际加载 `models/kvasir_seg_best.pt` 对 test 100 图预测，取所有预测掩码的并集与官方掩码（>127）比较（`reports/medical/kvasir_dice_metrics.json`）：

| 指标 | 均值 | 中位数 | 标准差 | P05 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|
| Dice（全图二值掩码并集） | **0.8915** | 0.9572 | 0.1744 | 0.4859 | 0.0000 | 0.9898 |
| IoU | **0.8357** | 0.9180 | 0.2025 | 0.3210 | 0.0000 | 0.9798 |

- 100 张中有 **6 张 Dice < 0.5**（明显失败）；均值 0.8915 与中位数 0.9572 差距说明少数 bad case 拉低均值。
- `empty_predictions=0` 表示每张都至少输出了候选掩码；Dice=0.0 的那张是预测位置/形状严重错误，不是无输出。需人工查看失败案例（见 `reports/medical/kvasir_predictions.jpg` 的部分示例）。
- 这些是**机器分割重叠指标**，不是临床敏感度/特异度、不是诊断准确率；不应当作医疗效果声明。

可视化：`reports/medical/kvasir_predictions.jpg`（绿线=官方掩码边界，红色半透明/红线=模型预测；示例图来自测试集）。数据预览：`data/datasets/medical/kvasir_seg_yolo/preview_train.jpg`。

---

## 3. 桌面端第 6 个场景方案：医学科研分割

桌面端增加 `medical_seg`（显示名 **“医学科研 · Kvasir-SEG 息肉分割（非诊断）”**），自动加载 `models/kvasir_seg_best.pt`，输入 512。

- `--self-test` 已实际跑通全部 **6 个场景方案**；medical_seg 示例 `cju7ajnbo1gvm098749rdouk0.jpg`（626×546）输出“分割出 1 个息肉候选区域（科研演示）”，置信度 0.926，非首次推理约 0.12–0.18s。
- 输出：掩码轮廓、置信度、面积、bbox、耗时；右侧顶部会用黄色提示“仅研究/教育演示，不是诊断，不能用于临床决策”；不做良恶性判断。
- 可测试图片：顶层 `data/samples\11_medical_kvasir_polyp.jpg`，或 `data/samples\medical_Kvasir_SEG\` 中 100 张测试图；预览对比 `data/samples\annotated_previews\kvasir_predictions.jpg`。
- 操作：双击 `start_gvision.bat` → 场景方案选择 **“医学科研 · Kvasir-SEG 息肉分割（非诊断）”** → 打开图片/载入示例。
- **只在本机离线处理**：程序不会上传任何图像/结果。请勿把私人医疗数据放到不可信位置或第三方网站。

### 为什么工作模式/场景方案需要分开

桌面端下拉菜单不是给缺陷分类的类别，而是选择**已按某个领域训练好的权重、阈值、解码/显示规则**：钢材缺陷、MVTec 外观缺陷、合成零件、医学科研图像的特征分布、类别和输出含义完全不同。统一的是采集/预处理/结果结构/界面/文档，分开的是每个领域的权重与阈值；这在工业视觉里相当于按产品/工位维护“配方”。一套权重不可能同时可靠识别钢材裂纹、药片缺陷和息肉；如果强行做统一类别，模型既没有足够共享语义，也会掩盖医学数据本该单独声明的风险与边界。

---

## 4. 复现命令（本次实际执行）

```powershell
Set-Location <project-root>
$PY = "python"

# 下载（已执行，可断点重试；若失败可手动打开 URL 保存到同一路径）
& curl.exe -L --fail --retry 4 -o data\datasets\downloads\kvasir-seg.zip "https://datasets.simula.no/downloads/kvasir-seg.zip"
Get-FileHash data\datasets\downloads\kvasir-seg.zip -Algorithm SHA256

# 转 YOLO-seg 数据
& $PY tools\prepare_kvasir_seg.py

# 训练（初始化 COCO 预训练 yolo11n-seg.pt）
& $PY tools\train_yolo.py --task segment --model models\pretrained\yolo11n-seg.pt --data data\datasets\medical\kvasir_seg_yolo\data.yaml --name kvasir_seg_512 --imgsz 512 --epochs 30 --batch 16 --device 0 --workers 2 --seed 42
Copy-Item runs\segment\kvasir_seg_512\weights\best.pt models\kvasir_seg_best.pt -Force

# 测试集指标 + Dice/IoU/可视化
& $PY tools\evaluate_yolo.py --weights runs\segment\kvasir_seg_512\weights\best.pt --data data\datasets\medical\kvasir_seg_yolo\data.yaml --split test --imgsz 512 --batch 16 --device 0 --workers 0 --name kvasir_seg_512_test --out reports\experiments\K0_kvasir_seg_512_test.json
& $PY tools\evaluate_kvasir_seg.py

# 桌面端六模式自检
& $PY gvision\ui\desktop_app.py --self-test
```

如果下载失败：浏览器打开 `https://datasets.simula.no/downloads/kvasir-seg.zip`，保存为 `data\datasets\downloads\kvasir-seg.zip`，核对 SHA256 后再运行 `prepare_kvasir_seg.py`。该官方站点证书链在部分工具中会报验证问题，但本次 curl 下载与内容校验成功。

---

## 5. 边界/下一步

**已经实际完成**：Kvasir-SEG 公开数据下载校验 → 1000 图/掩码转 YOLO-seg → 800/100/100 划分 → YOLO11n-seg 512/30ep 训练 → 独立 test Mask mAP@0.5 0.9288/mAP50-95 0.7774、Dice 均值 0.8915 → 桌面端第 6 场景方案 + 示例图片 + `--self-test` 通过。

**不能声称/仍未做**：

- 不是诊断、不是医疗器械、没有临床验证、没有伦理审批、没有患者级划分（数据集无患者 ID）；Kvasir-SEG 仅非商业研究/教育许可。
- 未做多中心外部验证、不同内镜设备泛化、图片质量分层、病灶大小分层、医生读者研究；
- 没有 FP16/INT8/TensorRT 医学模型导出（本轮未做）；
- 6 张 Dice<0.5 的失败案例尚未详细归因；不宜只报告均值。
- 医学图像请在合规环境本地处理；本次仅在公开数据集上加载、不联网上传。

若继续完善医学方向，优先级应是：失败案例复核与 Dice 分布、患者级/官方划分数据核对、外部数据集验证和明确的非诊断声明；**不能用本演示输出任何临床建议**。
