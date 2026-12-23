# `models/` 当前权重清单

> 完整算法说明、训练方式、测试指标与边界见 `docs/15_算法与模型清单.md`。  
> 以下均为当前实际存在的权重；`*.onnx.meta.json` 是 ONNX 导出的旁注信息。

## 检测 / 分割权重

| 权重 | 用途 |
|---|---|
| `det_best.pt` | 合成干净零件检测：scratch / stain / pit（YOLO11n，imgsz 448） |
| `seg_best.pt` | 合成 target 实例分割（YOLO11n-seg，imgsz 448） |
| `sim_det_best.pt` | 真实环境模拟难条件检测（在 sim_realistic train 480 张上微调；imgsz 448） |
| `sim_seg_best.pt` | 真实环境模拟难条件目标分割（在 sim_realistic train 480 张上微调；imgsz 448） |
| `neu_det_best.pt` | NEU-DET 钢材 6 类缺陷检测（imgsz 448） |
| `gc10_det_best.pt` | GC10-DET 钢材 10 类缺陷检测（imgsz 640） |
| `mvtec_seg_best.pt` | MVTec AD metal_nut / pill / leather / wood 缺陷掩码分割（imgsz 640） |
| `kvasir_seg_best.pt` | Kvasir-SEG 息肉分割科研演示（imgsz 512；**非诊断、非临床**） |

## 场景路由

| 权重 | 用途 |
|---|---|
| `scene_router.pt` | ResNet18 域分类器（5 类领域），仅决定加载哪套场景权重；不是缺陷分类器 |

## ONNX

`det_best.onnx`、`seg_best.onnx`、`neu_det_best.onnx`、`gc10_det_best.onnx`、`mvtec_seg_best.onnx`（均为 FP32；`sim_*`、`kvasir_seg_best`、`scene_router` 未导出 ONNX）。

## 边界

- 合成掩码近满分仅证明流程，不代表真实能力；
- 钢材 NEU/GC10 当前指标仍有限（见 docs/15），不能当生产放行依据；
- MVTec AD 许可为非商业研究（CC BY-NC-SA 4.0）；
- Kvasir-SEG 仅研究/教育、非商业、非诊断；
- 没有焊道单类模型 / SteelBlastQC 数据（已按要求删除）。
