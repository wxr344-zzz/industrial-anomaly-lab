# 工业异常检测实验室

[![Check published results](https://github.com/wxr344-zzz/industrial-anomaly-lab/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/wxr344-zzz/industrial-anomaly-lab/actions/workflows/checks.yml)

[English](README.md) · [下载单文件演示](https://github.com/wxr344-zzz/industrial-anomaly-lab/releases/latest/download/IndustrialAnomalyLab.html) · [两类产品的评测记录](reports/benchmarks)

下载上方独立 HTML 文件后直接用浏览器打开。也可以下载仓库压缩包并解压，双击 `demo/index.html` 即可试用。切换模型、调整阈值，观察整批瓶口样本的误报与漏检如何变化。页面使用已保存的预测和热力图，支持离线中英文切换。用 Python 3.11 运行 `python scripts/package_release.py` 可生成独立分享文件 `IndustrialAnomalyLab.html`。

## 圆心对齐的效果能否重复

对同一批 20 张正常瓶口和 63 张缺陷图分别施加 5 组模拟扰动。种子为 42 至 46，每轴平移最多 15 像素（按 224 网格计），旋转最多 10°。所有变体共用相同模型权重与阈值。演示页重放第 42 号种子对应的样例。

| 模型 | 100 次正常测试的误报数（对齐前 → 后） | 315 次缺陷测试的漏检数（对齐前 → 后） |
|---|---:|---:|
| PatchCore | 78 → 18 | 0 → 0 |
| PaDiM | 97 → 8 | 0 → 11 |

先对每张正常原图的五组结果求平均，再按原图做 10,000 次配对自助抽样。PatchCore 的误报率平均下降 60 个百分点，95% 区间为 49 至 70 个百分点。结果仅描述这些原图及模拟条件。[各组计数与区间](reports/inspection/motion_summary.json) · [逐图记录](reports/inspection/motion.csv)

## 两类产品的独立训练与评测

| 类别 | 模型 | 拟合 / 校准 | 图像 AUROC | 误报 | 漏检 |
|---|---|---:|---:|---:|---:|
| 瓶口 | PatchCore | 167 / 42 | 1.0000 | 0 / 20 | 0 / 63 |
| 瓶口 | PaDiM | 167 / 42 | 0.9952 | 1 / 20 | 2 / 63 |
| 金属螺母 | PatchCore | 176 / 44 | 0.9873 | 4 / 22 | 3 / 93 |
| 金属螺母 | PaDiM | 176 / 44 | 0.9242 | 6 / 22 | 9 / 93 |

两类均用原图、224 输入和各自的正常校准阈值。几何对齐与交互演示只针对瓶口。首次在项目目录执行以下 PowerShell 命令即可复现螺母实验。

```powershell
.\setup.ps1 -SkipData
.\.venv\Scripts\python.exe scripts/download_data.py --category metal_nut
.\.venv\Scripts\python.exe scripts/benchmark.py --category metal_nut
```

使用自有图片时，在 `data/my_part/` 下准备 `train/good/`、`test/good/` 和 `test/scratch/` 等缺陷目录，再把评测命令中的类别换成 `my_part`。训练集至少需要 10 张互不重复的正常图。图像级评测支持 PNG、JPEG、BMP，无需轮廓标注。结果写到 `reports/benchmarks/my_part/results.json`。自有类别的图片和结果都不会进入开源压缩包。

## 瓶口单组演示与原始实验


瓶口出现破损或污染时，系统给出异常分数和热力图。使用公开样例时，可以叠加人工轮廓，检查模型最关注的位置是否真的落在缺陷上。项目基于 Anomalib 的 PatchCore 和 PaDiM，工程与实验工作包括数据审计、独立阈值校准、欠曝光校正、分辨率对照和本地交互演示。

## 固定种子 42 的复核演示

![四个真实页面状态的 30 秒复核演示](reports/inspection/demo.gif)

在 83 张图上复现同一组平移和旋转，PatchCore 224 的正常品误报由原图 0/20 升到 16/20。利用瓶口外轮廓估计圆心并对齐后，误报降到 2/20，63 张缺陷仍全部检出。PaDiM 的误报从 19/20 降到 1/20，同时漏检从 0 张增至 3 张。对齐作为可选项，保留瓶口中心区域。

区域级评测给出另一种视角。原图上的 AUPRO@0.30 为 PatchCore 0.9294、PaDiM 0.9502。污染 015 的 PatchCore 候选区覆盖全部标注，同时误标 27.3% 的非缺陷像素，IoU 只有 0.138。复核界面同时显示候选框、面积和整图报警优先级。演示 GIF 采用 MVTec AD 图像与标注的衍生画面，沿用 CC BY-NC-SA 4.0 许可。

在 RTX 4060 Laptop GPU 上，单张文件解码到叠加图 PNG 编码的 PyTorch 中位数是 57.1 ms，采用无损快速编码后为 54.6 ms。两种 ONNX 特征引擎均已实测，精度与分阶段耗时见[完整对照与复现命令](reports/inspection/README.md)。项目默认使用 PyTorch。

## 本机演示

在已有环境和模型的项目目录双击 `start.cmd`，打开 [本地演示](http://127.0.0.1:8501)。选择 PatchCore 和污染样例 `contamination / 001.png`，展开“核对人工标注与模型定位”，切换 224 和 320。两种配置都报异常，只有 224 的最高分点落入人工轮廓。

![三个污染样例在两种输入分辨率下的预测。绿色为人工标注，黄色为定位峰值。](reports/resolution/cases.png)

图像与人工标注来自 MVTec Software GmbH 的 MVTec AD。此图添加了模型预测和轮廓，沿用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

## 实测结果

以下结果使用同一组 83 张公开测试图，每种配置分别用相同的 42 张正常校准图确定阈值。两种输入尺寸的异常图都映射到 224 × 224 网格后与标注比较。“污染 AP”为逐图像素平均精度在 21 张污染图上的均值。“峰值命中”指最高分像素落入人工缺陷标注。延迟为本机 RTX 4060 Laptop GPU 预热后单图前向耗时的中位数，排除解码、预处理与页面渲染。

| 模型 | 输入 | 正常误报 / 20 | 缺陷漏检 / 63 | 污染 AP | 污染峰值命中 | 前向耗时 |
|---|---|---:|---:|---:|---:|---:|
| PatchCore | 224 | 0 | 0 | 0.7854 | 20/21 | 24.5 ms |
| PatchCore | 320 | 0 | 0 | 0.7889 | 18/21 | 34.7 ms |
| PaDiM | 224 | 1 | 2 | 0.7366 | 17/21 | 19.0 ms |
| PaDiM | 320 | 1 | 3 | 0.7215 | 17/21 | 34.5 ms |

默认配置采用 PatchCore 224。320 的污染 AP 平均高 0.0035，按图配对自助抽样的 95% 区间为 [−0.0220, +0.0279]。当前样本上难以确认这点收益，而 224 实测更快，峰值多命中两张。[逐图结果](reports/resolution/predictions.csv) · [案例与区间](reports/resolution/README.md)

**光照扰动实验**使用白色背景四角估计欠曝光校正增益。把亮度模拟为原图的 80% 后，PatchCore 224 在另行划分、重新拟合模型的 40 张留出正常图上，校正前后误报由 5 张降至 3 张。在官方测试集同样的扰动下，20 张正常图的误报由 2 张降至 0 张，63 张缺陷图的漏检均为 0。实验中 PaDiM 的误报与漏检计数没有变化。此校正面向居中、白背景的瓶口照片。[配对结果](reports/lighting/comparison.csv)

## 数据与模型

- 数据来自 MVTec AD 的 bottle 类别。209 张正常训练图按种子 42 拆为 167 张拟合图和 42 张校准图，清单保存在 [split.json](reports/split.json)。每种配置单独取正常校准分数的第 95 百分位（higher），分数严格超过阈值即报警。
- 公开测试集有 20 张正常图、63 张缺陷图，其中大破损 20 张、小破损 22 张、污染 21 张。这批样本用于配置比较和失败分析，未参与权重拟合和阈值校准。尚无新批次或新机位实拍样本的外部验证。
- 两种算法均复用 Anomalib 2.2.0 和 ImageNet 预训练 ResNet18。PatchCore 从 layer2、layer3 抽取特征并构建 1% 核心集。PaDiM 从 layer1 至 layer3 抽取特征，保留 100 维估计高斯分布。具体实现在 [模型与推理](src/core.py) 和 [拟合与校准](scripts/experiment.py)。
- 下载脚本固定镜像版本并校验对象哈希，审计脚本检查 SHA-256、图像解码与逐字节重复。数据来自 [MVTec 官方](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)，下载使用 [Hugging Face 镜像](https://huggingface.co/datasets/foersben/mvtec-ad/tree/c75b39616f84db43677bcc8228caaafaf5096d7f/bottle)。

## 从源码复现

本机使用 Windows、Python 3.11、PyTorch 2.6 和 CUDA 12.4 版 PyTorch。首次安装、下载数据与获取 ImageNet 权重需要联网。在项目根目录的 PowerShell 中依次执行以下命令。安装脚本在本项目创建虚拟环境，数据、权重和实验文件分别保存在 `data`、`models`、`reports`。

```powershell
.\setup.ps1
.\.venv\Scripts\python.exe scripts/audit_data.py
.\train.ps1
.\.venv\Scripts\python.exe scripts/evaluate_lighting.py
.\.venv\Scripts\python.exe scripts/resolution_study.py
.\.venv\Scripts\python.exe scripts/review_resolution.py
.\.venv\Scripts\python.exe scripts/study_geometry.py
.\.venv\Scripts\python.exe scripts/repeat_motion.py
.\.venv\Scripts\python.exe scripts/check_inspection.py
.\.venv\Scripts\python.exe scripts/verify.py
.\.venv\Scripts\python.exe scripts/check_resolution.py
.\launch.ps1
```

如 PowerShell 阻止本地脚本，可以用 `powershell -ExecutionPolicy Bypass -File .\setup.ps1` 的形式仅对该次运行执行脚本。基线训练生成 224 权重，分辨率实验另外训练 320 权重。验证脚本检查数据划分、权重回载、页面交互，以及四组共 332 条预测与汇总的一致性。[完整实验说明](reports/inspection/README.md)

## 来源与许可

项目代码采用 [MIT](LICENSE)。模型实现来自 [Anomalib](https://github.com/open-edge-platform/anomalib)，算法分别来自 [PatchCore](https://arxiv.org/abs/2106.08265) 和 [PaDiM](https://arxiv.org/abs/2011.08785)。数据与案例图遵循 MVTec AD 的非商业许可，预训练权重与第三方依赖保留各自许可。

