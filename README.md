# Industrial Anomaly Lab

[![Check published results](https://github.com/wxr344-zzz/industrial-anomaly-lab/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/wxr344-zzz/industrial-anomaly-lab/actions/workflows/checks.yml)

[简体中文](README.zh-CN.md) · [Download offline demo](https://github.com/wxr344-zzz/industrial-anomaly-lab/releases/latest/download/IndustrialAnomalyLab.html) · [Model benchmarks](reports/benchmarks) · [Motion study](reports/inspection/motion_summary.json)

**Can a small shift turn a good bottle into a reject?** Replay the same bottle before and after simulated movement, switch between PatchCore and PaDiM, and adjust the alarm threshold. The counters recalculate false alarms and misses across all 83 samples.

**Try it locally.** Download the standalone HTML above and open it in your browser, or extract the source ZIP and double-click `demo/index.html`. Keep the files in `demo/` together. The explorer works offline in English and Chinese with precomputed scores and heatmaps. To share a single HTML file, run `python scripts/package_release.py` with Python 3.11.

![An aligned bottle returns below the threshold after a simulated shift](demo/preview.png)

## Does alignment help across five motion seeds?

For each seed from 42 through 46, every bottle receives a paired shift of up to 15 pixels along each axis on a 224-pixel grid and a rotation of up to 10°. The same weights and thresholds are used throughout. A contour-based center estimate brings the object back to the reference center learned from normal training images. The explorer replays seed 42.

| Model | False alarms before → after | Misses before → after |
|---|---:|---:|
| PatchCore | 78 → 18 / 100 | 0 → 0 / 315 |
| PaDiM | 97 → 8 / 100 | 0 → 11 / 315 |

The 100 normal trials come from 20 original images and the 315 defect trials from 63. For PatchCore, the average false-positive rate fell by 60 percentage points. A 95% paired bootstrap interval spans 49–70 points, resampling the 20 source images 10,000 times after averaging over seeds. PaDiM's lower false alarm count came with 11 misses. [Paired observations](reports/inspection/motion.csv)

## Two product categories

Each category gets its own normal-only fit and calibration split, with a frozen ImageNet ResNet18 backbone and 224 × 224 inputs. The alarm threshold is the 95th percentile of held-out normal scores using the higher order statistic. The table uses unmodified images. The alignment experiment applies only to bottles.

| Category | Model | Fit / calibration | Image AUROC | False alarms | Misses |
|---|---|---:|---:|---:|---:|
| [Bottle](reports/benchmarks/bottle/results.json) | PatchCore | 167 / 42 | 1.0000 | 0 / 20 | 0 / 63 |
| Bottle | PaDiM | 167 / 42 | 0.9952 | 1 / 20 | 2 / 63 |
| [Metal nut](reports/benchmarks/metal_nut/results.json) | PatchCore | 176 / 44 | 0.9873 | 4 / 22 | 3 / 93 |
| Metal nut | PaDiM | 176 / 44 | 0.9242 | 6 / 22 | 9 / 93 |

The public test sets support exploratory comparisons. Generalization to new production lots and cameras remains untested.

## Benchmark your own parts

Place unique PNG, JPG or BMP images in `data/my_part/train/good/`, `data/my_part/test/good/` and one or more folders such as `data/my_part/test/scratch/`. Use at least 10 normal training images, with more for a stable calibration threshold. The image benchmark requires both normal and defective test samples. It checks byte-identical duplicates and writes per-image scores, splits and thresholds to `reports/benchmarks/my_part/results.json`.

Windows PowerShell, Python 3.11 and an internet connection for the first install and pretrained weights:

```powershell
.\setup.ps1 -SkipData
.\.venv\Scripts\python.exe scripts/benchmark.py --category my_part
```

For the metal nut example, run `scripts/download_data.py --category metal_nut` with the same Python interpreter and pass `--category metal_nut` to the benchmark. Set `--device cpu` for CPU evaluation. Only bottle and metal nut have been evaluated here.

## Run the bottle inspection app

```powershell
.\setup.ps1
.\train.ps1
.\.venv\Scripts\python.exe scripts/evaluate_lighting.py
.\.venv\Scripts\python.exe scripts/study_geometry.py
.\.venv\Scripts\python.exe scripts/repeat_motion.py
.\launch.ps1
```

Open [localhost:8501](http://127.0.0.1:8501) to inspect local photos, review segmentation errors or export a JSON inspection record. See the [30-second walkthrough](reports/inspection/demo.gif), [localization cases](reports/resolution/cases.png), [GPU stage timings](reports/inspection/latency_summary.csv) and [reproduction notes](reports/inspection/README.md). Rebuild the offline explorer with `scripts/build_demo.py` after running the 224px geometry study.

Run `python scripts/check_release.py` to cross-check the published scores, metrics and offline assets with the Python standard library. The full model and app checks are in `scripts/verify.py`, `scripts/check_resolution.py` and `scripts/check_inspection.py`.

## Attribution and licensing

Project code is [MIT licensed](LICENSE). The models use [Anomalib](https://github.com/open-edge-platform/anomalib), [PatchCore](https://arxiv.org/abs/2106.08265) and [PaDiM](https://arxiv.org/abs/2011.08785). [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) images and annotations © MVTec Software GmbH. Derived previews, transformed samples, screenshot, heatmaps, case figures and GIF are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The source archive excludes raw datasets, trained weights and custom benchmark results.
