"""Build an offline paired-data report and annotated examples from measured predictions."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core import load_model, predict, read_image
from src.localization import review_overlay

OUT = ROOT / "reports/resolution"


def main():
    data = pd.read_csv(OUT / "predictions.csv")
    assert not data.duplicated(["model", "size", "path"]).any()
    pollution = data[data.defect == "contamination"]
    summary = pd.read_csv(OUT / "summary.csv")
    rng = np.random.default_rng(42)
    lines = ["# 瓶口污染定位分辨率实验", "",
             "比较相同 167 张拟合图、42 张校准图、83 张测试图上的四组模型。每组使用自己的正常校准分数确定阈值。污染组含 21 张图，热力图统一到 224 网格后计算逐图 AP 和峰值命中。", "",
             "| 模型 | 输入 | 污染 AP | 污染峰值命中 | 误报 / 20 | 漏报 / 63 | GPU 前向中位数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.model} | {row.size} | {row.pollution_ap:.4f} | {row.pollution_peak_hits}/21 | {row.fp} | {row.fn} | {row.forward_median_ms:.1f} ms |")
    lines.extend(["", "增加分辨率对污染 AP 的变化如下。每个型号按原图配对，对 21 张污染图有放回抽样 10,000 次，区间取差值均值的第 2.5 和 97.5 百分位。该区间仅描述当前样本的不确定性。", ""])
    for name, group in pollution.groupby("model"):
        pair = group.pivot(index="path", columns="size", values="pixel_ap")
        assert len(pair) == 21 and not pair.isna().any().any()
        difference = (pair[320] - pair[224]).to_numpy()
        low, high = np.quantile(rng.choice(difference, (10000, 21)).mean(axis=1), [.025, .975])
        lines.append(f"- {name} 的 AP 均值变化为 {difference.mean():+.4f}，95% 配对区间 [{low:+.4f}, {high:+.4f}]。")
    lines.extend(["", "默认使用 PatchCore 224。320 的整体缺陷平均 AP 有所增加，但污染定位峰值命中和时延不支持全面切换。以污染样例 001、015、016 为例，绿色为人工轮廓，黄色圆环为模型峰值。", "",
                  "![复核图](cases.png)", "", "图像和标注来自 MVTec AD（MVTec Software GmbH，CC BY-NC-SA 4.0），叠加图沿用相同许可。以上数据已用于探索，没有新机位或新批次污染照片的外部验证。"])
    fig, axes = plt.subplots(3, 3, figsize=(8, 8.6), layout="constrained")
    for col, key in enumerate(("001", "015", "016")):
        path = ROOT / f"data/bottle/test/contamination/{key}.png"
        axes[0, col].imshow(read_image(path))
        axes[0, col].set_title(f"Contamination {key}")
    for row, size in enumerate((224, 320), start=1):
        model, _, device = load_model("patchcore", size=size)
        for col, key in enumerate(("001", "015", "016")):
            orig = read_image(ROOT / f"data/bottle/test/contamination/{key}.png")
            mask = read_image(ROOT / f"data/bottle/ground_truth/contamination/{key}_mask.png")
            _, heat, _ = predict(model, orig, device, size=size)
            marked, hit = review_overlay(orig, mask, heat)
            axes[row, col].imshow(marked)
            axes[row, col].set_title(f"{size}px / peak {'inside' if hit else 'outside'}")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(OUT / "cases.png", dpi=145)
    plt.close(fig)
    (OUT / "README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()

