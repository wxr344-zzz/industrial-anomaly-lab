"""Publish measured geometry and pipeline results alongside the raw paired records."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/inspection"
NAMES={"torch":"PyTorch", "torch_aligned":"PyTorch + alignment", "torch_fastpng":"PyTorch + fast PNG",
       "ort_fp32":"ONNX FP32 features", "ort_fp16":"ONNX FP16 features"}


def main():
    lat=pd.read_csv(OUT/"latency_summary.csv").set_index("engine")
    geom=pd.read_csv(OUT/"summary.csv")
    rows=pd.read_csv(OUT/"geometry.csv")
    plot=lat[["decode","prepare","features","search_map","render_png"]].rename(index=NAMES)
    plot.columns=["Decode","Prepare + transfer","Features","Search + map","Overlay + PNG"]
    ax=plot.plot.barh(stacked=True,figsize=(9,3.6),color=["#21566b","#53929a","#e8ac58","#37658d","#98c7b6"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean time per image (ms)")
    ax.set_ylabel("")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.28),ncol=3,frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT/"latency.png",dpi=145,bbox_inches="tight")
    plt.close(ax.figure)
    cfg=json.loads((OUT/"profile.json").read_text())
    one=rows[(rows.model=="patchcore")&(rows["mode"]=="clean")&rows.path.str.endswith("/contamination/015.png")].iloc[0]
    text=["# 瓶口偏移、区域定位与单图延迟","","## 实验设计","",
          "同一批 83 张公开测试图，正常 20 张、缺陷 63 张。以种子 42 为每张图抽取一组水平和垂直平移（各轴 −15 至 +15 像素，按 224 网格换算到原图）及 −10° 至 +10° 的旋转。两种模型使用相同变换。仿射变换同时作用于标注，标注使用近邻插值。每张图只生成一种扰动，原图与各变体按路径配对。","","圆心对齐采用灰度大津阈值、最大外轮廓及最小外接圆，仅平移到 167 张拟合图圆心的中位数。轮廓不可靠则回退到当前输入，不裁掉中心污染，也不估计旋转方向。光照校正关闭，保持原模型、原图像阈值，单独评估几何变化。","","|模型|条件|正常误报 / 20|缺陷漏检 / 63|污染平均 IoU|找圆回退|","|---|---|---:|---:|---:|---:|"]
    modes={"clean":"原图","clean_aligned":"原图对齐","jitter":"模拟抖动","jitter_aligned":"抖动后对齐"}
    for r in geom.itertuples():
        text.append(f"|{r.model}|{modes[r.mode]}|{r.fp}|{r.fn}|{r.pollution_iou:.3f}|{r.fallback if r.mode.endswith('aligned') else '—'}|")
    text += ["","## 区域定位与复核","",
             "AUPRO@0.30 在原图上计算，按 8 邻域连通缺陷等权，横轴为背景像素误报率，曲线截到 0.30 并按区间宽度归一化。"]
    for r in geom[geom["mode"]=="clean"].itertuples():
        text.append(f"- {r.model} 的 AUPRO@0.30 为 {r.aupro30:.4f}。")
    text += ["",f"像素阈值取 42 张正常校准图全部像素分数的第 99.5 百分位。015 样例在 PatchCore 224 下，覆盖率 {one.coverage:.1%}，非缺陷像素误标率 {one.false_area:.1%}，IoU {one.iou:.3f}。候选区域面积按像素掩码计算；外接框方便人工检查。","",
             "分诊按 42 张正常图的图像分数第 95 和 99.5 百分位判为通过、人工复核或高分优先复核。后一个分位数等于本次校准最大值。两档报警都由人确认。调节演示页的阈值倍数会同时改变两个图像阈值。","",
             "## 耗时与精度","",
             "RTX 4060 Laptop GPU，batch=1，每种配置预热 5 张，同样的 83 张图各运行 2 次，并轮换配置顺序。起点为读取文件，终点为叠加图 PNG 编码完成，包含曝光校正检查、主机与显卡传输及各 GPU 阶段同步。该计时不含模型加载、浏览器传输或屏幕刷新。FPS 是串行总张数除以累计耗时。ONNX 仅替换特征提取和聚合，剩余检索和热力图共用 PyTorch，显卡内绑定输入输出。","",
             "|配置|P50 ms|P95 ms|串行 FPS|最大分数差|相对基线报警翻转 / 166|","|---|---:|---:|---:|---:|---:|"]
    for n,r in lat.iterrows():
        text.append(f"|{NAMES[n]}|{r.p50_ms:.2f}|{r.p95_ms:.2f}|{r.fps:.2f}|{r.max_delta:.6f}|{int(r.flips)}|")
    text+=["","对齐行改变了输入内容，该行分数差包括图像平移的影响。ONNX 行与原生行使用相同输入。两次重复来自同一批样本。","",
           "![单图平均阶段耗时](latency.png)","","## 复现","",
           "先运行根目录 README 中的基线训练及曝光实验。然后在项目根目录依次运行：","",
           "```powershell",".\\.venv\\Scripts\\python.exe scripts/study_geometry.py",
           ".\\.venv\\Scripts\\python.exe -m pip install --no-deps --target cache/onnx-runtime -r requirements-onnx.txt",
           ".\\.venv\\Scripts\\python.exe scripts/profile_inspection.py --onnx",
           ".\\.venv\\Scripts\\python.exe scripts/summarize_inspection.py",
           ".\\.venv\\Scripts\\python.exe scripts/check_inspection.py","```","",
           "可跳过可选的 ONNX 安装并省略 --onnx 来复现 PyTorch 计时。几何实验为合成扰动，外部机位、独立批次和真实传送带节拍仍待验证。"]
    (OUT/"README.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

