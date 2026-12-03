import html,json,sys,os,base64,io
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/"cache/matplotlib"))
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
metrics=[json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT/"reports").glob("*_metrics.json"))]
if len(metrics)!=2:raise RuntimeError("Both model evaluations must finish first")
keys=["model","image_auroc","pixel_auroc_224","precision","recall","f1","fp","fn","median_forward_ms","checkpoint_mb"]
heads=["模型","图像 AUROC","像素 AUROC@224","Precision","Recall","F1","误报","漏报","前向中位数 ms","检查点 MB"]
rows="".join("<tr>"+"".join(f"<td>{r[k]:.4f}</td>" if isinstance(r[k],float) else f"<td>{html.escape(str(r[k]))}</td>" for k in keys)+"</tr>" for r in metrics)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve
fig,axes=plt.subplots(1,3,figsize=(15,4.3))
for r in metrics:
    data=pd.read_csv(ROOT/"reports"/f"{r['model']}_predictions.csv")
    fpr,tpr,_=roc_curve(data.label,data.score)
    axes[0].plot(fpr,tpr,label=f"{r['model']} AUC={r['image_auroc']:.4f}")
axes[0].plot([0,1],[0,1],"--",color="gray");axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Image ROC (official test)");axes[0].legend()
for ax,r in zip(axes[1:],metrics):
    matrix=[[r["tn"],r["fp"]],[r["fn"],r["tp"]]]
    ax.imshow(matrix,cmap="Greens")
    for i in range(2):
        for j in range(2):ax.text(j,i,str(matrix[i][j]),ha="center",va="center",fontsize=18,color="black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Anomaly"],yticklabels=["Normal","Anomaly"],xlabel="Predicted",ylabel="True",title=r["model"]+" (calibrated threshold)")
fig.tight_layout();fig.savefig(ROOT/"reports/comparison.png",dpi=160)
buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=130);plt.close(fig)
chart=base64.b64encode(buffer.getvalue()).decode()
content='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>工业异常检测实验报告</title><style>body{font:16px/1.8 system-ui;max-width:1200px;margin:48px auto;padding:24px;background:#0c1715;color:#e8f5f0}h1,h2{color:#56d8b3}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:12px;border-bottom:1px solid #345047;text-align:left}p{max-width:960px}code{color:#8bdcc2}</style><h1>工业表面异常检测 · 本地基线实验</h1><p>MVTec AD bottle / Anomalib 2.2.0 / ImageNet ResNet18 / 224×224 / 固定种子 42</p><h2>实际测量结果</h2><table><tr>'+"".join(f"<th>{h}</th>" for h in heads)+'</tr>'+rows+'</table><h2>实验协议</h2><p>209 张正常训练图片划为 167 张拟合、42 张校准；阈值为正常校准分数的 95% 分位数（higher）。官方 83 张测试图片用于评测，没有参与训练或阈值选择。PatchCore 核心集比例 1%，PaDiM 保留 100 维。</p><h2>如何理解</h2><p>AUROC 衡量分数排序能力，F1、误报和漏报对应固定校准阈值。高 AUROC 不意味着固定阈值下没有误报。像素 AUROC 在 224×224 上计算，不能替代原分辨率 AUPRO。前向耗时不包括预处理、加载和渲染。</p><h2>证据文件</h2><p><code>reports/split.json</code>：固定划分；<code>data/download_manifest.json</code>：下载版本与文件哈希；<code>reports/*_predictions.csv</code>：逐图评分；<code>reports/*_calibration.json</code>：阈值来源；<code>models/*.pt</code>：本地训练检查点。</p><h2>适用边界</h2><p>单类别学习实验，无独立工业现场验证；未证明跨类别、跨光照或跨相机泛化，也未提出新算法。现有测试集已用于结果分析，后续调参需独立开发集和新的保留测试集。</p><h2>项目经历表述</h2><p>基于 Anomalib 构建工业表面异常检测与可视化系统，完成正常样本拟合、独立阈值校准、PatchCore 与 PaDiM 基线对比、缺陷热力图及逐图评测报告。面试前需自己复现训练并能解释数据划分、阈值选择和失败案例。</p><p>数据：MVTec AD，CC BY-NC-SA 4.0，仅用于非商业学习研究。算法：Anomalib / PatchCore / PaDiM。</p></html>'
(ROOT/"reports/experiment_report.html").write_text(content.replace("<h2>实验协议</h2>",f'<img alt="ROC and confusion matrices" style="width:100%;margin-top:24px" src="data:image/png;base64,{chart}"><h2>实验协议</h2>'),encoding="utf-8")
print(ROOT/"reports/experiment_report.html")
