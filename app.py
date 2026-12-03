"""Local Streamlit demonstration. Run with launch.ps1."""
import io,json,threading
from pathlib import Path
import pandas as pd
import numpy as np
from src.inspection import bottle_center, shift_matrix, jitter_matrix, warp, regions, triage
import altair as alt
from PIL import ImageEnhance
from src.lighting import correct_exposure
import streamlit as st
from src.localization import review_overlay
from src.core import checkpoint_path, ROOT,load_model,read_image,predict,visualize

st.set_page_config(page_title="工业表面缺陷检测",page_icon="🔍",layout="wide")
st.markdown("<style>.block-container{max-width:1280px;padding-top:5rem}div[data-testid=stMetric]{background:#142721;padding:16px;border-radius:10px}@media(max-width:600px){h1{font-size:1.8rem!important;line-height:1.3!important}}</style>",unsafe_allow_html=True)
st.caption("INDUSTRIAL ANOMALY LAB · MVTec AD / BOTTLE")
st.title("工业表面缺陷检测")
st.write("基于正常样本建立产品特征模型，定位与正常外观不一致的区域。")

@st.cache_resource
def get_model(name, size, mtime):
    return (*load_model(name, size=size), threading.Lock())

names=[n for n in ["patchcore","padim"] if (ROOT/"models"/f"{n}.pt").exists()]
if not names:
    st.info("还没有训练好的模型。请先运行 train.ps1，完成后刷新页面。")
    st.stop()
with st.sidebar:
    st.header("检测设置")
    name=st.selectbox("模型",names,key="model",format_func=lambda n:{"patchcore":"PatchCore · 特征近邻","padim":"PaDiM · 高斯分布"}[n])
    sizes = [s for s in (224, 320) if checkpoint_path(name, s).exists()]
    size = st.radio("输入分辨率", sizes, key="resolution", horizontal=True,
                    format_func=lambda s: f"{s} × {s}")
    model, checkpoint, device, lock = get_model(name, size, checkpoint_path(name, size).stat().st_mtime_ns)
    meta=checkpoint["metadata"]
    factor=st.slider("判定阈值倍数",0.5,2.0,1.0,0.05,key="threshold",help="倍数越高通常越少报异常，但可能增加漏检。正式评测使用默认 1.0。")
    threshold=meta["threshold"]*factor
    profile_path = ROOT / "reports/lighting/profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else None
    correction = st.checkbox("校正欠曝光", key="lighting", disabled=profile is None,
                             help="适用于白色背景、瓶口居中的图片，使用四角背景估计亮度。")
    brightness = st.select_slider("模拟拍摄亮度", options=[0.8, 1.0, 1.2], value=1.0,
                                  format_func=lambda value: f"{value:.0%}", key="brightness")
    inspect_dir = ROOT / "reports/inspection"
    config_path = inspect_dir / "profile.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if size == 224 and config_path.exists() else {}
    region_cfg = config.get("models", {}).get(name)
    align = st.checkbox("瓶口圆心对齐", key="align", disabled=not region_cfg,
                        help="按正常拟合图的参考圆心平移；找圆失败时保留原图。") and bool(region_cfg)
    st.caption(f"运行设备：{device.upper()} · 输入：{size} × {size}")
    st.caption("阈值由独立的 42 张正常校准图片确定。调节此处不会改写评测结果。")
    st.warning("当前模型仅验证过固定机位的 bottle 数据。异常分数不是缺陷概率。")

detect_tab,report_tab,method_tab=st.tabs(["图片检测","模型对比","实验说明"])
with detect_tab:
    uploaded=st.file_uploader("上传瓶口图片",type=["png","jpg","jpeg","bmp"],help="最大 10 MB；上传文件只在本机内存中处理。")
    samples=sorted((ROOT/"data/bottle/test").glob("*/*.png"))
    sample=st.selectbox("或选择公开测试样例",samples,key="sample",format_func=lambda p:f"{p.parent.name} / {p.name}") if samples else None
    source=uploaded or sample
    if source:
        try:
            image=read_image(source, max_pixels=25_000_000)
            transforms = []
            geometry_log = []
            jitter = st.checkbox("复现该样例的平移与旋转", key="jitter",
                                 disabled=uploaded is not None or not region_cfg or not (inspect_dir/"geometry.csv").is_file())
            if jitter and uploaded is None and sample is not None and region_cfg and (inspect_dir/"geometry.csv").is_file():
                geo = pd.read_csv(inspect_dir/"geometry.csv")
                row = geo[(geo.model==name) & (geo["mode"]=="jitter") & (geo.path==sample.relative_to(ROOT).as_posix())].iloc[0]
                mat = jitter_matrix(image,row.dx224,row.dy224,row.angle)
                image = warp(image,mat)
                transforms.append(mat)
                geometry_log.append(dict(dx224=int(row.dx224),dy224=int(row.dy224),angle=float(row.angle)))
                st.caption(f"模拟平移 ({row.dx224}, {row.dy224}) 像素，旋转 {row.angle:.1f}°。平移量按 224 网格计。")
            aligned = False
            if align:
                center = bottle_center(image)
                if center is None:
                    st.info("瓶口外轮廓不满足对齐条件，保留原图。")
                else:
                    mat = shift_matrix(image,center,config["target_center"])
                    image = warp(image,mat)
                    transforms.append(mat)
                    aligned = True
            with st.spinner("正在提取特征与计算异常分数…"):
                with lock:
                    observed = image if brightness == 1 else ImageEnhance.Brightness(image).enhance(brightness)
                    raw_score, amap, ms = predict(model, observed, device, size)
                    score = raw_score
                    info = {"gain": 1.0}
                    if correction and profile:
                        corrected, info = correct_exposure(observed, profile["reference"])
                        if corrected is not observed:
                            score, amap, ms = predict(model, corrected, device, size)
            if correction:
                st.caption(f"{info.get('reason', '')}。增益 {info['gain']:.2f}×，异常分数 {raw_score:.3f} → {score:.3f}。")
            heat,overlay=visualize(observed,amap,meta["heat_scale"])
            if region_cfg:
                overlay, boxes, fraction = regions(overlay,amap,region_cfg["pixel"])
            a,b,c=st.columns(3)
            a.image(observed,caption="输入图片" if brightness == 1 else f"模拟亮度 {brightness:.0%}",use_container_width=True)
            b.image(heat,caption="异常热力图 · 使用固定校准色阶",use_container_width=True)
            c.image(overlay,caption="定位叠加图 · 青框为候选区域" if region_cfg else "定位叠加图",use_container_width=True)
            c1,c2,c3,c4=st.columns(4)
            c1.metric("判定结果","疑似异常" if score>threshold else "未发现异常")
            c2.metric("异常分数",f"{score:.3f}")
            c3.metric("当前阈值",f"{threshold:.3f}")
            c4.metric("模型前向耗时",f"{ms:.1f} ms")
            st.caption("耗时不包含模型加载、图片解码、预处理和页面渲染；首次推理可能较慢。")
            report={"model":name,"score":score,"threshold":threshold,"threshold_multiplier":factor,"is_anomalous":score>threshold,"forward_ms":ms,"device":device,"input_size":size,"scope":"MVTec AD bottle only"}
            report.update(simulated_brightness=brightness, lighting_enabled=correction,
                          lighting=info, uncorrected_score=raw_score)
            if region_cfg:
                high = region_cfg["high"] * factor
                band = triage(score, threshold, high)
                labels = {"OK":"通过", "REVIEW":"人工复核", "HIGH":"高分报警，优先复核"}
                st.write(f"分诊建议：**{labels[band]}** · {len(boxes)} 个候选区域 · 候选像素占全图 {fraction:.1%}")
                st.caption(f"低阈值 {threshold:.3f}，高阈值 {high:.3f}。高阈值来自 42 张正常校准图的最大分数。候选框使用独立的像素阈值。")
                report.update(triage=band, high_threshold=high, pixel_threshold=region_cfg["pixel"],
                              boxes_xywh_area=boxes, candidate_fraction=fraction, alignment_requested=align,
                              aligned=aligned, simulated_geometry=geometry_log, coordinate_frame="displayed image at model input size")
            if uploaded is None and sample is not None and sample.parent.name != "good":
                with st.expander("核对人工标注与模型定位"):
                    mask_path = ROOT / "data/bottle/ground_truth" / sample.parent.name / f"{sample.stem}_mask.png"
                    if mask_path.is_file():
                        truth = read_image(mask_path).convert("L")
                        for mat in transforms:
                            truth = warp(truth,mat,mask=True)
                        marked, hit = review_overlay(observed, truth, amap)
                        if region_cfg:
                            target = np.asarray(truth.resize((224,224),resample=0)) > 0
                            active = amap > region_cfg["pixel"]
                            overlap = int((active & target).sum())
                            coverage = overlap/max(1,int(target.sum()))
                            iou = overlap/max(1,int((active | target).sum()))
                            false_area = (active & ~target).sum()/max(1,int((~target).sum()))
                            st.write(f"标注覆盖率 {coverage:.1%} · 交并比 {iou:.3f} · 非缺陷像素误标率 {false_area:.1%}")
                        verdict = "命中" if hit else "偏离"
                        st.image(marked, width=320, caption=f"绿色轮廓为人工标注，黄圈为模型峰值。本图定位{verdict}。")
            x,y=st.columns(2)
            x.download_button("下载检测报告 JSON",json.dumps(report,indent=2,ensure_ascii=False),file_name="inspection.json",mime="application/json")
            buf=io.BytesIO();overlay.save(buf,format="PNG",compress_level=1)
            y.download_button("下载定位叠加图",buf.getvalue(),file_name="overlay.png",mime="image/png")
        except (OSError,ValueError) as e:
            st.error(f"无法处理图片：{e}")
with report_tab:
    metrics=[json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT/"reports").glob("*_metrics.json"))]
    if metrics:
        st.caption("下表与混淆矩阵使用 224 × 224 基线。分辨率对照见下方定位实验。")
        df=pd.DataFrame(metrics).set_index("model")
        columns={"image_auroc":"图像 AUROC","pixel_auroc_224":"像素 AUROC@224","precision":"精确率","recall":"召回率","f1":"F1","fp":"误报数","fn":"漏报数","median_forward_ms":"前向耗时中位数 ms","checkpoint_mb":"模型文件 MB","inference_peak_gpu_mb":"推理峰值显存 MB"}
        st.dataframe(df[[k for k in columns if k in df.columns]].rename(columns=columns).round(4),use_container_width=True)
        chart_data=df[["image_auroc","f1","recall"]].reset_index().melt(id_vars="model",var_name="metric",value_name="value")
        chart=alt.Chart(chart_data).mark_bar().encode(x=alt.X("model:N",title="模型"),xOffset="metric:N",y=alt.Y("value:Q",title="指标值",scale=alt.Scale(domain=[0,1])),color=alt.Color("metric:N",title="指标"),tooltip=["model","metric",alt.Tooltip("value:Q",format=".4f")]).properties(height=280)
        st.altair_chart(chart,use_container_width=True)
        st.caption("同一随机划分、相同输入尺寸与预训练骨干。不同算法特征层和默认特征数不同；这是本地基线对比。")
        current=next((r for r in metrics if r["model"]==name),None)
        if current:
            st.subheader("固定校准阈值下的混淆矩阵")
            st.table(pd.DataFrame([[current["tn"],current["fp"]],[current["fn"],current["tp"]]],index=["真实正常","真实异常"],columns=["预测正常","预测异常"]))
        path=ROOT/"reports"/f"{name}_predictions.csv"
        if path.exists():
            predictions=pd.read_csv(path)
            st.subheader("误报与漏报记录")
            st.dataframe(predictions[predictions.label!=predictions.prediction],hide_index=True,use_container_width=True)
            st.download_button("下载完整逐图预测",path.read_bytes(),file_name=path.name,mime="text/csv")
    else:st.info("训练评测结束后，这里会显示实际结果。")
    lighting_results = ROOT / "reports/lighting/comparison.csv"
    if lighting_results.exists():
        st.subheader("224 × 224 模拟光照实验")
        light = pd.read_csv(lighting_results)
        group_names = {"official": "官方测试（20 正常、63 缺陷）", "calibration": "正常校准（42 张）",
                       "holdout_refit": "重新拟合后的正常留出集（40 张）"}
        subset = light[light.model == name].copy()
        subset["group"] = subset["group"].map(group_names)
        labels = {"group": "数据", "brightness": "亮度倍数", "before_fp": "原误报", "after_fp": "校正后误报",
                  "before_fn": "原漏报", "after_fn": "校正后漏报", "new_misses": "新增漏报"}
        st.dataframe(subset[list(labels)].rename(columns=labels), hide_index=True, use_container_width=True)
        st.caption("每行均采用同图、同模型、同阈值配对比较。留出集使用单独拟合的 PatchCore，只评估正常图误报。")
    study = ROOT / "reports/resolution/summary.csv"
    if study.is_file():
        st.subheader("瓶口污染定位 · 分辨率对照")
        names_cn = {"model":"模型","size":"输入边长","pollution_ap":"污染平均 AP","pollution_peak_hits":"峰值命中 / 21",
                    "fp":"误报 / 20","fn":"漏报 / 63","forward_median_ms":"前向中位数 ms"}
        st.dataframe(pd.read_csv(study)[list(names_cn)].rename(columns=names_cn).round(3),
                     use_container_width=True, hide_index=True)
        st.caption("同一批原图和阈值校准规则。热力图统一映射到 224 × 224，与相同人工标注对照。AP 按污染图片等权平均。")
        records = study.with_name("predictions.csv")
        if records.is_file():
            st.download_button("下载分辨率实验逐图结果", records.read_bytes(), file_name="resolution_predictions.csv")
    geo_summary = inspect_dir/"summary.csv"
    if geo_summary.is_file():
        st.subheader("224 输入下的几何扰动与区域定位")
        g = pd.read_csv(geo_summary)
        g["mode"] = g["mode"].map({"clean":"原图","clean_aligned":"原图对齐","jitter":"模拟抖动","jitter_aligned":"抖动后对齐"})
        st.dataframe(g.rename(columns={"model":"模型","mode":"条件","fp":"误报","fn":"漏检","coverage":"标注覆盖率","false_area":"非缺陷误标率","pollution_iou":"污染平均 IoU","fallback":"对齐回退","aupro30":"AUPRO@0.30"}),hide_index=True)
        if (inspect_dir/"latency.png").is_file():
            st.image(str(inspect_dir/"latency.png"),caption="从文件解码到叠加图 PNG 编码的分阶段耗时")
with method_tab:
    st.markdown("""
**数据划分**：209 张官方正常训练图片按固定种子 42 划分，167 张用于拟合，42 张用于阈值校准；83 张官方测试图片已用于基线评测、光照实验及探索性分辨率比较。

**算法**：使用 Anomalib 2.2.0 的原始 PyTorch 模型。PatchCore 使用 ResNet18 的 layer2、layer3 特征和 1% 贪心核心集；PaDiM 使用 layer1–3 特征，保留 100 个维度。两者均使用 ImageNet 预训练骨干，不进行监督缺陷分类训练。

**阈值**：正常校准集分数的 95% 分位数（higher），以分数严格大于阈值判为异常。有限校准样本无法保证新数据的误报率为 5%。

**边界**：仅单类别基线；不代表新算法、论文复现精度或工业生产可用性。224 配置已在统一网格评估 AUPRO@0.30，并根据正常校准图的像素分数设定候选区域阈值。测试结果不可用于反复调参后仍声称为独立测试成绩。

**来源**：[Anomalib](https://github.com/open-edge-platform/anomalib) · [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)。数据来自带版本记录的公开社区镜像，遵循 CC BY-NC-SA 4.0，仅限非商业学习研究。
""")
