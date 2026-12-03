"""Fit normal-only detectors, calibrate without test labels, evaluate once."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse,csv,hashlib,json,random,time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,precision_score,recall_score,f1_score
from src.core import checkpoint_path, build_model,read_image,tensor,predict,visualize,device_name

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")
def get_split():
    target=ROOT/"reports/split.json"
    paths=sorted((ROOT/"data/bottle/train/good").glob("*.png"))
    if len(paths)!=209:
        raise RuntimeError(f"Expected 209 original training images, got {len(paths)}")
    names=[p.relative_to(ROOT).as_posix() for p in paths]
    random.Random(42).shuffle(names)
    split={"seed":42,"fit":sorted(names[42:]),"calibration":sorted(names[:42]),"policy":"Only normal training data for fit and threshold. Official test data untouched."}
    if target.exists() and json.loads(target.read_text(encoding="utf-8"))!=split:
        raise RuntimeError("Stored split differs; refusing to silently change experiment")
    assert not set(split["fit"]) & set(split["calibration"])
    dump(target,split)
    return split

def fit_normal(name, device, ratio, split, size=224):
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.set_num_threads(4)
    model=build_model(name,pretrained=False)
    # ImageNet ResNet18 weights are downloaded from PyTorch's official host.
    weights=torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet18-f37072fd.pth",map_location="cpu",check_hash=True)
    weight_file=ROOT/"cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not hashlib.sha256(weight_file.read_bytes()).hexdigest().startswith("f37072fd"):
        raise RuntimeError("Official pretrained weight SHA256 prefix mismatch")
    extractor=model.feature_extractor.feature_extractor
    incompat=extractor.load_state_dict(weights,strict=False)
    if incompat.missing_keys:
        raise RuntimeError(f"Pretrained feature keys missing: {incompat.missing_keys}")
    model.to(device).train()
    if device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
    model.feature_extractor.eval()
    start=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(split["fit"]),8):
            batch=torch.stack([tensor(read_image(ROOT/p), size) for p in split["fit"][i:i+8]]).to(device)
            model(batch)
            print(f"{name}: extracted {min(i+8,len(split['fit']))}/{len(split['fit'])}",flush=True)
        if name=="patchcore":
            model.subsample_embedding(sampling_ratio=ratio)
        else:
            model.fit()
    model.eval()
    fit_seconds=time.perf_counter()-start
    calibration=[];maxima=[]
    for p in split["calibration"]:
        score,amap,_=predict(model,read_image(ROOT/p),device,size)
        calibration.append(score);maxima.append(float(amap.max()))
    threshold=float(np.quantile(calibration,0.95,method="higher"))
    heat_scale=float(np.quantile(maxima,0.95,method="higher"))
    metadata={"model":name,"backbone":"resnet18","input_size":size,"seed":42,"fit_count":len(split["fit"]),"calibration_count":len(split["calibration"]),"threshold":threshold,"heat_scale":heat_scale,"threshold_policy":"95th percentile (higher) of held-out normal train scores; not a guaranteed deployment FPR","fit_seconds":fit_seconds,"device":device,"torch_version":str(torch.__version__),"gpu_name":torch.cuda.get_device_name(0) if device.startswith("cuda") else None,"fit_peak_gpu_mb":torch.cuda.max_memory_allocated()/1e6 if device.startswith("cuda") else None,"coreset_ratio":ratio if name=="patchcore" else None,"anomalib":"2.2.0","pretrained":"ImageNet resnet18-f37072fd from download.pytorch.org","split_sha256":hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()}
    return model, metadata, calibration


def fit(name,device,ratio,size=224):
    split = get_split()
    model, metadata, calibration = fit_normal(name, device, ratio, split, size)
    target = checkpoint_path(name, size)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    torch.save({"state_dict":{k:v.cpu() for k,v in model.state_dict().items()},"metadata":metadata},temp)
    temp.replace(target)
    dump(ROOT/"reports"/f"{target.stem}_calibration.json",{"metadata":metadata,"scores":[{"path":p,"score":s} for p,s in zip(split["calibration"],calibration)]})
    return model,metadata

def evaluate(name,model,metadata,device):
    model.to(device).eval()
    paths=sorted((ROOT/"data/bottle/test").glob("*/*.png"))
    if len(paths)!=83:
        raise RuntimeError(f"Expected 83 official test images, got {len(paths)}")
    # Warm up separately; reported forward latency excludes image decoding and preprocessing.
    for _ in range(3):predict(model,read_image(paths[0]),device)
    if device.startswith("cuda"):torch.cuda.reset_peak_memory_stats()
    rows=[];pixel_y=[];pixel_scores=[]
    pred_dir=ROOT/"reports/predictions"/name;pred_dir.mkdir(parents=True,exist_ok=True)
    for old in pred_dir.glob("*_overlay.png"):
        old.unlink()
    for p in paths:
        score,amap,ms=predict(model,read_image(p),device)
        label=int(p.parent.name!="good");pred=int(score>metadata["threshold"])
        row={"path":p.relative_to(ROOT).as_posix(),"defect":p.parent.name,"label":label,"score":score,"prediction":pred,"forward_ms":ms}
        rows.append(row)
        mask_path=ROOT/"data/bottle/ground_truth"/p.parent.name/f"{p.stem}_mask.png"
        if label:
            if not mask_path.exists():raise FileNotFoundError(mask_path)
            mask=np.asarray(read_image(mask_path).convert("L").resize((224,224),resample=0))>0
        else:mask=np.zeros((224,224),dtype=bool)
        pixel_y.append(mask.ravel());pixel_scores.append(amap.ravel())
        if pred!=label or p.stem=="000":
            heat,overlay=visualize(read_image(p),amap,metadata["heat_scale"])
            overlay.save(pred_dir/f"{p.parent.name}_{p.stem}_overlay.png")
    y=[r["label"] for r in rows];s=[r["score"] for r in rows];pred=[r["prediction"] for r in rows]
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    per_defect={}
    for defect in sorted({r["defect"] for r in rows}):
        group=[r for r in rows if r["defect"]==defect]
        per_defect[defect]={"n":len(group),"predicted_anomalous":sum(r["prediction"] for r in group)}
    result={**metadata,"test_count":len(rows),"image_auroc":float(roc_auc_score(y,s)),"image_ap":float(average_precision_score(y,s)),"pixel_auroc_224":float(roc_auc_score(np.concatenate(pixel_y),np.concatenate(pixel_scores))),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"false_positive_rate":float(fp/(tn+fp)),"median_forward_ms":float(np.median([r["forward_ms"] for r in rows])),"p95_forward_ms":float(np.quantile([r["forward_ms"] for r in rows],0.95)),"inference_peak_gpu_mb":torch.cuda.max_memory_allocated()/1e6 if device.startswith("cuda") else None,"checkpoint_mb":(ROOT/"models"/f"{name}.pt").stat().st_size/1e6,"per_defect":per_defect,"limitations":"Single bottle category. Pixel AUROC at resized 224x224. No AUPRO. Forward timing excludes preprocessing, file I/O and rendering. Baseline comparison, not a new algorithm or official leaderboard reproduction."}
    dump(ROOT/"reports"/f"{name}_metrics.json",result)
    with (ROOT/"reports"/f"{name}_predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(json.dumps(result,indent=2),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--model",choices=["patchcore","padim","both"],default="both");parser.add_argument("--coreset-ratio",type=float,default=0.01);parser.add_argument("--device",default=device_name());args=parser.parse_args()
    if not 0<args.coreset_ratio<=1:parser.error("coreset ratio must be in (0,1]")
    for name in (["patchcore","padim"] if args.model=="both" else [args.model]):
        model,metadata=fit(name,args.device,args.coreset_ratio)
        evaluate(name,model,metadata,args.device)
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=="__main__":main()
