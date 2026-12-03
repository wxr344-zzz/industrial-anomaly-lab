"""Batch-one, synchronized, interleaved benchmarks from image file to encoded overlay."""
import argparse
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The Anaconda launcher may resolve an older MSVC runtime before ORT loads.
if os.name == "nt" and "--onnx" in sys.argv:
    import ctypes
    system = Path(os.environ["SystemRoot"]) / "System32"
    _msvc = [ctypes.WinDLL(str(system / dll)) for dll in (
        "vcruntime140.dll","vcruntime140_1.dll","msvcp140.dll","msvcp140_1.dll",
        "msvcp140_2.dll","msvcp140_atomic_wait.dll")]
import numpy as np
import pandas as pd
import torch
from src.core import load_model, predict, read_image, tensor, visualize
from src.inspection import bottle_center, regions, shift_matrix, warp
from src.lighting import correct_exposure

OUT = ROOT / "reports/inspection"


class Features(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model.feature_extractor
        self.pool = model.feature_pooler
        self.combine = model.generate_embedding

    def forward(self, image):
        feats = self.net(image)
        return self.combine({name: self.pool(value) for name, value in feats.items()})


def onnx_encoder(model, dtype, device):
    sys.path.insert(0, str(ROOT / "cache/onnx-runtime"))
    import onnxruntime as ort
    torch_lib = Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ["PATH"]
        ort.preload_dlls(directory=str(torch_lib))
    import copy
    encoder = Features(copy.deepcopy(model)).to(dtype=dtype).eval()
    sample = torch.zeros((1,3,224,224), dtype=dtype, device=device)
    file = ROOT / "models" / ("patchcore_features_" + str(dtype).split(".")[-1] + ".onnx")
    torch.onnx.export(encoder, sample, str(file), opset_version=17, input_names=["image"],
                      output_names=["embedding"], dynamo=False)
    shape = tuple(encoder(sample).shape)
    session = ort.InferenceSession(str(file), providers=[("CUDAExecutionProvider", {"use_tf32": 0})])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ORT GPU provider unavailable")
    np_type = np.float32 if dtype == torch.float32 else np.float16
    def run(x):
        x = x.to(dtype).contiguous()
        torch.cuda.synchronize()
        y = torch.empty(shape, device=device, dtype=dtype)
        bind = session.io_binding()
        bind.bind_input("image", "cuda", 0, np_type, tuple(x.shape), x.data_ptr())
        bind.bind_output("embedding", "cuda", 0, np_type, shape, y.data_ptr())
        session.run_with_iobinding(bind)
        bind.synchronize_outputs()
        return y.float()
    return run


def search(model, feature):
    b, _, w, h = feature.shape
    embedding = model.reshape_embedding(feature)
    scores, locations = model.nearest_neighbors(embedding=embedding, n_neighbors=1)
    score = model.compute_anomaly_score(scores.reshape(b,-1), locations.reshape(b,-1), embedding)
    heat = model.anomaly_map_generator(scores.reshape(b,1,w,h), (224,224))
    return score, heat


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    model, ckpt, device = load_model("patchcore")
    cfg = json.loads((OUT/"profile.json").read_text())
    light = json.loads((ROOT/"reports/lighting/profile.json").read_text())["reference"]
    scale = ckpt["metadata"]["heat_scale"]
    pixel = cfg["models"]["patchcore"]["pixel"]
    low = cfg["models"]["patchcore"]["low"]
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    encoder = Features(model).eval()
    engines = {"torch": encoder, "torch_aligned": encoder, "torch_fastpng": encoder}
    if args.onnx:
        if device != "cuda":
            raise RuntimeError("GPU required for the requested ORT CUDA comparison")
        engines.update(ort_fp32=onnx_encoder(model,torch.float32,device),
                       ort_fp16=onnx_encoder(model,torch.float16,device))
    paths = sorted((ROOT/"data/bottle/test").glob("*/*.png"))
    def inspect(path, name):
        ticks = [perf_counter()]
        orig = read_image(path)
        ticks.append(perf_counter())
        pic = orig
        if name == "torch_aligned":
            center = bottle_center(pic)
            if center is not None:
                pic = warp(pic,shift_matrix(pic, center, cfg["target_center"]))
        pic, _ = correct_exposure(pic,light)
        x = tensor(pic).unsqueeze(0).to(device)
        sync()
        ticks.append(perf_counter())
        feat = engines[name](x)
        sync()
        ticks.append(perf_counter())
        score, heat = search(model,feat)
        sync()
        ticks.append(perf_counter())
        value = score.item()
        heat = heat.squeeze().cpu().numpy()
        _, overlay = visualize(pic,heat,scale)
        drawn, _, _ = regions(overlay,heat,pixel)
        drawn.save(io.BytesIO(),format="PNG",compress_level=1 if name=="torch_fastpng" else 6)
        ticks.append(perf_counter())
        return dict(score=value, total_ms=(ticks[-1]-ticks[0])*1000, **dict(zip(
            ["decode","prepare","features","search_map","render_png"],np.diff(ticks)*1000)))
    for n in engines:
        for p in paths[:5]:
            inspect(p,n)
    # Test mathematical equivalence of the split torch path to the original model.
    first,_ = correct_exposure(read_image(paths[0]),light)
    reference = predict(model,first,device)[0]
    assert abs(reference-inspect(paths[0],"torch")["score"]) < 1e-4
    rows = []
    names=list(engines)
    for rep in range(2):
        for i,p in enumerate(paths):
            k=(i+rep)%len(names)
            for n in names[k:]+names[:k]:
                rows.append(dict(engine=n, path=p.relative_to(ROOT).as_posix(), repeat=rep,
                                 **inspect(p,n)))
    df=pd.DataFrame(rows)
    base=df[df.engine.eq("torch")].set_index(["path","repeat"]).score
    summary=[]
    for name,g in df.groupby("engine",sort=False):
        ref=base.reindex(pd.MultiIndex.from_frame(g[["path","repeat"]])).to_numpy()
        summary.append(dict(engine=name,n=len(g),p50_ms=g.total_ms.median(),p95_ms=g.total_ms.quantile(.95),
                            fps=1000/g.total_ms.mean(),max_delta=float(abs(g.score-ref).max()),
                            flips=int(((g.score>low)!=(ref>low)).sum()),
                            **g[["decode","prepare","features","search_map","render_png"]].mean().to_dict()))
    for file,frame in (("latency.csv",df),("latency_summary.csv",pd.DataFrame(summary))):
        tmp=OUT/(file+".tmp")
        frame.to_csv(tmp,index=False)
        tmp.replace(OUT/file)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__":
    main()

