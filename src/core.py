"""Shared raw Anomalib models, preprocessing and local inference."""
import os
from pathlib import Path
from functools import lru_cache
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT/"cache/torch"))
os.environ.setdefault("HF_HOME", str(ROOT/"cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"cache/matplotlib"))
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

SIZE = 224
@lru_cache(maxsize=2)
def image_transform(size):
    if size not in (224, 320):
        raise ValueError("Supported input sizes: 224, 320")
    return v2.Compose([
        v2.Resize((size, size), antialias=True),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def checkpoint_path(name, size=SIZE):
    if name not in ("patchcore", "padim") or size not in (224, 320):
        raise ValueError("Unknown model configuration")
    suffix = "" if size == SIZE else f"_{size}"
    return ROOT / "models" / f"{name}{suffix}.pt"


def read_image(source, max_pixels=None):
    with Image.open(source) as im:
        if max_pixels is not None and im.width * im.height > max_pixels:
            raise ValueError(f"Image exceeds the {max_pixels:,} pixel limit.")
        return ImageOps.exif_transpose(im).convert("RGB").copy()
def tensor(image, size=SIZE):
    return image_transform(size)(image)
def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"
def build_model(name, pretrained=False):
    if name == "patchcore":
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        return PatchcoreModel(layers=["layer2","layer3"],backbone="resnet18",pre_trained=pretrained,num_neighbors=9)
    if name == "padim":
        from anomalib.models.image.padim.torch_model import PadimModel
        return PadimModel(layers=["layer1","layer2","layer3"],backbone="resnet18",pre_trained=pretrained,n_features=100)
    raise ValueError(f"Unsupported model: {name}")
def load_model(name, device=None, size=SIZE):
    device = device or device_name()
    # Only locally generated tensor/state checkpoints are accepted; never unpickle uploads.
    checkpoint = torch.load(checkpoint_path(name, size),map_location="cpu",weights_only=True)
    model = build_model(name)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint, device
@torch.inference_mode()
def predict(model, image, device, size=SIZE):
    import time
    inp = tensor(image, size).unsqueeze(0).to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = model(inp)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = (time.perf_counter()-started)*1000
    return float(result.pred_score.flatten()[0].cpu()), result.anomaly_map.squeeze().cpu().numpy(), elapsed

def visualize(image, anomaly_map, scale):
    from matplotlib import colormaps
    base = np.asarray(image.resize(anomaly_map.shape[::-1]),dtype=np.float32)/255
    normalized = np.clip(anomaly_map / max(float(scale),1e-8),0,1)
    heat = colormaps["inferno"](normalized)[...,:3]
    overlay = np.clip(0.55*base+0.45*heat,0,1)
    return Image.fromarray((heat*255).astype("uint8")),Image.fromarray((overlay*255).astype("uint8"))
