"""Check the published experiments and demo with only Python's standard library."""
import base64
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "reports/inspection"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_category(category):
    report = read(ROOT / "reports/benchmarks" / category / "results.json")
    split = report["split"]
    fit, cal = set(split["fit"]), set(split["calibration"])
    assert fit.isdisjoint(cal) and all("/train/good/" in p for p in fit | cal)
    assert {r["summary"]["model"] for r in report["results"]} == {"patchcore","padim"}
    for run in report["results"]:
        summary = run["summary"]
        scores = sorted(run["calibration_scores"])
        assert len(scores) == len(cal) == summary["calibration"] and len(fit)==summary["fit"]
        threshold = scores[math.ceil(.95 * (len(scores)-1))]
        assert threshold == summary["threshold"]
        rows = run["predictions"]
        assert len(set(r["path"] for r in rows))==len(rows)
        assert all(r["alarm"]==(r["score"]>threshold) and "/test/" in r["path"] for r in rows)
        normal = [r for r in rows if r["defect"]=="good"]
        defects = [r for r in rows if r["defect"]!="good"]
        assert len(normal)==summary["normal"] and len(defects)==summary["defects"]
        assert sum(r["alarm"] for r in normal)==summary["fp"]
        assert sum(not r["alarm"] for r in defects)==summary["fn"]
        wins = sum((d["score"]>g["score"])+.5*(d["score"]==g["score"]) for d in defects for g in normal)
        assert math.isclose(wins/(len(normal)*len(defects)),summary["auroc"])


def validate_demo():
    script = (ROOT / "demo/data.js").read_text(encoding="utf-8-sig").strip()
    data = json.loads(script.removeprefix("const study = ").removesuffix(";"))
    with (STUDY/"geometry.csv").open(encoding="utf-8-sig") as f:
        scores = {(r["model"],r["mode"],r["path"]):float(r["score"]) for r in csv.DictReader(f)}
    assert data["models"] == read(STUDY/"profile.json")["models"]
    assert len({item["name"] for item in data["samples"]}) == len(data["samples"]) == 83
    for item in data["samples"]:
        for mode,frame in zip(("clean","jitter","jitter_aligned"),item["images"],strict=True):
            images = [frame["source"]]
            for model in ("patchcore","padim"):
                assert frame[model]["score"] == scores[model,mode,"data/bottle/test/"+item["name"]]
                images.append(frame[model]["overlay"])
            assert all(base64.b64decode(image,validate=True)[8:12]==b"WEBP" for image in images)


def validate_motion():
    with (STUDY/"motion.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    summary = read(STUDY/"motion_summary.json")
    assert len({(r["seed"],r["path"],r["model"]) for r in rows})==len(rows)==830
    for name,stats in summary.items():
        for seed,fp,fn in zip(stats["seeds"],stats["per_seed_fp"],stats["per_seed_fn"],strict=True):
            group=[r for r in rows if r["model"]==name and int(r["seed"])==seed]
            assert len(group)==83
            for index,col in enumerate(["before_alarm","after_alarm"]):
                assert sum(r["good"]=="True" and r[col]=="True" for r in group)==fp[index]
                assert sum(r["good"]=="False" and r[col]=="False" for r in group)==fn[index]
        for metric in ["fp","fn"]:
            pairs=stats["per_seed_"+metric]
            assert list(map(sum,zip(*pairs)))==[stats[metric+"_before"],stats[metric+"_after"]]


if __name__=="__main__":
    for category in ("bottle","metal_nut"):
        validate_category(category)
    validate_demo()
    validate_motion()
    print("Passed: category metrics, offline demo and paired motion study")

