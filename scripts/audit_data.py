import hashlib,json,collections
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/"data/download_manifest.json").read_text(encoding="utf-8"))
counts=collections.Counter();hashes={};duplicates=[]
for item in manifest["files"]:
    path=ROOT/"data"/item["path"]
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    assert digest==item["sha256"],f"Changed file: {path}"
    with Image.open(path) as image:image.verify()
    parts=Path(item["path"]).parts;counts["/".join(parts[:3])]+=1
    if parts[1] in ("train","test"):
        if digest in hashes:duplicates.append([hashes[digest],item["path"]])
        hashes[digest]=item["path"]
assert not duplicates,f"Duplicate images: {duplicates}"
assert counts["bottle/train/good"]==209 and sum(v for k,v in counts.items() if k.startswith("bottle/test/"))==83
result={"counts":dict(counts),"byte_identical_image_duplicates":duplicates,"all_images_decodable":True,"all_manifest_hashes_valid":True,"mirror_revision":manifest["revision"]}
(ROOT/"reports/data_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
