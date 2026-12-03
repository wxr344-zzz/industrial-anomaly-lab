"""Download one MVTec AD category, pin mirror revision and verify file hashes."""
import argparse, shutil, tempfile
import concurrent.futures, hashlib, json, time, urllib.request, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REPO = "foersben/mvtec-ad"
def read_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="bottle",
                        choices="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split())
    category = parser.parse_args().category
    revision = "c75b39616f84db43677bcc8228caaafaf5096d7f"
    files = read_json(f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/{category}?recursive=true&limit=1000")
    files = [f for f in files if f["type"] == "file" and f["path"].endswith(".png")]
    if not files or not any(f["path"].startswith(category + "/train/good/") for f in files):
        raise ValueError(f"Invalid mirror listing for {category}")
    def fetch(item):
        dest = ROOT / "data" / item["path"]
        if not dest.resolve().is_relative_to((ROOT / "data" / category).resolve()):
            raise ValueError("Unexpected file path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        expected = item.get("lfs", {}).get("oid")
        def valid(path):
            if not path.exists() or path.stat().st_size != item["size"]:
                return False
            raw = path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest() if expected else hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
            return actual == (expected or item["oid"])
        if not valid(dest):
            for attempt in range(4):
                try:
                    url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{item['path']}?download=true"
                    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
                        partial = Path(folder) / "download.png"
                        subprocess.run([shutil.which("curl") or "curl.exe","-sS","-L","--fail",
                                        "--connect-timeout","15","--max-time","90","-o",str(partial),url],
                                       check=True, capture_output=True)
                        if not valid(partial):
                            raise ValueError(f"Hash mismatch: {dest}")
                        partial.replace(dest)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        return {"path":item["path"], "bytes":dest.stat().st_size, "sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for record in pool.map(fetch, files):
            records.append(record)
            if len(records) % 25 == 0:
                print(f"Verified {len(records)}/{len(files)}", flush=True)
    manifest = {"source":REPO,"revision":revision,"original_source":"https://www.mvtec.com/research-teaching/datasets/mvtec-ad","license":"CC-BY-NC-SA-4.0","files":records}
    (ROOT/"reports").mkdir(exist_ok=True)
    manifest_name = "download_manifest.json" if category == "bottle" else f"{category}_manifest.json"
    (ROOT/"data"/manifest_name).write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Done: {len(records)} files; {sum(x['bytes'] for x in records)/1e6:.1f} MB",flush=True)
if __name__ == "__main__":
    main()
