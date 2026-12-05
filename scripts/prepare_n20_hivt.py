"""准备清华 TFD 的官方 HiVT 固定源码。如需安装兼容依赖，显式加 --dependencies。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from urllib.request import Request, urlopen


COMMIT = "8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c"
TREE = "effb893df98a4bcd6ccb622462e101bfa6021959"
REPO = "AIR-THU/DAIR-V2X-Seq"
PACKAGES = ("torch-geometric==2.7.0", "pytorch-lightning==2.5.5", "torchmetrics==1.8.2",
            "lightning-utilities==0.15.2", "tqdm==4.67.1", "aiohttp==3.13.2",
            "xxhash==3.6.0", "aiosignal==1.4.0", "attrs==25.4.0", "frozenlist==1.8.0",
            "multidict==6.7.0", "propcache==0.4.1", "yarl==1.22.0", "aiohappyeyeballs==2.6.1")


def root_path():
    dataset = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset"))
    return Path(os.environ.get("N20_HIVT_ROOT", dataset / "environments/n20_hivt"))


def fetch(urls):
    errors = []
    for url in urls:
        for _ in range(3):
            try:
                with urlopen(Request(url, headers={"User-Agent":"OccluActiSafe-N20"}), timeout=18) as stream:
                    return stream.read()
            except OSError as exc:
                errors.append(str(exc))
    raise RuntimeError(f"官方固定文件不可用：{urls[0]}；{errors[-1]}")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "upstream"
    source.mkdir(exist_ok=True)
    url = f"https://api.github.com/repos/{REPO}"
    commit = json.loads(fetch([f"{url}/commits/{COMMIT}"]))
    if commit["sha"] != COMMIT or commit["commit"]["tree"]["sha"] != TREE:
        raise ValueError("官方提交或根树身份改变")
    catalog = json.loads(fetch([f"{url}/git/trees/{TREE}?recursive=1"]))
    if catalog["truncated"]:
        raise ValueError("官方 Git 树不完整")
    entries = [r for r in catalog["tree"] if r["type"] == "blob" and (
        r["path"].startswith("projects/HiVT_plugin/") or r["path"] in
        ("README.md", "docs/get_started.md", "docs/benchmarks/vic-traj-forecasting/HiVT/README.md")
        or "/" not in r["path"] and r["path"].lower().startswith("license"))]

    def download(entry):
        relative = entry["path"]
        path = (source / relative).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError("Git 源路径越界")
        if path.exists():
            data = path.read_bytes()
        else:
            data = fetch([f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{relative}",
                          f"https://cdn.jsdelivr.net/gh/{REPO}@{COMMIT}/{relative}"])
        blob = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if len(data) != entry["size"] or blob != entry["sha"]:
            raise ValueError(f"官方 Git blob 不一致：{relative}")
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        return dict(path=relative, git_blob=blob, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(download, entries))
    manifest = dict(repo=REPO, commit=COMMIT, tree=TREE, files=files)
    dest = root / "官方源码与版本.json"
    if dest.exists() and json.loads(dest.read_bytes()) != manifest:
        raise ValueError("旧源码清单与官方 Git 对象不匹配")
    if not dest.exists():
        dest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    prepare_compat(root, files)
    return dest


def prepare_compat(root, files):
    """在独立副本中适配库接口；保留作者的网络、注意力掩码及许可头。"""
    fixed = root / "compat"
    changes = []
    for r in files:
        prefix = "projects/HiVT_plugin/"
        if not r["path"].startswith(prefix):
            continue
        relative = r["path"][len(prefix):]
        path = root / "upstream" / r["path"]
        dest = fixed / relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        if relative in ("metrics/ade.py", "metrics/fde.py", "metrics/mr.py"):
            pattern = "compute_on_step=compute_on_step, "
            replacement = ""
        elif relative == "models/local_encoder.py":
            pattern = "src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:"
            replacement = "src_key_padding_mask: Optional[torch.Tensor] = None, is_causal: bool = False) -> torch.Tensor:"
        else:
            if not dest.exists():
                shutil.copyfile(path, dest)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"官方兼容目录内已有不同文件：{relative}")
            continue
        raw = path.read_bytes()
        if raw.count(pattern.encode()) != 1:
            raise ValueError(f"已核实的上游兼容位置改变：{relative}")
        patched = raw.replace(pattern.encode(),replacement.encode())
        if not dest.exists():
            dest.write_bytes(patched)
        if dest.read_bytes() != patched:
            raise ValueError(f"已有兼容文件 SHA 不符：{relative}")
        changes.append(dict(file=relative, original=r["sha256"], sha256=hashlib.sha256(patched).hexdigest()))
    receipt = root / "运行时兼容文件.json"
    if receipt.is_file() and json.loads(receipt.read_bytes()) != changes:
        raise ValueError("兼容收据不匹配")
    if not receipt.exists():
        receipt.write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root_path())
    parser.add_argument("--dependencies", action="store_true")
    parser.add_argument("--dependencies-only", action="store_true")
    opts = parser.parse_args()
    if not opts.dependencies_only:
        print(prepare(opts.root), flush=True)
    if opts.dependencies or opts.dependencies_only:
        subprocess.run(["uv","pip","install","--python",sys.executable,"--target",str(opts.root/"packages"),
                        "--no-deps",*PACKAGES], check=True)
