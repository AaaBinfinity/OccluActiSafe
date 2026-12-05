"""准备 HiVT 作者发布的 Argoverse 原版网络；与清华 TFD 版分目录冻结。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

from prepare_n20_hivt import prepare_compat, root_path


REPO = "ZikangZhou/HiVT"
COMMIT = "6876656ce7671982ebdc29113aaaa028c2931518"
URL = f"https://codeload.github.com/{REPO}/zip/{COMMIT}"


def archive_bytes():
    for attempt in range(8):
        opener = build_opener(ProxyHandler({})) if attempt % 2 == 0 else build_opener()
        try:
            with opener.open(Request(URL, headers={"User-Agent": "OccluActiSafe-N20"}), timeout=25) as stream:
                return stream.read()
        except OSError:
            if attempt == 7:
                raise


def prepare_weight(root):
    receipt = root / "作者64维权重来源.json"
    target = root / "weights/作者HiVT64.ckpt"
    if receipt.exists() and target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == json.loads(receipt.read_bytes())["sha256"]:
        return
    package = archive_bytes()
    if hashlib.sha256(package).hexdigest() != json.loads((root/"原作者版本与来源.json").read_bytes())["archive_sha256"]:
        raise ValueError("原作者压缩包身份改变")
    with ZipFile(BytesIO(package)) as archive:
        choices = [name for name in archive.namelist() if name.endswith(".ckpt") and "64" in name]
        if len(choices) != 1:
            raise ValueError(f"作者HiVT64权重不唯一 {choices}")
        data = archive.read(choices[0])
    if data.startswith(b"version https://git-lfs"):
        raise ValueError("作者存储的是 LFS 指针，不能用作模型权重")
    target.parent.mkdir(exist_ok=True)
    if target.exists() and target.read_bytes() != data:
        raise ValueError("已有权重不同")
    target.write_bytes(data)
    receipt.write_text(json.dumps(dict(commit=COMMIT,url=URL,member=choices[0],sha256=hashlib.sha256(data).hexdigest(),
                                       bytes=len(data)),indent=2),encoding="utf8")


def prepare(root):
    base = root / "upstream"
    manifest = root / "原作者版本与来源.json"
    base.mkdir(parents=True, exist_ok=True)
    if manifest.is_file():
        records = json.loads(manifest.read_bytes())
        if records["commit"] != COMMIT:
            raise ValueError("原作者提交号不匹配")
        for item in records["files"]:
            if hashlib.sha256((base / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"原作者源码改变 {item['path']}")
        prepare_compat(root, records["files"], prefix="")
        return manifest
    package = archive_bytes()
    rows = []
    prefix = f"HiVT-{COMMIT}/"
    with ZipFile(BytesIO(package)) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            name = info.filename[len(prefix):]
            if not (name.startswith(("models/", "metrics/", "losses/")) or
                    name in {"LICENSE", "README.md", "utils.py", "datasets/argoverse_v1_dataset.py"}):
                continue
            path = (base / name).resolve()
            if not path.is_relative_to(base.resolve()):
                raise ValueError("作者源文件路径越界")
            data = archive.read(info)
            if path.is_file() and path.read_bytes() != data:
                raise ValueError(f"已存在的原作者文件不一致 {name}")
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                path.write_bytes(data)
            rows.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    if not {"LICENSE", "utils.py", "models/hivt.py", "datasets/argoverse_v1_dataset.py"}.issubset(r["path"] for r in rows):
        raise ValueError("官方仓库未包含所需许可、数据或模型")
    prepare_compat(root, rows, prefix="")
    manifest.write_text(json.dumps(dict(repo=REPO,commit=COMMIT,url=URL,
        archive_sha256=hashlib.sha256(package).hexdigest(),files=rows),ensure_ascii=False,indent=2),encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root_path()/"作者原版")
    parser.add_argument("--weight", action="store_true")
    parser.add_argument("--dependencies", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    print(prepare(root))
    if args.weight:
        prepare_weight(root)
    if args.dependencies:
        subprocess.run(["uv","pip","install","--python",sys.executable,"--target",str(root/"packages"),
                        "--no-deps","pandas==2.2.3","pytz==2025.2"],check=True)
