"""取得 HiVT 原论文所用 Argoverse 1.1 的官方预测样例和矢量地图。"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


RELEASE = "https://www.argoverse.org/av1.html"
BASE = "https://s3.amazonaws.com/argoverse/datasets/av1.1/tars/"
PACKAGES = {
    "forecasting_sample_v1.1.tar.gz": "6c835f142cc31c158bbc978fdf0604508d0ff95f973b2875169d809dd4084a93",
    "hd_maps.tar.gz": "f83575964f3d8a8f2fe1d072ee674278b48b68793c83fc996bc3907400591527",
}
DEFAULT = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")) / "补充输入/N20/argoverse_av1_1"


def digest(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(stream):
    h = sha256()
    while chunk := stream.read(1024 * 1024):
        h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    if dest.is_file():
        return
    partial = dest.with_name(dest.name + "." + uuid4().hex + ".part")
    errors = []
    for attempt in range(6):
        opener = build_opener() if attempt % 2 else build_opener(ProxyHandler({}))
        try:
            with opener.open(Request(url, headers={"User-Agent": "OccluActiSafe-N20"}), timeout=30) as response:
                if response.status != 200:
                    raise OSError(f"unexpected status {response.status}")
                length = response.headers.get("Content-Length")
                with partial.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
                if length and partial.stat().st_size != int(length):
                    raise OSError("incomplete archive")
            with tarfile.open(partial, "r:gz") as package:
                if not package.next():
                    raise OSError("empty archive")
            partial.replace(dest)
            return
        except (OSError, tarfile.TarError) as error:
            errors.append(repr(error))
            print(f"{dest.name} attempt {attempt+1}: {error}", flush=True)
            partial.unlink(missing_ok=True)
            time.sleep(min(attempt + 1, 5))
    raise RuntimeError(f"{url}: {errors}")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    archives, records = {}, []
    for name, expected_hash in PACKAGES.items():
        path = root / name
        fetch(BASE + name, path)
        actual_hash = digest(path)
        if actual_hash != expected_hash:
            raise ValueError(f"{name}: downloaded archive differs from the N20 release fingerprint")
        archives[name] = {"url": BASE + name, "bytes": path.stat().st_size, "sha256": actual_hash}
        wanted = ".xml" if name == "hd_maps.tar.gz" else ".csv"
        found = 0
        with tarfile.open(path, "r:gz") as package:
            for member in package:
                key = PurePosixPath(member.name)
                if not member.isfile() or any(p.startswith(".") for p in key.parts):
                    continue
                if key.suffix.lower() != wanted:
                    continue
                target = root / ("scenes" if wanted == ".csv" else "maps") / key.name
                target.parent.mkdir(exist_ok=True)
                with package.extractfile(member) as source:
                    if target.exists():
                        if digest(target) != sha256_file(source):
                            raise ValueError(f"different existing member {target}")
                    else:
                        temporary = target.with_name(target.name + "." + uuid4().hex + ".part")
                        with temporary.open("xb") as output:
                            shutil.copyfileobj(source, output)
                        temporary.replace(target)
                records.append({"package": name, "member": member.name, "file": target.relative_to(root).as_posix(),
                                "bytes": target.stat().st_size, "sha256": digest(target)})
                found += 1
        if not found:
            raise ValueError(f"{name}: no official {wanted} files")
        print(f"{name}: {found} published files", flush=True)
    if len({r["file"] for r in records}) != len(records):
        raise ValueError("duplicate archive member name")
    receipt = {"official_release": RELEASE, "domain": "Argoverse 1.1 native HiVT example",
               "packages": archives, "members": records}
    output = root / "原生样例来源与成员哈希.json"
    data = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()
    if output.exists() and output.read_bytes() != data:
        raise ValueError("existing official source receipt differs")
    if not output.exists():
        tmp = output.with_suffix("." + uuid4().hex + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(output)
    print(output, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    prepare(parser.parse_args().root.resolve())
