"""从清华发布的独立 TFD-Example ZIP 按范围读取训练样例，核对项目训练划分。"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
from uuid import uuid4
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occluactisafe.data.spd_lidar_inputs import PublicParts


DRIVE_ID = "1-Ri92z6rkH14vAOFOx5xhfzvFxBptgAA"
ROOT = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset"))
N07 = "artifacts/n07/fcb1259dedf24738a9265586e9f4df38"
BLOCK = 128 * 1024


class DriveZip(io.RawIOBase):
    """对同一公开 ZIP 的有界范围请求，保存中央目录和成员的真实下载范围。"""

    def __init__(self):
        super().__init__()
        self.parts = PublicParts([DRIVE_ID])
        self.size = self.parts.sizes[0]
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("invalid whence")
        new = (0, self.pos, self.size)[whence] + offset
        if new < 0:
            raise OSError("negative seek")
        self.pos = new
        return new

    @lru_cache(maxsize=12)
    def block(self, number):
        start = number * BLOCK
        return self.parts.read(0, start, min(BLOCK, self.size - start))

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        result = bytearray()
        while self.pos < end:
            number, inside = divmod(self.pos, BLOCK)
            chunk = self.block(number)[inside:inside + end - self.pos]
            if not chunk:
                raise OSError("short ZIP range")
            self.pos += len(chunk)
            result.extend(chunk)
        return bytes(result)

    def close(self):
        self.block.cache_clear()
        self.parts.session.close()
        super().close()


def save_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"已有文件内容不同: {path}")
        return
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def prepare(root):
    known_training = {PurePosixPath(r["source_file"]).name for r in
                      json.loads((root / N07 / "train_targets.json").read_text("utf-8"))
                      if "/vehicle-trajectories/train/" in r["source_file"]}
    output = root / "补充输入/N20/清华TFD官方样例"
    output.mkdir(parents=True, exist_ok=True)
    with DriveZip() as resource, zipfile.ZipFile(resource) as archive:
        candidates = []
        dirs = Counter()
        for info in archive.infolist():
            p = PurePosixPath(info.filename)
            if p.suffix.lower() == ".csv" and "__MACOSX" not in p.parts and not p.name.startswith("."):
                dirs[p.parent.as_posix()] += 1
                if ("vehicle-trajectories" in p.parts and p.name in known_training
                        and not {"test", "val", "validation"}.intersection(p.parts)):
                    candidates.append(info)
        print(dict(dirs), flush=True)
        if not candidates:
            raise ValueError("样例包找不到可对照正式训练身份的车端场景")
        scene = min(candidates, key=lambda info: info.filename)
        raw = archive.read(scene)
        name = PurePosixPath(scene.filename).name
        original = root / "V2X-Seq-TFD/cooperative-vehicle-infrastructure/vehicle-trajectories/train" / name
        sha = hashlib.sha256(raw).hexdigest()
        if original.read_bytes() != raw:
            raise ValueError("同名官方样例和本地正式训练成员字节不一致")
        save_once(output / name, raw)
        record = {"source": f"https://drive.google.com/file/d/{DRIVE_ID}/view",
                  "official_readme": "https://github.com/AIR-THU/DAIR-V2X-Seq#dataset-download",
                  "zip_bytes": resource.size, "zip_entries": len(archive.infolist()),
                  "eligible_train_members": len(candidates), "member": scene.filename,
                  "file": name, "bytes": len(raw), "crc32": f"{scene.CRC:08x}", "sha256": sha,
                  "identical_local_training_file": original.relative_to(root).as_posix(),
                  "role": "official_example_also_in_project_train", "range_requests": resource.parts.audit}
        receipt = output / "官方成员下载核对.json"
        # 范围日志允许各次网络传输不同，原回执始终保留。
        if receipt.exists():
            previous = json.loads(receipt.read_text("utf-8"))
            if any(previous.get(k) != v for k, v in record.items() if k != "range_requests"):
                raise ValueError("现有样例身份回执冲突")
        else:
            save_once(receipt, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())
        print(output / name, sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    prepare(parser.parse_args().dataset_root.resolve())
