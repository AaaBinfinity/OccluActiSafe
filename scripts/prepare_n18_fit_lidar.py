"""按公开 ZIP 分卷字节范围补齐 N18 拟合路面标定用 PCD，支持 IDE 直接运行。"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from occluactisafe.data.spd_lidar_inputs import AUTHOR_README, FOLDER, PARTS, SPLIT_SHA, PublicParts, directory, member, select_fit_frames
from occluactisafe.data.adapters.spd import sha256_file


def publish(path,value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    data = args.data_root.resolve()
    out = args.output.resolve() if args.output else data/"补充输入/N18/n18_spd_fit_lidar_v1"
    out.mkdir(parents=True,exist_ok=True)
    wanted = select_fit_frames(data)
    manifest = out/"拟合点云来源与完整性.json"
    proof = (json.loads(manifest.read_text("utf-8")) if manifest.exists() else
             dict(release=AUTHOR_README,publisher_folder=FOLDER,split_sha256=SPLIT_SHA,selection=wanted,frames=[],sides={}))
    if proof["selection"] != wanted or proof["split_sha256"] != SPLIT_SHA:
        raise ValueError("此目录已冻结其他拟合数据")
    complete = {r["key"]:r for r in proof["frames"]}
    for old in complete.values():
        if sha256_file(Path(old["absolute_path"])) != old["sha256"]:
            raise ValueError("已核验点云内容改变")
    if proof.get("status") == "completed" and len(complete)==len(wanted):
        print(str(manifest))
        return
    proof["status"] = "running"
    publish(manifest,proof)
    try:
        for side,ids in PARTS.items():
            todo = [r for r in wanted if r["side"] == side and r["key"] not in complete]
            if not todo:
                continue
            parts = PublicParts(ids)
            try:
                entries, info = directory(parts)
                proof["sides"][side] = dict(**info,public_file_ids=list(ids),part_sizes=parts.sizes,requests=parts.audit)
                print(side,info,flush=True)
                for row in todo:
                    filename = PurePosixPath(row["official_pointcloud_path"]).name
                    if filename != row["frame_id"]+".pcd" or filename not in entries:
                        raise ValueError("官方选定帧在分卷中不存在")
                    rec = entries[filename]
                    target = out/side/row["sequence_id"]/filename
                    if target.exists():
                        raise FileExistsError(f"遇到无来源登记的已有文件：{target}")
                    raw = member(parts,rec)
                    sha = hashlib.sha256(raw).hexdigest()
                    target.parent.mkdir(parents=True,exist_ok=True)
                    temporary = target.with_suffix(".pcd.partial")
                    temporary.write_bytes(raw)
                    if sha256_file(temporary) != sha:
                        raise IOError("落盘后 SHA-256 错误")
                    temporary.replace(target)
                    header = raw[:2048].split(b"DATA ",1)[1].splitlines()[0].decode("ascii")
                    proof["frames"].append(dict(row,absolute_path=str(target),sha256=sha,pcd_encoding=header,
                       bytes=len(raw),crc32=f'{rec["crc"]:08x}',zip_member=rec["name"].decode("utf-8"),
                       disk=rec["disk"],disk_local_offset=rec["offset"],compressed_bytes=rec["compressed"]))
                    publish(manifest,proof)
                    print(row["key"],len(raw),sha[:16],flush=True)
            finally:
                parts.session.close()
                if side in proof["sides"]:
                    proof["sides"][side]["requests"]=parts.audit
        if {r["key"] for r in proof["frames"]} != {r["key"] for r in wanted}:
            raise ValueError("缺少已登记的拟合点云")
        proof["status"]="completed"
        proof["total_pcd_bytes"]=sum(r["bytes"] for r in proof["frames"])
        publish(manifest,proof)
        print(str(manifest),sha256_file(manifest),flush=True)
    except Exception as exc:
        proof["status"]="interrupted"
        proof.setdefault("failures",[]).append(repr(exc))
        publish(manifest,proof)
        raise


if __name__=="__main__":
    main()
