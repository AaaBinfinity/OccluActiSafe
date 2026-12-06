"""过程图片归档到移动硬盘原运行目录；中文命名，仓库只保存位置与哈希。"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import os
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_ROOT = Path("H:/OccluActiSafeDataset/artifacts")
ARCHIVE_ROOT = PROJECT_ROOT / "docs/过程图"
NAMES = {
    "trajectory_preview": "轨迹预览", "epoch_validation": "逐轮验证指标",
    "step_optimization": "逐步优化指标", "step_resources": "逐步资源占用",
    "step_training": "逐步训练指标", "loss_validation_curves": "训练损失与验证曲线",
    "overfit_step_curves": "匀速拟合逐步诊断", "capacity_queue": "通信容量与排队",
    "duplex_timing": "双向通信时序", "association_gates": "跨源关联与门控",
    "source_filter_history": "来源滤波与历史状态", "geometry_intervals": "车体几何与区间细分",
    "raw_scores_coverage": "原始风险评分与时域覆盖", "visibility_constraints": "可见性与未知区域约束",
    "frame_4_1": "中断时未归类传感器帧_4_1",
}
EXTENSIONS = {".png", ".svg", ".jpg", ".jpeg", ".webp", ".gif"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    """先写同目录临时文件再原子替换，避免直接截断现有清单。"""
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_raw(path,raw)


def write_raw(path,raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".图片清单-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name); stream.write(raw)
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except OSError as exc:
                if attempt == 7 or (not isinstance(exc, PermissionError) and exc.errno != 22): raise
                time.sleep(.1 * (attempt + 1))
    finally:
        if temporary is not None and temporary.exists(): temporary.unlink()


def contained(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()): raise ValueError("图片路径越界")
    return target


def load_catalog(root,path):
    """兼容旧完整清单与新摘要；外置完整清单须先校验哈希、大小及数量。"""
    raw=read(path)
    if raw.get('schema_version')!='process-images-3-summary':return raw
    reference=raw['full_catalog'];relative=Path(reference['artifact_path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('完整清单引用必须为硬盘内相对路径')
    full=contained(root,relative)
    if not full.is_file() or sha(full)!=reference['sha256'] or full.stat().st_size!=reference['bytes']:
        raise ValueError('外置图片完整清单缺失或哈希/大小不符')
    catalog=read(full)
    if len(catalog['images'])!=raw['image_count']:raise ValueError('外置图片清单数量不符')
    return catalog


def store_full_catalog(root,raw):
    """按内容哈希保存实际完整清单；旧摘要引用的文件永不覆盖。"""
    digest=hashlib.sha256(raw).hexdigest()
    relative=Path('公共管理/01_图片与迁移核验')/f'过程图片完整清单_{digest}.json'
    target=contained(root,relative)
    if target.exists():
        if sha(target)!=digest:raise ValueError('完整清单同名内容冲突')
    else:write_raw(target,raw)
    if sha(target)!=digest:raise ValueError('完整清单落盘哈希不符')
    return dict(artifact_path=relative.as_posix(),sha256=digest,bytes=len(raw))


def publish_catalog(root,path,catalog,migrated=None):
    raw=(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    reference=store_full_catalog(root,raw)
    summary=dict(schema_version='process-images-3-summary',storage='external_artifacts',
        path_base='本机实际移动硬盘项目artifacts目录',image_count=len(catalog['images']),full_catalog=reference)
    if migrated is not None:summary['migrated_repository_catalog']=migrated
    # 必须先完整落盘，再原子替换Git摘要；摘要写失败时旧引用和原图均可继续复核。
    write(path,summary)


def verify(root, catalog):
    checked_manifests = {}
    for entry in catalog["images"]:
        target = contained(root, entry["artifact_path"])
        if not target.is_file() or sha(target) != entry["sha256"]:
            raise ValueError(f"硬盘图片缺失或哈希不符：{target}")
        if 'media_role' in entry:
            manifest = contained(root, entry['plot_manifest_original_path'])
            if manifest not in checked_manifests:
                checked_manifests[manifest] = sha(manifest)
            if checked_manifests[manifest] != entry['plot_manifest_sha256']:
                raise ValueError(f'图片来源清单哈希改变：{manifest}')
    return len(catalog["images"])


def artifact_images(root, discover_under=None):
    """只扫描真实节点目录；跳过last/旧路径联接及工具缓存，避免重复或循环。"""
    if discover_under is None:
        starts = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()
                  and not getattr(p.lstat(), 'st_reparse_tag', 0)
                  and (re.fullmatch(r'n\d{2}(?:_.*)?', p.name) or p.name == '节点资料')]
    else:
        scopes = [discover_under] if isinstance(discover_under, (Path, str)) else discover_under
        starts = []
        for scope in scopes:
            relative = Path(scope)
            parts = relative.parts
            if (len(parts) < 2 or parts[0] != '节点资料' or '..' in parts
                    or not re.fullmatch(r'N\d{2}.+', parts[1])
                    or len(parts) > 2 and parts[2] not in ('02_运行产物', '03_验收证据', '04_开发与复核')
                    or parts[1:4] == ('N17_检测器比较', '02_运行产物', '冻结数据')):
                raise ValueError('限定发现范围须为真实节点或其运行、验收、开发目录')
            start = root / relative
            if not start.is_dir() or start.resolve() != root.resolve() / relative:
                raise ValueError('限定节点目录缺失或经过联接')
            if any(start.is_relative_to(other) or other.is_relative_to(start) for other in starts):
                raise ValueError('限定发现目录重复或互相包含')
            starts.append(start)
    for start in sorted(starts):
        for current, directories, files in os.walk(start, followlinks=False):
            parent = Path(current)
            raw = parent/'冻结数据'
            if raw.relative_to(root).as_posix() == '节点资料/N17_检测器比较/02_运行产物/冻结数据' and raw.is_dir():
                proof = read(raw/'数据清单.json')
                index = raw/'逐帧数据索引.jsonl'
                if proof.get('status') != 'completed' or not index.is_file() or sha(index) != proof.get('index_sha256'):
                    raise ValueError('冻结RGB数据缓存缺少有效清单，拒绝猜测归档范围')
                directories.remove('冻结数据')  # 原始RGB的硬链接，不属于生成的过程图。
            directories[:] = sorted(name for name in directories
                                    if not getattr((parent/name).lstat(), 'st_reparse_tag', 0)
                                    and not (parent/name).is_symlink())
            for name in sorted(files):
                path = parent/name
                if path.suffix.lower() in EXTENSIONS and not path.is_symlink():
                    yield path


def image_provenance(folder, artifacts_root):
    """从采集或绘图程序的原始清单获取图片身份与文件哈希，用于交叉核验。"""
    manifests = [('同步RGB与采集位姿.json', 'capture_rgb', 'rgb'),
                 ('独立逐帧足迹与可见像素.json', 'offline_instance', 'instance')]
    figure_manifests = sorted({*folder.glob('*图表来源与哈希.json'), *folder.glob('*图来源与哈希.json')})
    manifests.extend((path.name, 'figure', None) for path in figure_manifests)
    images = {}
    for name, role, key in manifests:
        manifest = folder / name
        if not manifest.is_file():
            continue
        value = read(manifest)
        digest = sha(manifest)
        if key:
            records = [(r[key], r[key + '_sha256']) for r in value]
        elif 'assets' in value:
            records = [(r['path'], r['sha256']) for r in value['assets']]
        elif 'samples' in value:
            records = [(r['path'], r['sha256']) for sample in value['samples'] for r in sample['files']]
        else:
            records = [(r.get('file', r.get('name')), r['sha256'])
                       for r in (value['outputs'] if 'outputs' in value else value['files'])]
        for image, checksum in records:
            if not image or Path(image).name != image or image in images:
                raise ValueError(f'图片来源清单文件名不合法或重复：{manifest}')
            if not (folder / image).is_file():
                raise ValueError(f'图片来源清单引用的文件缺失：{folder / image}')
            images[image] = (checksum, dict(media_role=role,
                plot_manifest_original_path=manifest.relative_to(artifacts_root).as_posix(),
                plot_manifest_sha256=digest))
    return images


def archive(artifacts_root=ARTIFACTS_ROOT, archive_root=ARCHIVE_ROOT, *, verify_only=False, discover_under=None):
    artifacts_root, archive_root = Path(artifacts_root).resolve(), Path(archive_root).resolve()
    if not archive_root.is_relative_to(PROJECT_ROOT): raise ValueError("元数据目录必须位于项目内")
    if not artifacts_root.is_dir(): raise FileNotFoundError(f"硬盘产物根未接入：{artifacts_root}")
    if artifacts_root.is_relative_to(PROJECT_ROOT): raise ValueError("图片必须保存到仓库外的实际硬盘目录")
    catalog_path = archive_root / "图片来源与哈希.json"
    legacy = artifacts_root / "仓库归档时图片来源与哈希.json"
    pointer=read(catalog_path) if catalog_path.is_file() else {}
    raw = load_catalog(artifacts_root,catalog_path) if catalog_path.is_file() else (read(legacy) if legacy.is_file() else {"images": []})
    indexed = {}
    for old in raw["images"]:
        relative = old.get("artifact_path", old.get("path"))
        if relative is None: raise ValueError("图片清单缺少路径")
        entry = {"original_artifact_path": old["original_artifact_path"], "artifact_path": relative,
                 "legacy_repository_path": old.get("legacy_repository_path", "docs/过程图/" + relative),
                 "sha256": old["sha256"], "bytes": old["bytes"]}
        for key in ("plot_manifest_original_path", "plot_manifest_sha256", "media_role"):
            if key in old: entry[key] = old[key]
        indexed[entry["original_artifact_path"]] = entry
    catalog = {"schema_version": "process-images-2", "storage": "external_artifacts",
               "path_base": "本机实际移动硬盘项目artifacts目录", "images": list(indexed.values())}
    if verify_only:
        return {"verified": verify(artifacts_root, catalog), "moved": 0}
    archive_root.mkdir(parents=True, exist_ok=True)
    migrated=pointer.get('migrated_repository_catalog')
    if catalog_path.exists() and pointer.get('schema_version')!='process-images-3-summary':
        migrated=store_full_catalog(artifacts_root,catalog_path.read_bytes())
    # 原始入库清单曾被不可变证据索引引用，整份移回硬盘留存，不改写它。
    if raw.get("schema_version") == "process-images-1" and catalog_path.exists():
        if legacy.exists():
            if legacy.read_bytes() != catalog_path.read_bytes(): raise ValueError("原始清单同名冲突")
        else: shutil.move(str(catalog_path), str(legacy))
    moved = 0

    def transfer(source, target, entry):
        nonlocal moved
        if not source.is_file() or sha(source) != entry["sha256"]: raise ValueError(f"源图片缺失或哈希不符：{source}")
        if source == target:
            # 已在硬盘原位且中文命名的新增帧不移动/删除；最后统一原子登记。
            # 中途清单写入失败时原图仍在原路径，可直接重扫续传，避免逐帧重写整个清单。
            indexed[entry["original_artifact_path"]] = entry
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != entry["sha256"]: raise ValueError(f"目标同名内容冲突：{target}")
        elif source != target: shutil.copy2(source, target)
        if sha(target) != entry["sha256"]: raise ValueError(f"目标图片哈希不符：{target}")
        indexed[entry["original_artifact_path"]] = entry
        catalog["images"] = sorted(indexed.values(), key=lambda e: e["original_artifact_path"])
        publish_catalog(artifacts_root,catalog_path,catalog,migrated)
        if source != target: source.unlink(); moved += 1

    for entry in list(indexed.values()):
        target = contained(artifacts_root, entry["artifact_path"])
        source = contained(PROJECT_ROOT, entry["legacy_repository_path"])
        if not source.is_relative_to(archive_root): raise ValueError("旧图片来源必须在过程图目录内")
        if source.exists(): transfer(source, target, entry)
        elif not target.is_file() or sha(target) != entry["sha256"]:
            raise ValueError(f"硬盘图片缺失或哈希不符：{target}")
    # 旧逻辑地址可能通过兼容联接指向新物理目录；按解析后的地址匹配，不重复登记。
    by_path = {contained(artifacts_root, e["artifact_path"]): e for e in indexed.values()}
    source_manifests = {}
    for source in artifact_images(artifacts_root, discover_under):
        source = contained(artifacts_root, source.relative_to(artifacts_root))
        relative = source.relative_to(artifacts_root)
        stem = NAMES.get(source.stem)
        if stem is None:
            if any('\u4e00' <= c <= '\u9fff' for c in source.stem): stem = source.stem
            else: raise ValueError(f"请先为新图类声明中文名称：{source.name}")
        target = contained(artifacts_root, relative.parent / (stem + source.suffix.lower()))
        canonical = target.relative_to(artifacts_root).as_posix()
        entry = by_path.get(target)
        if entry is None:
            entry = {"original_artifact_path": relative.as_posix(), "artifact_path": canonical,
                     "legacy_repository_path": "docs/过程图/" + canonical,
                     "sha256": sha(source), "bytes": source.stat().st_size}
            if relative.parts[:2] in {('节点资料', 'N18_相机标定与视频融合'), ('节点资料', 'N20_官方HiVT基线'),
                                      ('节点资料', 'N21_可靠性时空图预测'), ('节点资料', 'N22_预测模型统一比较')}:
                if source.parent not in source_manifests:
                    source_manifests[source.parent] = image_provenance(source.parent, artifacts_root)
                proof = source_manifests[source.parent].get(source.name)
                if proof is None or proof[0] != entry["sha256"] or source != target:
                    raise ValueError(f'采集或图表原始清单缺失、哈希不符或文件待改名：{source}')
                entry.update(proof[1])
            else:
                manifest = source.parent / "plot_manifest.json"
                if manifest.is_file():
                    entry.update(plot_manifest_original_path=manifest.relative_to(artifacts_root).as_posix(), plot_manifest_sha256=sha(manifest))
            by_path[target] = entry
        if source != target or entry["original_artifact_path"] not in indexed:
            transfer(source, target, entry)
        elif sha(source) != entry["sha256"]: raise ValueError(f"图片内容已改变：{source}")
    catalog["images"] = sorted(indexed.values(), key=lambda e: e["original_artifact_path"])
    verified = verify(artifacts_root, catalog)
    publish_catalog(artifacts_root,catalog_path,catalog,migrated)
    return {"verified": verified, "moved": moved}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, default=ARTIFACTS_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--discover-under", action="append",
                        help="仅在指定真实节点或运行子目录发现新图，可多次指定；仍复核完整图片清单")
    args = parser.parse_args(argv)
    print(json.dumps(archive(args.artifacts_root, verify_only=args.verify_only, discover_under=args.discover_under), ensure_ascii=False))
    return 0


if __name__ == "__main__": raise SystemExit(main())
