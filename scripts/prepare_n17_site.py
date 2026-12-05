"""预览 N17 V3 四路口跨序列划分，--apply 才在硬盘发布。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from occluactisafe.experiments.detector_site_partition import encode, frozen_partition
from occluactisafe.experiments.run_store import now
from plot_n17_model_comparison import publish_directory
from prepare_n17_research import verify_existing

WORK = Path('02_运行产物/n17_site_20261205/partition')


def prepare(index, output, apply=False):
    try:
        payloads = frozen_partition(index)
        if os.path.lexists(output):
            verify_existing(output, payloads)
        elif apply:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent, prefix='.v3-partition-') as tmp:
                staging = Path(tmp) / '待发布'
                staging.mkdir()
                for name, data in payloads.items():
                    (staging / name).write_bytes(data)
                verify_existing(staging, payloads)
                try:
                    publish_directory(staging, output)
                except FileExistsError:
                    verify_existing(output, payloads)
        split = json.loads(payloads['split.json'])
        return dict(status='verified' if output.exists() else 'preview', output=str(output),
                    train=len(split['train_keys']), dev=len(split['dev_keys']), confirm=split['confirmation_frames'],
                    sites=split['site_camera_frame_counts'], strata=split['train_strata'],
                    sha256={name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()})
    except Exception as exc:
        if apply:
            output.parent.mkdir(parents=True, exist_ok=True)
            with (output.parent / f'V3划分失败_{uuid4().hex}.json').open('xb') as failure:
                failure.write(encode(dict(time=now(), source=str(index), output=str(output), error=repr(exc))))
        raise


def main(argv=None):
    opts = runpy.run_path(str(ROOT / 'configs/experiments/n17_local_fast.py'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=Path(opts['INPUT_ROOT']) / 'data/逐帧数据索引.jsonl')
    parser.add_argument('--output', type=Path, default=Path(opts['OUTPUT_ROOT']) / WORK)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    print(json.dumps(prepare(ROOT / args.index, ROOT / args.output, args.apply), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
