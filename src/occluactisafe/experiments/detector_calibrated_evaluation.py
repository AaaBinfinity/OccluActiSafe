"""N17 已冻车辆操作点的开发与一次确认。工作点不读取帧身份、真值或未来。"""
import argparse
import re
from pathlib import Path

from occluactisafe.perception.operating_point import VehicleOperatingPoint
from . import detector_research_evaluation as ev
from .source_version import source_info


ROUND = 'round01_yolo11n'
PROFILE_NAME = '车辆操作点.json'


def load_profile(path, expected_sha, weight_hashes):
    path = Path(path)
    ev.require(path.name == PROFILE_NAME and isinstance(expected_sha, str) and re.fullmatch('[0-9a-f]{64}',expected_sha)
               and (path.parent/'车辆操作点.sha256').read_text(encoding='utf-8-sig').strip() == expected_sha
               and ev.sha256(path) == expected_sha, '校准谱与事先提供的 SHA 或同目录回执不同')
    manifest = ev.read_json(path.parent/'产物清单.json')
    matches = [m for m in manifest if m['path'] == path.name]
    ev.require(len(matches) == 1 and matches[0]['sha256'] == expected_sha and matches[0]['bytes'] == path.stat().st_size,
               '校准谱未正确列入校准产物清单')
    data = ev.read_json(path)
    policy = VehicleOperatingPoint(data['vehicle_threshold'])
    decision = path.parent.parent/'vehicle_calibration_decision/NMS后端决定.json'
    ev.require(ev.sha256(decision) == data['nms_decision_sha256']
               and ev.read_json(decision)['selected_backend'] == data['nms_backend'], '校准谱与 NMS 后端决定不符')
    ev.require(data['schema'] == 'n17-vehicle-operating-v1' and data['status'] == 'completed'
               and data['model'] == 'YOLO11n' and data['split_sha256'] == ev.PARTITION_SHA
               and data['weights'] == weight_hashes and set(weight_hashes) == {f'seed_{s}' for s in ev.SEEDS}
               and data['thresholds'] == policy.thresholds and data['nms_backend'] in ('original','torchvision')
               and type(data['confirmed_test_media_opened']) is int
               and data['confirmed_test_media_opened'] == 0
               and isinstance(data['calibration_order_sha256'], str) and re.fullmatch('[0-9a-f]{64}',data['calibration_order_sha256'])
               and ev.sha256(path) == expected_sha, '校准方法、类别阈值、seed 权重、数据划分或确认隔离不符')
    identity = dict(schema='n17-v2.1', calibration_sha256=expected_sha, calibration_order_sha256=data['calibration_order_sha256'],
                    thresholds=policy.thresholds, nms_backend=data['nms_backend'], nms_decision_sha256=ev.sha256(decision),
                    algorithm_sha256=source_info()['source_fingerprint_sha256'])
    return policy, identity


def main(argv=None):
    base = ev.ROOT/'02_运行产物'/ev.STUDY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('check','dev','confirm'), default='check')
    parser.add_argument('--calibration', type=Path, default=base/'vehicle_calibration'/PROFILE_NAME)
    parser.add_argument('--calibration-sha256', help='开发与确认共用的预登记完整小写 SHA-256')
    args = parser.parse_args(argv)
    if args.phase == 'check':
        print('N17 V2.1 入口默认不启动 GPU。冻结车辆校准谱', args.calibration)
        return
    ev.require(args.calibration.resolve() == (base/'vehicle_calibration'/PROFILE_NAME).resolve(),
               '只接受本专项独立校准谱')
    args.study, args.model = base/ROUND/'evaluation_v21', 'YOLO11n'
    args.official = args.probe_seed = args.weights = args.split = args.confirmation = None
    args.baseline_only = args.retry_zero_area = False
    print(ev.run(args, calibration=(args.calibration,args.calibration_sha256)), flush=True)
