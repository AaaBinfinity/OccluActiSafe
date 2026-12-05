"""类别操作点推理。低置信度原始预测继续用于 AP，完整正面积检测继续用于 ByteTrack。"""
from dataclasses import dataclass
import math

from .types import Detection, Detections, TrackNamespace, ZeroAreaPrediction


@dataclass(frozen=True)
class VehicleOperatingPoint:
    """仅车辆阈值来自独立校准；其他四类固定为原始置信度 0.15。"""
    vehicle_threshold: float

    def __post_init__(self):
        if (type(self.vehicle_threshold) not in (float, int) or not math.isfinite(self.vehicle_threshold)
                or not .01 <= self.vehicle_threshold <= 1):
            raise ValueError("车辆操作点须位于原始保留范围 [0.01,1]")

    @property
    def thresholds(self):
        return {'vehicle': self.vehicle_threshold, 'pedestrian': .15, 'cyclist': .15,
                'barrowlist': .15, 'traffic_cone': .15}

    def indices(self, predictions):
        thresholds = self.thresholds
        return tuple(i for i, item in enumerate(predictions) if item.score >= thresholds[item.class_id])


@dataclass(frozen=True)
class OperatingFrame:
    tracking_input: Detections
    raw: tuple[Detection | ZeroAreaPrediction, ...]
    operating_indices: tuple[int, ...]

    @property
    def operating_boxes(self) -> tuple[Detection, ...]:
        """工作点上可用于下游的正面积检测。评分另含零面积误报。"""
        return tuple(self.raw[i] for i in self.operating_indices if isinstance(self.raw[i], Detection))


class CalibratedDetector:
    def __init__(self, detector, policy: VehicleOperatingPoint):
        self.detector = detector
        self.policy = policy

    def predict(self, frame, *, frame_id: str, timestamp_s: float, namespace: TrackNamespace) -> OperatingFrame:
        tracking, raw = self.detector.detect_for_scoring(frame, frame_id=frame_id, timestamp_s=timestamp_s,
                                                         namespace=namespace)
        return OperatingFrame(tracking, raw, self.policy.indices(raw))
