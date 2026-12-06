"""同种子双 RC-STGT 离线选轨接口，输出 N04 局部坐标（米）。"""
from typing import NamedTuple

import numpy as np
import torch

from .rc_inference import load_rc_for_inference
from .rc_train import device_inputs
from .trajectory_selection import select


CANDIDATE_ARM = "endpoint_supervision"
GUIDE_ARM = "velocity_residual"
HISTORY_FIELDS = frozenset((
    "features", "feature_mask", "state_mask", "observed_mask", "sample_dt", "age_sec",
    "history_times", "agent_mask", "anchor_position", "anchor_velocity", "anchor_velocity_known",
    "anchor_heading", "anchor_heading_known", "anchor_age", "anchor_age_known", "categories",
    "size_m", "size_mask", "same_lane", "same_lane_known", "conflict", "conflict_known",
    "lane_vectors", "lane_mask", "target_origin",
))


class SelectedTrajectories(NamedTuple):
    """第0号目标的原六条轨迹及其原概率；无共同有效预测时索引为 -1。"""
    candidate_xy_m: np.ndarray
    candidate_probabilities: np.ndarray
    selected_index: np.ndarray
    selected_xy_m: np.ndarray
    prediction_valid: np.ndarray


class RCSelectionInference:
    def __init__(self, candidate, guide, device):
        self.device = torch.device(device)
        self.candidate = candidate.to(self.device).eval()
        self.guide = guide.to(self.device).eval()

    @classmethod
    def from_checkpoints(cls, candidate_file, candidate_manifest, guide_file, guide_manifest, *, seed, device):
        """按同一 seed、同一数据版本及各自训练契约严格加载两份 best。"""
        for manifest, arm in ((candidate_manifest, CANDIDATE_ARM), (guide_manifest, GUIDE_ARM)):
            recipe = manifest["contract"]["recipe"]
            if (recipe.get("comparison_arm") != arm or recipe.get("num_modes") != 6
                    or recipe.get("future_steps") != 50 or recipe.get("historical_steps") != 50):
                raise ValueError(f"{arm} 的模型角色或六模态、50帧契约不符")
        if candidate_manifest["contract"]["data"] != guide_manifest["contract"]["data"]:
            raise ValueError("双模型的训练数据契约不同")
        candidate = load_rc_for_inference(candidate_file, candidate_manifest, seed=seed)
        guide = load_rc_for_inference(guide_file, guide_manifest, seed=seed)
        return cls(candidate, guide, device)

    @torch.inference_mode()
    def predict(self, history):
        """输入 RCData.inputs 的一批主机历史，两个网络共用同一份设备输入。"""
        if set(history) != HISTORY_FIELDS:
            raise ValueError(f"输入字段须与 RC 历史契约一致，差异字段为 {sorted(set(history) ^ HISTORY_FIELDS)}")
        origin = np.asarray(history["target_origin"], dtype=np.float64)
        if origin.ndim != 2 or origin.shape != (len(history["features"]), 2) or not np.isfinite(origin).all():
            raise ValueError("目标历史原点应为有限的 [B,2] 坐标")
        batch = device_inputs(history, self.device)
        endpoint = self.candidate(batch)
        guide = self.guide(batch)
        offset = origin[:, None, None, :]
        xy = endpoint["pred"][:, 0].cpu().numpy().astype(np.float64) + offset
        guide_xy = guide["pred"][:, 0].cpu().numpy().astype(np.float64) + offset
        logits = endpoint["mode_logits"][:, 0].cpu().numpy()
        guide_logits = guide["mode_logits"][:, 0].cpu().numpy()
        probabilities = endpoint["weights"][:, 0].cpu().numpy()
        valid = (endpoint["prediction_valid"][:, 0] & guide["prediction_valid"][:, 0]).cpu().numpy()
        indices = np.full(len(origin), -1, dtype=np.int64)
        selected = np.full((len(origin), 50, 2), np.nan, dtype=np.float64)
        if valid.any():
            result = select(xy[valid], logits[valid], guide_xy[valid], guide_logits[valid])
            indices[valid] = result["chosen"]
            selected[valid] = result["selected_xy_m"]
        return SelectedTrajectories(xy, probabilities, indices, selected, valid)
