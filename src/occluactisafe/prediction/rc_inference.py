"""从 N21 冻结的训练契约恢复离线推理模型。"""
import torch

from .rc_stgt import RCSTGT
from .rc_train import COMPARISON_DECODERS, MODEL_FIELDS, validate_target_frame_recipe


def load_rc_for_inference(checkpoint, manifest, *, seed):
    """核对运行清单与检查点，并在 CPU 上按实际训练配方重建模型。"""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1 or payload.get("contract") != {**manifest["contract"], "seed": seed}:
        raise ValueError("检查点版本、种子或训练契约与运行清单不一致")
    recipe = payload["contract"]["recipe"]
    config = manifest["config"]
    validate_target_frame_recipe(recipe)
    validate_target_frame_recipe(config)
    options = {}
    for key in MODEL_FIELDS:
        if key not in recipe or key not in config or recipe[key] != config[key]:
            raise ValueError(f"模型结构字段 {key} 在训练契约与运行配置中不一致")
        options[key] = recipe[key]

    # 初版 N21 的检查点没有以下四个字段，使用当时的直接位移解码。
    fields = ("comparison_arm", "decoder", "future_dt_s", "schedule_kind")
    if any(key in recipe or key in config for key in fields):
        for key in fields:
            if key not in recipe or key not in config or recipe[key] != config[key]:
                raise ValueError(f"开发对照字段 {key} 在训练契约与运行配置中缺失或不一致")
        arm = recipe["comparison_arm"]
        if arm not in COMPARISON_DECODERS or recipe["decoder"] != COMPARISON_DECODERS[arm]:
            raise ValueError("开发对照组与解码方式不符")
        if recipe["future_dt_s"] != .1 or recipe["schedule_kind"] != "constant":
            raise ValueError("开发对照的 TFD 时间步长或学习率日程不符合冻结配方")
        if arm == "endpoint_supervision" and (recipe.get("endpoint_loss_weight") != .25 or
                                              config.get("endpoint_loss_weight") != .25):
            raise ValueError("终点监督权重与冻结配方不符")
        options.update(decoder=recipe["decoder"], future_dt_s=recipe["future_dt_s"])
    model = RCSTGT(**options)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval()
