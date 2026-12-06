"""复现 seed17 最佳权重的逐时来源门控，输出真实验证集示例和缺失值扰动核验。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occluactisafe.common.device import seed_everything
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.rc_data import RCData
from occluactisafe.prediction.rc_stgt import RCSTGT
from occluactisafe.prediction.rc_train import MODEL_FIELDS, device_inputs, read_config


def select_cases(known_bits):
    """只看第 0 个目标的历史可用位，按冻结原序选取各类首例。"""
    observed = (known_bits[:, 0] & 1).astype(bool)
    both = observed.all(axis=-1)
    vehicle_only = observed[..., 0].any(axis=1) & ~observed[..., 1].any(axis=1)
    cases = {}
    for label, eligible in (("仅车端", vehicle_only), ("车路双源", both.any(axis=1))):
        ids = np.flatnonzero(eligible)
        cases[label] = {"count": len(ids), "first": int(ids[0]) if len(ids) else None}
    return cases


def find_run(parent):
    completed = []
    for result in parent.glob("n21_rc_stgt_*/seed_17/result.json"):
        if json.loads(result.read_bytes())["status"] == "completed":
            completed.append(result.parents[1])
    if len(completed) != 1:
        raise ValueError(f"找到 {len(completed)} 个完成的 seed17 任务，请用 --run 指定")
    return completed[0]


def plot_case(directory, title, times, available, gate, key):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    fig, (ax, slots) = plt.subplots(2, 1, sharex=True, figsize=(9, 4.8),
                                    height_ratios=[3, 1], layout="constrained")
    for i, (source, color) in enumerate((("车端", "#116c83"), ("路端", "#bf571a"))):
        ax.plot(times, gate[:, i], label=source, color=color, linewidth=2, linestyle=["-", "--"][i])
        slots.scatter(times[available[:, i]], np.full(available[:, i].sum(), i), s=18, color=color)
    ax.set(ylabel="门控权重", ylim=(-.06, 1.06))
    ax.legend()
    slots.set(yticks=[0, 1], yticklabels=["车端", "路端"], ylim=(-.5, 1.5),
              xlabel="相对预测时刻的历史时间（秒）", ylabel="有观测")
    fig.suptitle(f"RC-STGT 验证目标{title}｜seed 17｜轨迹 {key['track_id']}")
    outputs = []
    for ext in ("png", "svg"):
        path = directory / f"{title}目标逐时来源权重.{ext}"
        fig.savefig(path, dpi=160)
        outputs.append({"file": path.name, "sha256": sha256(path)})
    plt.close(fig)
    return outputs


def audit(run, bank, destination):
    seed_dir = run / "seed_17"
    result = json.loads((seed_dir / "result.json").read_bytes())
    manifest = json.loads((run / "manifest.json").read_bytes())
    checkpoint, predictions = seed_dir / "best.pt", seed_dir / "validation_predictions.npz"
    if result["status"] != "completed" or result["seed"] != 17:
        raise ValueError("需要正式完成的 seed17")
    contract = manifest["contract"]
    if (bank.cache_sha256 != contract["data"]["cache_sha256"] or
            sha256(checkpoint) != result["best_sha256"] or sha256(predictions) != result["predictions_sha256"]):
        raise ValueError("正式任务、输入或最佳权重的 SHA-256 不一致")
    cases = select_cases(bank.arrays["known_bits"])
    selected = {name: row["first"] for name, row in cases.items() if row["first"] is not None}
    if not selected:
        raise ValueError("真实验证集无可展示目标")
    destination.mkdir(parents=True, exist_ok=False)
    seed_everything(17, torch)
    model = RCSTGT(**{k: manifest["config"][k] for k in MODEL_FIELDS}).cuda().eval()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["contract"] != {**contract, "seed": 17}:
        raise ValueError("检查点携带的训练契约不匹配")
    model.load_state_dict(payload["model"])
    with np.load(predictions) as formal:
        expected_xy, expected_logits = formal["predictions"][list(selected.values())], formal["logits"][list(selected.values())]
    report, plots = [], []
    with torch.inference_mode():
        for pos, (label, idx) in enumerate(selected.items()):
            batch = bank.inputs([idx])
            inputs = device_inputs(batch, "cuda:0")
            base = model(inputs, return_diagnostics=True)
            changed = dict(inputs)
            valid = inputs["state_mask"].unsqueeze(-1) & inputs["feature_mask"]
            changed["features"] = inputs["features"].masked_fill(~valid, 1e6)
            outside = ~inputs["state_mask"]
            for k in ("age_sec", "sample_dt"):
                changed[k] = inputs[k].masked_fill(outside, 1e6)
            repeated = model(changed, return_diagnostics=True)
            for k in ("pred", "mode_logits", "weights", "gate_weight", "prediction_valid", "time_valid"):
                if not torch.equal(base[k], repeated[k]):
                    raise ValueError(f"{label} 缺失字段填值改变了 {k}")
            w = base["gate_weight"]
            if (not torch.isfinite(w).all() or (w < 0).any() or (w > 1).any() or w[outside].any()
                    or not torch.allclose(w.sum(-1), (~outside).any(-1).float(), atol=1e-6, rtol=0)):
                raise ValueError("来源权重与实际可用掩码不符")
            xy = base["pred"][0, 0].cpu().numpy().astype(np.float64) + batch["target_origin"][0]
            logits = base["mode_logits"][0, 0].cpu().numpy()
            err = float(np.abs(xy - expected_xy[pos]).max())
            delta_logit = float(np.abs(logits - expected_logits[pos]).max())
            if not (err <= 1e-4 and delta_logit <= 1e-4):
                raise ValueError(f"单条与正式批量导出差异超限 {err=} {delta_logit=}")
            key = bank.keys[idx]
            times = batch["history_times"][0]
            available = batch["state_mask"][0, 0]
            gate = w[0, 0].cpu().numpy()
            csv_path = destination / f"{label}目标逐时原值.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("相对时间_s", "车端有观测", "路端有观测", "车端权重", "路端权重", "车端年龄_s", "路端年龄_s"))
                for j, t in enumerate(times):
                    ages = batch["age_sec"][0, 0, j]
                    writer.writerow([t, *available[j].astype(int), *gate[j],
                                     *(age if seen else "" for age, seen in zip(ages, available[j]))])
            images = plot_case(destination, label, times, available, gate, key)
            for item in images:
                plots.append({**item, "source": csv_path.name, "source_sha256": sha256(csv_path)})
            report.append(dict(index=idx, selection=label, key=key, perturbed_field_count=int((~valid).sum()),
                               unavailable_source_slots=int(outside.sum()), exact_invariance=True,
                               max_prediction_difference_m=err, max_logit_difference=delta_logit,
                               source_steps=available.sum(0).tolist(), simultaneous_steps=int(available.all(1).sum())))
    write_json(destination / "逐时来源图表来源与哈希.json", {"outputs": plots})
    summary = dict(status="verified", seed=17, run_id=run.name, data_sha256=bank.cache_sha256, targets=len(bank),
                   selection_rule="每类在冻结的验证目标顺序中首次出现；只使用第0目标的历史来源可用位",
                   selection=cases, best_sha256=result["best_sha256"], predictions_sha256=result["predictions_sha256"],
                   device=torch.cuda.get_device_name(0), optimizer_updates=0, examples=report,
                   note="年龄是同步物理标注格年龄。未知检测质量保持掩码；门控权重不能换算为传感器精度或闭环收益。")
    write_json(destination / "真实来源权重核验.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    options = parser.parse_args()
    cfg = read_config()
    root = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", cfg["dataset_root"])).resolve()
    outputs = root / cfg["output"]
    run = options.run.resolve() if options.run else find_run(outputs)
    target = outputs.parent / "03_验收证据" / f"n21_source_weights_{uuid4().hex}"
    with execution_lock(root / "artifacts/节点资料/N17_检测器比较/.gpu_0.lock"):
        audit(run, RCData(root / cfg["cache"], "model_val"), target)
    print(target)


if __name__ == "__main__":
    main()
