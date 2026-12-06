"""在同一真实 TFD 历史和冻结 N21 权重上复核六个消融开关，期间不优化。"""
import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.experiments.prediction_ablation import ARMS, make_variant
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.rc_data import RCData
from occluactisafe.prediction.rc_stgt import RCSTGT


ROOT = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset"))/"artifacts/节点资料"
N21 = ROOT/"N21_可靠性时空图预测/02_运行产物"
CACHE = "8b199534fd808a6435cfe6752de4f2242d920e3c2f0b66f5ffe7c41a6257eafe"
WEIGHT = "54effa70775514858f2d4fdf337a0ad21d02b416b91239fdfd7440ca7479bb9c"


def verify(cache, run, out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    dataset = RCData(cache,"model_val")
    if dataset.cache_sha256 != CACHE or sha256(run/"best.pt") != WEIGHT:
        raise ValueError("冻结 N21 数据或权重身份不符")
    # 只根据过去的路侧支持选定首个单/双侧场景，从不打开监督标签。
    joint = (dataset.arrays["known_bits"][:,0,:,1] & 1).any(-1)
    indices = [int(np.flatnonzero(~joint)[0]), int(np.flatnonzero(joint)[0])]
    features = dataset.inputs(indices)
    original = RCSTGT().eval()
    weight = torch.load(run/"best.pt",map_location="cpu",weights_only=True)["model"]
    original.load_state_dict(weight)
    values, arrays = {}, {}
    # 与真实训练/验证一样，在 inference_mode 外构造和恢复参数，前向才关闭梯度。
    models={arm:make_variant(arm).eval() for arm in ("full",*ARMS)}
    for model in models.values():
        model.load_state_dict({name:weight[name] for name in model.state_dict()},strict=True)
    with torch.inference_mode():
        reference = original(features,True)
        for arm,model in models.items():
            observed=model(features,True)
            if arm=="full":
                for name in reference:
                    torch.testing.assert_close(observed[name],reference[name],rtol=0,atol=0)
            assert observed["prediction_valid"][:,0].all() and torch.isfinite(observed["pred"]).all()
            torch.testing.assert_close(observed["weights"].sum(-1),observed["prediction_valid"].float())
            for name in ("pred","mode_logits","weights","prediction_valid","gate_weight"):
                arrays[f"{arm}_{name}"]=observed[name].numpy()
            values[arm]=dict(registered_parameters=sum(p.numel() for p in model.parameters()),
                 copied_parameter_tensors=len(model.state_dict()),max_difference_from_full_m=
                 float((reference["pred"]-observed["pred"]).abs().max()),
                 roadside_gate_nonzero_cells=int((observed["gate_weight"][...,1]>0).sum()))
    projected=arrays["full_pred"][:,0] + features["target_origin"][:,None,None]
    released=run/"validation_predictions.npz"
    with np.load(released,allow_pickle=False) as previous:
        gpu_pred=previous["predictions"][indices]
        gpu_logits=previous["logits"][indices]
    cross_device={}
    for name,actual,expected in (("xy_m",projected,gpu_pred),("logits",arrays["full_mode_logits"][:,0],gpu_logits)):
        failed=~np.isclose(actual,expected,rtol=1e-5,atol=1e-4)
        cross_device[name]=dict(status="failed" if failed.any() else "passed",
            mismatched=int(failed.sum()),denominator=failed.size,max_abs=float(np.abs(actual-expected).max()),
            atol=.0001,rtol=.00001)
    cross_ok=all(row["status"]=="passed" for row in cross_device.values())
    store=out/"七种同权重前向原值.npz"
    np.savez_compressed(store,**arrays,indices=indices,target_origins=features["target_origin"],
                        saved_gpu_predictions=gpu_pred,saved_gpu_logits=gpu_logits)
    dest=out/"消融真实输入同权重复核.json"
    write_json(dest,dict(status="passed" if cross_ok else "failed_cross_device_replay",device="cpu",trained_here=False,optimizer_updates=0,
       scope="真实历史同权重计算路径探针，正式消融指标由独立三种子训练产生",data=CACHE,weight=WEIGHT,
       condition="同机CPU模型路径严格比对，另核对冻结CUDA输出，分别记录两种判据",
       cross_device=cross_device,
       raw_sha256=sha256(store),native_n21_vs_n22_full_bitwise_equal=True,original_export_sha256=sha256(released),
       cpu_vs_saved_n21_gpu_max_xy_m=float(np.abs(projected-gpu_pred).max()),
       cpu_vs_saved_n21_gpu_max_logit=float(np.abs(arrays["full_mode_logits"][:,0]-gpu_logits).max()),
       inputs=[dict(index=i,**dataset.keys[i]) for i in indices],arms=values))
    print(dest,sha256(dest),flush=True)
    return cross_ok


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=N21/"n21_tfd_input_20261206_v1")
    p.add_argument("--run",type=Path,default=N21/"n21_rc_stgt_resume_a33ae17396ab4bc589964b06bd378e13/seed_17")
    p.add_argument("--output",type=Path,default=ROOT/"N22_预测模型统一比较/03_验收证据"/("n22_ablation_mechanism_"+uuid4().hex))
    a=p.parse_args()
    sys.exit(0 if verify(a.cache.resolve(),a.run.resolve(),a.output.resolve()) else 1)
