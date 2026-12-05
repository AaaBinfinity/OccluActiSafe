"""N20 独立检查官方源、注意力路径、梯度、TFD 精度及许可头；无优化器更新。"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch

from prepare_n20_data import default_locations, file_sha, write_json
from prepare_n20_hivt import COMMIT, TREE, root_path
from occluactisafe.prediction.hivt_data import HiVTData, ROLES


def upstream_assets(root):
    record = json.loads((root / "官方源码与版本.json").read_bytes())
    changes = {r["file"]: r for r in json.loads((root / "运行时兼容文件.json").read_bytes())}
    if (record["commit"], record["tree"]) != (COMMIT, TREE):
        raise ValueError("作者提交或树不符")
    files, heads = {}, []
    for row in record["files"]:
        raw = (root / "upstream" / row["path"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if digest != row["sha256"] or blob != row["git_blob"]:
            raise ValueError(f"作者文件指纹不符 {row['path']}")
        prefix = "projects/HiVT_plugin/"
        if not row["path"].startswith(prefix):
            continue
        name = row["path"][len(prefix):]
        compat = (root / "compat" / name).read_bytes()
        change = changes.get(name)
        if change:
            if change["original"] != digest or change["sha256"] != hashlib.sha256(compat).hexdigest():
                raise ValueError(f"兼容补丁身份不符 {name}")
        elif compat != raw:
            raise ValueError(f"未声明的官方源码编辑 {name}")
        if b"Apache License" in raw[:1200]:
            heads.append(name)
        files[name] = {"official_sha256": digest, "compat_sha256": hashlib.sha256(compat).hexdigest()}
    return {"commit": COMMIT, "tree": TREE, "verified_git_blobs": len(record["files"]),
            "compat_files": files, "compat_edits": sorted(changes), "files_with_apache_header": sorted(heads)}


def numeric_precision(cache, n07):
    scaler = json.loads((n07 / "normalization.json").read_bytes())
    measurements = {}
    for role in ROLES:
        bank = HiVTData(cache, role)
        with np.load(n07 / (role + "_cache.npz"), allow_pickle=False) as ar:
            origins = ar["anchor_position"]
            xy = ar["features"][:,:,:2] * scaler["scale"][:2] + scaler["mean"][:2] - origins[:,None]
            truth = ar["truth"] - origins[:,None]
            history_err = np.linalg.norm(bank.inputs(slice(None))["positions"][:,0] - xy, axis=-1)
            target_err = np.linalg.norm(truth.astype(np.float32).astype(np.float64) - truth, axis=-1)
            if not (np.max(history_err) < 1e-4 and np.max(target_err) < 1e-4):
                raise ValueError("实测目标局部坐标转换误差超过0.1毫米")
        measurements[role] = {"points_each": int(xy.shape[0] * xy.shape[1]),
                              "max_history_roundtrip_error_m": float(history_err.max()),
                              "max_target_fp32_error_m": float(target_err.max()),
                              "max_abs_relative_supervision_coordinate_m": float(np.abs(truth).max())}
    return measurements


def inspect_graph(cache, root):
    from occluactisafe.prediction.baselines.hivt_adapter import HiVTAdapter
    bank = HiVTData(cache, "model_val")
    inputs = bank.inputs([0, 1])
    legal = {"positions","observed","target_origin","lane_positions","lane_vectors","lane_mask",
             "turn_directions","traffic_controls","is_intersections"}
    if set(inputs) != legal or not inputs["lane_mask"].any() or not inputs["observed"][:,1:,-1].any():
        raise ValueError("缺少真实邻车/车道，或历史接口存在非允许字段")
    torch.manual_seed(17)
    torch.set_num_threads(2)
    model = HiVTAdapter(historical_steps=50,future_steps=50,num_modes=6,embed_dim=64,dropout=.1).cpu().eval()
    expected = {"AAEncoder","TemporalEncoder","ALEncoder","GlobalInteractor","MLPDecoder"}
    found = {}
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls in expected:
            source = Path(inspect.getsourcefile(type(mod))).resolve()
            if not source.is_relative_to((root / "compat").resolve()):
                raise ValueError(f"{cls} 未从已核验的官方兼容副本加载")
            found[cls] = (name, mod, source)
    if set(found) != expected:
        raise ValueError(f"未找到声明的原版模块：{expected-set(found)}")
    temporal_mask = found["TemporalEncoder"][1].attn_mask
    future = torch.triu(torch.ones((51,51),dtype=torch.bool),diagonal=1)
    if not torch.isneginf(temporal_mask[future]).all() or not torch.all(temporal_mask[~future] == 0):
        raise ValueError("官方时间注意力的未来屏蔽或末端汇总位置不符")
    y = model(inputs)
    truth, mask = bank.labels([0,1])
    labels = torch.tensor(truth - inputs["target_origin"][:,None], dtype=y.xy.dtype)
    loss = model.loss(y, labels, torch.as_tensor(mask,dtype=torch.bool))["loss"]
    loss.backward()
    norms = {}
    for cls, (name, mod, source) in found.items():
        grads = [p.grad.detach().to(torch.float64) for p in mod.parameters() if p.grad is not None]
        length = sum(float(torch.sum(g*g)) for g in grads)**.5
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"真实目标的 {cls} 梯度为零或非有限")
        norms[cls] = {"qualified_module":name,"loaded_file":source.relative_to(root).as_posix(),
                      "tensor_gradients":len(grads),"l2_norm":length}
    # 控制输入用于确认邻车和地图确实被消费。其差值是计算路径证据，不能解释成性能改善。
    with torch.no_grad():
        delta = {}
        for feature in ("neighbors","lanes"):
            changed = {k:v.copy() for k,v in inputs.items()}
            if feature == "neighbors":
                pos = changed["positions"][:,1:]
                pos[...,0] += changed["observed"][:,1:] * 2.
            else:
                changed["lane_positions"][...,1] += changed["lane_mask"] * 2.
            other = model(changed)
            diff = float((other.xy-y.xy).abs().max())
            if diff == 0 or not np.isfinite(diff):
                raise ValueError(f"受控改变没有传递到预测：{feature}")
            delta[feature] = diff
        # 替换离线监督，输入字节保持相同；只允许损失发生变化。
        substitute = labels + 7.
        alternative_loss = model.loss(y, substitute, torch.as_tensor(mask,dtype=torch.bool))["loss"]
        if float(alternative_loss) == float(loss.detach()):
            raise ValueError("替换监督后独立损失未改变")
        again = model(inputs)
        if not torch.equal(again.xy,y.xy) or not torch.equal(again.logits,y.logits):
            raise ValueError("只读取/替换独立监督后，同历史前向发生变化")
        single = model(bank.inputs([0]))
        isolation = float((single.xy - y.xy[:1]).abs().max())
        if isolation > 1e-5 or not torch.allclose(single.logits,y.logits[:1],atol=1e-5,rtol=0):
            raise ValueError("变化的同批其他场景影响了第一个场景的预测")
    return {"device":"cpu","purpose":"第三方计算图机制复核","optimizer_updates":0,
            "validation_examples":[bank.keys[0],bank.keys[1]], "forward_input_fields":sorted(inputs),
            "output_shape":list(y.xy.shape),"finite_gradients":norms,"perturbed_xy_max_abs_change_m":delta,
            "temporal_mask_size":list(temporal_mask.shape),"future_masked_entries":int(future.sum()),
            "one_vs_two_scenes_xy_max_abs_m":isolation,
            "original_loss":float(loss.detach()),"substituted_supervision_loss":float(alternative_loss),
            "unchanged_inputs_same_output_after_supervision_replacement":True}


if __name__ == "__main__":
    _, n07, _, cache = default_locations(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT", "H:/OccluActiSafeDataset")))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=cache.parents[1]/"03_验收证据/n20_hivt_structure_20261206")
    args=parser.parse_args()
    root=root_path()
    report={"source":upstream_assets(root),"numerics":numeric_precision(cache,n07),"graph":inspect_graph(cache,root)}
    args.output.mkdir(parents=True,exist_ok=False)
    path=args.output/"官方源码加载梯度及TFD米制精度核验.json"
    write_json(path,report)
    print(f"{path} {file_sha(path)}")
