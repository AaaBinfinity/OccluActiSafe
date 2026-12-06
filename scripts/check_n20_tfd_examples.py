"""对位清华原始发布样例与项目验证样例，验证正式 HiVT 的时域、坐标和掩码。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.prediction.baselines.hivt_adapter import HiVTAdapter, HiVTOutput, NoSupervisionError, scene_graph, upstream_identity
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.hivt_data import HiVTData, local_to_world, rotation


DATASET = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
NODE = DATASET/"artifacts/节点资料/N20_官方HiVT基线"


def sample(model,bank,index,name,out):
    features = bank.inputs([index])
    with torch.inference_mode():
        result = model(features)
        direct, targets, valid = scene_graph(features,"cpu",50,model.data_cls)
        raw, logits = model.network(direct)
        xy = raw[:,targets[0],:,:2] @ direct.rotate_mat[targets[0]].T
        torch.testing.assert_close(result.xy[0],xy,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(result.weights[0],logits[targets[0]].softmax(-1))
    assert result.valid.item() and valid.item() and result.xy.shape==(1,6,50,2) and torch.isfinite(result.xy).all()
    assert direct.lane_actor_index.shape[1]>0 and np.isclose(result.weights.sum().item(),1.)
    origin=features["target_origin"][0]
    pred=result.xy[0].numpy()+origin
    truth, mask=bank.labels([index])
    file=out/(name+"轨迹原值.npz")
    history = features["positions"][0,0]+origin
    np.savez_compressed(file, history=history, history_mask=features["observed"][0,0], predicted=pred, truth=truth[0],
                        truth_mask=mask[0],weights=result.weights[0].numpy(),target_origin=origin)
    return dict(key=bank.keys[index],role=bank.role,index=index,arrays=file.name,arrays_sha256=sha256(file),
        input_observations=int(features["observed"][0,0].sum()),future_steps=int(mask.sum()),modes=6,
        actors=direct.num_nodes,lane_actor_edges=direct.lane_actor_index.shape[1],weights=result.weights[0].tolist(),
        upstream_raw_xy_max_difference_m=float((result.xy[0]-xy).abs().max()))


def raw_alignment(root,cache,meta,report):
    download=root/"补充输入/N20/清华TFD官方样例"
    files=json.loads((download/"官方成员下载核对.json").read_bytes())
    path=download/files["file"]
    assert sha256(path)==files["sha256"]==sha256(root/files["identical_local_training_file"])
    assert Path(meta["source_file"]).name==path.name and meta["track_id"]==report["key"]["track_id"]
    with path.open(encoding="utf8",newline="") as source:
        records=list(csv.DictReader(source))
    times=sorted(set(float(r["timestamp"]) for r in records))
    track=sorted((r for r in records if r["id"]==meta["track_id"]),key=lambda r:float(r["timestamp"]))
    assert len(track)==len(times)==100 and np.allclose(np.diff(times),.1,rtol=0,atol=1e-6)
    origin=np.asarray(meta["anchor_pose"])
    anchor=next(r for r in records if r["tag"]=="AV" and float(r["timestamp"])==times[49])
    np.testing.assert_allclose(origin,[float(anchor[k]) for k in ("x","y","theta")],rtol=0,atol=1e-7)
    assert files["role"]=="official_example_also_in_project_train"
    xy=np.array([[float(r["x"]),float(r["y"])] for r in track])
    with np.load(report["absolute_arrays"]) as values:
        reconstructed=local_to_world(np.concatenate((values["history"],values["truth"])),origin)
    residual=float(np.abs(xy-reconstructed).max())
    if residual>.001:
        raise ValueError(f"官方标签与项目资料源坐标不一致，最大差 {residual} m")
    identity=json.loads((cache/"manifest.json").read_bytes())["identity"]
    for map_name, expected in identity["maps"].items():
        if sha256(root/"V2X-Seq-TFD/maps"/map_name)!=expected:
            raise ValueError(f"官方 PEK 地图改变 {map_name}")
    # 根据独立地图成员的原始有向段，在核验中还原一个缓存段的起点与方向。
    with (cache/"静态路网逐车道来源.json").open(encoding="utf8") as fi:
        all_lanes=json.load(fi)
    if isinstance(all_lanes,dict):
        all_lanes=all_lanes["lineage"]
    ix=meta["lane_segment_indices"][0]
    lane=next(r for r in all_lanes if r["start"]<=ix<r["start"]+r["count"])
    road=json.loads((root/"V2X-Seq-TFD/maps"/lane["map"]).read_bytes())["LANE"][lane["lane_id"]]
    j=ix-lane["start"]
    j=j if lane["raw_segment_indices"] is None else lane["raw_segment_indices"][j]
    points=np.array([tuple(map(float,v.strip("()").split(","))) for v in road["centerline"][j:j+2]])
    feature=HiVTData(cache,"train").inputs([meta["index"]])
    point=local_to_world(feature["lane_positions"][0,0]+feature["target_origin"][0],origin)
    vector=feature["lane_vectors"][0,0] @ rotation(origin[2]).T
    np.testing.assert_allclose(point,points[0],rtol=0,atol=.001)
    np.testing.assert_allclose(vector,points[1]-points[0],rtol=0,atol=.001)
    return dict(csv=str(path),csv_sha256=files["sha256"],published_source_sha256=sha256(download/"官方成员下载核对.json"),
        role=files["role"],project_file=files["identical_local_training_file"],world_roundtrip_linf_m=residual,
        target_id=meta["track_id"],world_anchor=origin.tolist(),anchor_s=times[49],last_label_s=times[-1],
        map_files=len(identity["maps"]),first_lane_source=lane["map"],first_lane_id=lane["lane_id"],raw_segment=j)


def fixture():
    rows,actors,steps=2,3,20
    time=torch.arange(steps)*.1
    positions=torch.zeros(rows,actors,steps,2)
    for i in range(actors):
        positions[:,i,:,0]=time+5*i
        positions[:,i,:,1]=time*(i+1)
    observed=torch.ones(rows,actors,steps,dtype=torch.bool)
    observed[:,2]=False
    lane=torch.tensor([[[1.,0.],[5.,4.]]]).repeat(rows,1,1)
    return dict(positions=positions,observed=observed,lane_positions=lane,
        lane_vectors=lane.clone(),lane_mask=torch.ones(rows,2,dtype=torch.bool),
        is_intersections=torch.zeros(rows,2),turn_directions=torch.zeros(rows,2),traffic_controls=torch.zeros(rows,2))


def mechanisms(out):
    model=HiVTAdapter(historical_steps=20,future_steps=40).eval()
    inputs=fixture()
    stacks=[]
    with torch.inference_mode():
        for t in range(3):
            first=[t]+[i for i in range(3) if i!=t]
            candidate={**inputs,"positions":inputs["positions"][:,first],"observed":inputs["observed"][:,first]}
            stacks.append(model(candidate))
        preds=torch.stack([v.xy for v in stacks],1)
        weights=torch.stack([v.weights for v in stacks],1)
        assert preds.shape==(2,3,6,40,2) and torch.isfinite(preds).all()
        torch.testing.assert_close(weights.sum(-1),torch.tensor([[1.,1.,0.],[1.,1.,0.]]))
        a=stacks[0]
        dirty={**inputs,"positions":inputs["positions"].clone(),"Y_future":torch.randn(2,3,40,2)*1e6,
               "late_arrivals":[{"arrival_time":10.,"value":1e6}]}
        dirty["positions"][~inputs["observed"]]=1e6
        b=model(dirty)
        torch.testing.assert_close(a.xy,b.xy,rtol=0,atol=0)
        torch.testing.assert_close(a.logits,b.logits,rtol=0,atol=0)
        dirty["lane_mask"]=torch.zeros_like(inputs["lane_mask"])
        empty_map=model(dirty)
        assert empty_map.valid.all() and torch.isfinite(empty_map.xy).all()
        dirty["observed"]=torch.zeros_like(inputs["observed"])
        dirty["observed"][1,0,-1]=True
        limited=model(dirty)
        assert not limited.valid.any() and not limited.weights.any() and torch.isfinite(limited.xy).all() and torch.isfinite(limited.logits).all()
        graph,targets,_=scene_graph(dirty,"cpu",20,model.data_cls)
        native,logits=model.network(graph)
        assert torch.isfinite(native).all() and torch.isfinite(logits).all()
        dirty["observed"][1,0,-1]=False
        dirty["observed"][1,0,0]=True
        first_only=model(dirty)
        assert not first_only.valid.any() and torch.isfinite(first_only.xy).all()
    # 官方回归头解码拉普拉斯位置和尺度，scale=.5与零误差对应NLL=0。
    density=torch.zeros(2,6,40,4); density[...,2:]=.5; density[...,:2]=10; density[:,2,:,:2]=0
    logits=torch.full((2,6),-20.); logits[:,2]=20
    mask=torch.zeros(2,40,dtype=torch.bool); mask[0,:31]=True
    output=HiVTOutput(density[...,:2],logits,logits.softmax(-1),torch.tensor([True,True]),density,torch.eye(2)[None].repeat(2,1,1))
    truth=torch.zeros(2,40,2)
    clean=model.loss(output,truth,mask)
    winner=int(((density[0,...,:2]-truth[0]).norm(dim=-1)*mask[0]).sum(-1).argmin())
    assert winner==2
    assert clean["reg_loss"].item()==0 and clean["cls_loss"].item()<.001
    for fill in (float("nan"),9999.):
        polluted=truth.clone(); polluted[~mask]=fill
        torch.testing.assert_close(clean["loss"],model.loss(output,polluted,mask)["loss"],rtol=0,atol=0)
    try:
        model.loss(output,truth,torch.zeros_like(mask))
    except NoSupervisionError:
        pass
    else:
        raise AssertionError("全空监督应可识别")
    torch.manual_seed(172)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    before=next(model.parameters()).detach().clone()
    forward=model(inputs)
    objective=model.loss(forward,truth,torch.ones_like(mask))["loss"]
    objective.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    assert torch.isfinite(grad) and not torch.equal(before,next(model.parameters()))
    with torch.inference_mode():
        before_load=model(inputs)
    path=out/"机制夹具检查点.pt"
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"seed":torch.get_rng_state(),"step":1},path)
    reloaded=HiVTAdapter(historical_steps=20,future_steps=40).eval()
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    reloaded.load_state_dict(ckpt["model"])
    with torch.inference_mode():
        after_load=reloaded(inputs)
    torch.testing.assert_close(before_load.xy,after_load.xy,rtol=0,atol=0)
    torch.testing.assert_close(before_load.logits,after_load.logits,rtol=0,atol=0)
    try:
        HiVTAdapter(historical_steps=20,future_steps=40,num_modes=3).load_state_dict(ckpt["model"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("错误模式数权重应拒绝恢复")
    return dict(M01={"shape":list(preds.shape),"sums":weights.sum(-1).tolist(),"target_front_reorders":3},
        M02={"rows":["empty history","one observation at anchor"],"valid":limited.valid.tolist(),
             "only_first_valid":first_only.valid.tolist(),"all_finite":True,"empty_map_full_history_valid":empty_map.valid.tolist(),"upstream_raw_finite":True},
        M03={"padding_fill":1e6,"pred_and_logits_identical":True,"two_source_gate":None},
        M04={"unread_future_and_late_metadata":True,"historical_input_only":True,"message_transport":None},
        M07={"winner":winner,"regression_nll":clean["reg_loss"].item(),"soft_cross_entropy":clean["cls_loss"].item(),
             "masked_nan_9999_invariant":True,"output_for_empty_supervision":"NoSupervisionError; training skips optimization"},
        M08={"steps":1,"fixture_only":True,"grad_norm":float(grad),"loss":objective.item(),"checkpoint_sha256":sha256(path),
             "restored_predictions_and_logits_exact":True,"incompatible_modes_rejected":True})


def plot(out,samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"]=["Microsoft YaHei","DejaVu Sans"]
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),layout="constrained")
    for ax,record in zip(axes,samples):
        with np.load(out/record["arrays"]) as d:
            ax.plot(*d["history"].T,color="black",label="5 s 实测历史")
            for k,mode in enumerate(d["predicted"]):
                ax.plot(*np.vstack((d["history"][-1],mode)).T,color="#357cad",alpha=.3+.65*d["weights"][k])
            ax.plot(*d["truth"].T,".",color="#b53b41",label="5 s 实测未来")
        ax.set_aspect("equal",adjustable="datalim")
        ax.set(title=f'{record["role"]} · {record["key"]["track_id"]}',xlabel="AV 局部 x / m",ylabel="AV 局部 y / m")
        ax.legend()
    fig.suptitle("清华官方 HiVT 的样例前向核验（固定初始权重）")
    files=[]
    for ext in ("png","svg"):
        path=out/("清华公开样例及项目适配样例."+ext)
        fig.savefig(path,dpi=150)
        files.append(dict(file=path.name,sha256=sha256(path)))
    plt.close(fig)
    write_json(out/"图表来源与哈希.json",dict(sources={s["arrays"]:s["arrays_sha256"] for s in samples},files=files))


def run(root,cache,out):
    root,cache,out=root.resolve(),cache.resolve(),out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(17)
    model=HiVTAdapter().eval()
    bank=HiVTData(cache,"train")
    idx=next(i for i,key in enumerate(bank.keys) if key["source_file"].endswith("/10000.csv"))
    train=sample(model,bank,idx,"清华官方样例",out)
    with (cache/"train/逐对象上下文索引.jsonl").open(encoding="utf8") as rows:
        meta=next(r for line in rows if (r:=json.loads(line))["index"]==idx)
    original=raw_alignment(root,cache,meta,{**train,"absolute_arrays":out/train["arrays"]})
    val=sample(model,HiVTData(cache,"model_val"),0,"项目验证样例",out)
    assert train["key"]["group_id"]!=val["key"]["group_id"]
    checks=mechanisms(out)
    plot(out,[train,val])
    write_json(out/"清华与项目样例及机制核验.json",dict(status="completed",device="cpu",weight="official architecture, seed17 initialization only",
        upstream=upstream_identity(),cache=bank.cache_sha256,samples=[train,val],official=original,mechanisms=checks,
        figure_manifest_sha256=sha256(out/"图表来源与哈希.json")))
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DATASET)
    p.add_argument("--cache",type=Path,default=NODE/"02_运行产物/n20_tfd_input_20261206_v1")
    p.add_argument("--output",type=Path,default=NODE/"04_开发与复核"/("n20_tfd_examples_"+uuid4().hex))
    args=p.parse_args();run(args.root,args.cache,args.output)
