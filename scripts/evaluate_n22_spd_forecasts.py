"""将三份冻结 GRU 权重用于实际 SPD 合法窗口，先预测后打开独立未来评分。"""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from prepare_n22_spd_forecasts import ROOT,unique_finished
from occluactisafe.evaluation.projection_metrics import records,dump,file_sha,json_line
from occluactisafe.evaluation.spd_forecast_sources import N07,verified
from occluactisafe.prediction.spd_window import Point,history,input_digest,world
from occluactisafe.evaluation.spd_forecast import coverage,scores
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.prediction.baselines.gru import MultiModalGRU

WEIGHTS={17:"8fefba47ea4c3fe3e23bc9d6cc4cd2af0e0fce81045eb6891549441241cb6d2e",
         29:"629a253e080cd8f6c4b9f7cc57bd72ab20f1abb5e3cfad3c3dfd06d616d5a518",
         43:"dbe9008e64fad3342d0e0ac345f715684ebc9bf9e88e88b7cad1d8e52c96fbe4"}


def future_replacement(model,meta,data,scaler):
    """在真实历史和实测最佳权重上做负控，两组不同的未来位置必须完全被隔离。"""
    result={}
    for r in meta:
        group=r["role"]+"/"+r["arm"]
        if group in result:
            continue
        i=r["index"];cat=int(data["categories"][i])
        past={v["capture_us"]:[Point(v["capture_us"],v["source_available_us"],tuple(v["xy_m"]),cat,v["frame"])]
              for v in r["history"]}
        anchor=r["capture_us"]
        outputs=[]
        for signature in (11.,-359.):
            combined=dict(past)
            for j in range(1,51):
                ts=anchor+100000*j
                combined[ts]=[Point(ts,ts,(signature*j,-signature*j),cat,"future_negative_control")]
            (x,_),_=history(combined,anchor,r["cutoff_source_replay_us"],r["pose"],scaler)
            if input_digest(x)!=r["input_sha256"]:
                raise ValueError("更换未来后真实历史输入指纹变化")
            outputs.append(model(**{k:torch.as_tensor(a[None],device="cuda:0") for k,a in x.items()}))
        if not all(torch.equal(outputs[0][k],outputs[1][k]) for k in ("pred","mode_logits","prediction_valid")):
            raise ValueError("真实冻结 GRU 在只改变未来负控时预测变化")
        result[group]=dict(input_index=i,key=r["key"],input_sha256=r["input_sha256"],
                           trajectories_and_logits_bitwise_identical=True,controlled_cuda_forwards=2)
    return result


def predict(root,data,meta,out):
    if not torch.cuda.is_available():
        raise RuntimeError("正式模型预测需要已核实的 CUDA")
    for row in meta:
        i=row["index"]
        if input_digest({k:a[i] for k,a in data.items()})!=row["input_sha256"]:
            raise ValueError("实际前向输入与逐样本公开指纹不符")
    results={}
    with execution_lock(root/"artifacts/节点资料/N17_检测器比较/.gpu_0.lock"),torch.inference_mode():
        for seed,digest in WEIGHTS.items():
            weight=verified(root/N07/f"seed_{seed}/best.pt",digest)
            checkpoint=torch.load(weight,map_location="cpu",weights_only=False)
            model=MultiModalGRU(future_steps=50,hidden_size=128,modes=6,dropout=.1)
            model.load_state_dict(checkpoint["model"],strict=True)
            model.to("cuda:0").eval()
            start=perf_counter();ys=[];log=[];batches=0
            for i in range(0,len(meta),64):
                batch={k:torch.as_tensor(a[i:i+64],device="cuda:0") for k,a in data.items()}
                result=model(**batch)
                if not torch.all(result["prediction_valid"]):
                    raise ValueError("严格完整窗未生成合法预测")
                xy=result["pred"].cpu().numpy()
                ys.extend(world(v,m["pose"]) for v,m in zip(xy,meta[i:i+64]))
                log.append(result["mode_logits"].cpu().numpy())
                batches+=1
            xy=np.asarray(ys);logits=np.concatenate(log)
            if not np.isfinite(xy).all() or not np.isfinite(logits).all():
                raise ValueError("真实预测出现非有限坐标或模式值")
            p=out/f"种子{seed}_双臂全部六模式预测.npz"
            np.savez_compressed(p,predictions_world_xy_m=xy,logits=logits)
            elapsed=perf_counter()-start
            isolation=future_replacement(model,meta,data,json.loads((root/N07/"normalization.json").read_bytes()))
            results[str(seed)]=dict(weight_sha256=digest,path=p.name,prediction_sha256=file_sha(p),
                inputs=len(meta),batches=batches,elapsed_s=elapsed,future_replacement=isolation)
    return results


def score(out,rows,forward):
    results={}
    for seed,obj in forward.items():
        with np.load(out/obj["path"],allow_pickle=False) as data:
            xy,logits=data["predictions_world_xy_m"],data["logits"]
        groups=defaultdict(list)
        with (out/f"种子{seed}_全目标逐臂评分与拒绝.jsonl").open("w",encoding="utf8") as f:
            for n,r in enumerate(rows):
                met={}
                for arm in ("rgb","reference"):
                    ref=r[arm+"_history"]
                    if ref is not None and r["future"] is not None:
                        met[arm]=scores(xy[ref],logits[ref],r["future"])
                for arm,m in met.items():
                    for key in (r["role"],r["role"]+"/"+r["side"]):
                        groups[key+"/"+arm+"_scored"].append(m)
                        if len(met)==2:
                            groups[key+"/"+arm+"_common"].append(m)
                json_line(f,dict(index=n,key=r["key"],token=r["token"],id=r["gt_track_id"],type=r["type"],
                    rgb_history=r["rgb_history"],reference_history=r["reference_history"],metrics=met,reasons=r["reasons"]))
        results[seed]={k:dict(targets=len(v),misses=sum(int(x["miss"]) for x in v),
            **{m:float(np.mean([x[m] for x in v])) for m in ("ADE_m","FDE_m","minADE_m","minFDE_m","miss")}) for k,v in groups.items()}
    return results


def trajectory_case(case, meta, predictions, logits, purpose):
    """用原模型的六个模式和概率绘制同一物理样本。单面板为帧标识预留第二行。"""
    arms=[(name,case[name+"_history"]) for name in ("rgb","reference") if case[name+"_history"] is not None]
    width=8.2 if len(arms)==1 else 10
    fig,axes=plt.subplots(1,len(arms),figsize=(width,4.8 if len(arms)==1 else 4.5),squeeze=False,layout="constrained")
    for ax,(arm,idx) in zip(axes[0],arms):
        history=np.asarray([p["xy_m"] for p in meta[idx]["history"]],dtype=float)
        center=history[-1]
        ax.plot(*(history-center).T,c="black",label="感知历史" if arm=="rgb" else "标注历史",lw=2)
        ax.plot(*(np.asarray(case["future"])-center).T,c="black",ls="--",label="离线真实未来",lw=2)
        weights=np.exp(logits[idx]-np.max(logits[idx]))
        weights/=sum(weights)
        for no,(points,w) in enumerate(zip(predictions[idx]-center,weights)):
            ax.plot(*points.T,label=f"模式{no+1} {100*w:.0f}%")
        ax.set(aspect="equal",xlabel="世界 X 相对历史末点（米）",ylabel="世界 Y 相对历史末点（米）")
        ax.legend(fontsize=7,ncol=2)
    names={"common":"共同可评","reference_only":"仅标注臂可评","rgb_only":"仅感知臂可评"}
    site="开发" if case["role"]=="known_site_development" else "原验证"
    if len(arms)==1:
        title=f"{site} · {names[purpose]} · 目标 {case['gt_track_id']} · 种子 17\n{case['key']}"
    else:
        title=f"{site} · {names[purpose]} · {case['key']} · 目标 {case['gt_track_id']} · 种子17"
    fig.suptitle(title)
    return fig,site+"实际轨迹_"+names[purpose]


def plots(out,rows,meta,result):
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,
                         "svg.fonttype":"none","path.simplify":False})
    assets=[]
    def save(fig,name,sources):
        for ext in ("png","svg"):
            p=out/(name+"."+ext);fig.savefig(p,dpi=155)
            assets.append(dict(file=p.name,sha256=file_sha(p),sources=sources))
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    fields=("all_anchor_targets","pixel_matched","metric_at_anchor","rgb_history","reference_history","common_scored")
    for i,(k,label) in enumerate((("known_site_development","四个已知路口开发"),("model_val","亦庄08验证"))):
        vals=[result["coverage"][k].get(n,0) for n in fields];bars=ax.bar(np.arange(len(fields))+(i-.5)*.36,vals,width=.36,label=label)
        ax.bar_label(bars,fontsize=8)
    ax.set(xticks=np.arange(len(fields)),xticklabels=("全部目标","像素匹配","本格定位","感知可预测","参考可预测","共同可评分"),
        ylabel="源相机侧内目标 × 锚点（个）")
    ax.legend();ax.set_title("同锚点两臂真实覆盖与缺失")
    save(fig,"真实开发与原验证目标覆盖",["SPD实际预测汇总.json"])
    used=set()
    for k in ("known_site_development","model_val"):
        for purpose in ("common","reference_only","rgb_only"):
            def eligible(r):
                if r["role"]!=k or r["future"] is None:return False
                flags=(r["rgb_history"] is not None,r["reference_history"] is not None)
                return flags=={"common":(True,True),"reference_only":(False,True),"rgb_only":(True,False)}[purpose]
            case=next((r for r in rows if eligible(r)),None)
            if case is None or case["token"] in used:
                continue
            used.add(case["token"]); seed="17"
            with np.load(out/result["forward"][seed]["path"]) as d:
                fig,name=trajectory_case(case,meta,d["predictions_world_xy_m"],d["logits"],purpose)
            save(fig,name,["预测输入目录/逐个预测输入及真实来源.jsonl",
                "预测输入目录/全锚点目标配对与离线未来.jsonl",result["forward"][seed]["path"]])
    dump(out/"图表来源与哈希.json",{"outputs":assets,"input_sha256":result["inputs_sha256"],
        "summary_sha256":file_sha(out/"SPD实际预测汇总.json")})


def run(dataset,inputs=None):
    parent=dataset/ROOT/"02_运行产物"
    inputs=inputs or unique_finished(parent,"n22_spd_forecast_input_*","预测输入与全对象资格核验.json")
    proof=inputs/"预测输入与全对象资格核验.json";src=json.loads(proof.read_bytes())
    out=parent/("n22_spd_gru_"+uuid4().hex)
    out.mkdir(parents=True)
    print(out,flush=True)
    def asset(name):
        return verified(inputs/name,src["checksums"][name])
    meta=list(records(asset("逐个预测输入及真实来源.jsonl")))
    with np.load(asset("独立两臂历史输入.npz"),allow_pickle=False) as ar:
        forward=predict(dataset,{k:ar[k] for k in ar},meta,out)
    # 真实前向及保存完成后再打开独立未来；所有RGB可预测轨迹已经生成并写入磁盘。
    rows=list(records(asset("全锚点目标配对与离线未来.jsonl")))
    cov=coverage(rows)
    if cov!=src["coverage"]:
        raise ValueError("逐对象分母重算差异")
    result=dict(status="completed",device=torch.cuda.get_device_name(0),torch_version=torch.__version__,
        inputs=str(inputs),inputs_sha256=file_sha(proof),forward=forward,coverage=cov,metrics=score(out,rows,forward),
        scope="真实SPD源端回放开放环；独立原验证路口若无米制RGB合格窗，保留空分母。原N18定位未达准入门槛。")
    dump(out/"SPD实际预测汇总.json",result)
    plots(out,rows,meta,result)
    dump(out/"逐文件哈希.json",{p.name:file_sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(cov,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    p.add_argument("--inputs",type=Path)
    args=p.parse_args();run(args.dataset.resolve(strict=True),args.inputs)
