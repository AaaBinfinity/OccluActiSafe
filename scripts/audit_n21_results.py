"""复核 N21 三种子和 N05 逐目标原值，按真实来源分层与 N07/N20 对照。"""
import argparse
import os
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np

from audit_n20_results import render_examples,resolve_runs
from prepare_n21_data import default_locations,output_root,file_sha,write_json
from occluactisafe.evaluation.hivt_result_audit import (ERRORS,N07_SHA,SEEDS,audit_seed,identity,
    read,require,summarize,table)
from occluactisafe.prediction.rc_data import RCData


def audit(root,runs,out):
    _,n07,_,n20=default_locations(root)
    bank=RCData(output_root(root),"model_val")
    old=bank.base
    old_proof=n20.parents[1]/"03_验收证据/n20_hivt_independent_795c2effdcc247f9b2520213bc846018/三种子独立结果核验.json"
    require(file_sha(old_proof)=="ba3eee1bd66e87ae2cf56000163ca65e5ad5bf9fb4af32f5ac3edf125da2275a","N20独立基线报告不同")
    previous=read(old_proof)
    for file,digest in N07_SHA.items():
        require(file_sha(n07/file)==digest,"N07独立基线输入不同")
    keys=read(n07/"model_val_targets.json")
    training=RCData(bank.root,"train")
    require([identity(k) for k in keys]==[identity(k) for k in bank.keys] and
            [identity(k) for k in read(n07/"train_targets.json")]==[identity(k) for k in training.keys],
            "训练验证完整原序不同")
    with np.load(n07/"model_val_cache.npz",allow_pickle=False) as ar:
        truth=ar["truth"]
        require(ar["future_mask"].all() and ar["future_mask"].shape==(len(keys),50),"未来监督不完整")
    require(np.array_equal(truth,bank.labels(slice(None))[0]),"N21实际监督与N07不同")
    source=(bank.arrays["known_bits"][:,0,:,1] & 1).any(axis=1)
    cooperative=np.array(["/vehicle-trajectories/" in k["source_file"] for k in keys])
    strata={"single_vehicle_files":~cooperative,"cooperative_target_no_road_history":cooperative&~source,
            "cooperative_target_with_road_history":cooperative&source}
    require(np.all(sum(mask.astype(int) for mask in strata.values())==1),"来源分层不能覆盖原分母")
    results,examples,by_source,prior_modes={},{},{},{}
    n07_ledger=read(n07/"evidence_index.json")
    for seed in SEEDS:
        s=str(seed)
        stats,examples[s]=audit_seed(runs[seed],seed,keys,truth,old,bank.root,len(training),n07,
            training_cache_id=bank.cache_sha256,learning_rate=lambda step:.00003+(.0003-.00003)*(step-1)/2064)
        parent=stats["contract"]["data"]["inherited_data"]
        require(parent["cache_sha256"]==old.cache_sha256,"N20依赖身份被替换")
        stats["endpoint_displacements"]["rc_stgt_top_mode_m"]=stats["endpoint_displacements"].pop("hivt_top_mode_m")
        results[s]=stats
        prior=previous["seeds"][s]
        n20_file=Path(prior["run"])/f"seed_{seed}/per_agent_metrics.csv"
        if not n20_file.exists():
            n20_file=n20.parent/Path(prior["run"]).name/f"seed_{seed}/per_agent_metrics.csv"
        n07_file=n07/f"seed_{seed}/per_agent_metrics.csv"
        require(file_sha(n20_file)==prior["raw_sha256"]["per_agent_metrics.csv"],"N20逐目标对照有变")
        require(file_sha(n07_file)==n07_ledger[f"seed_{seed}/per_agent_metrics.csv"],"N07逐目标对照有变")
        prior_modes[s]=prior["endpoint_displacements"]["hivt_top_mode_m"]
        by_source[s]={}
        for model,file in (("N07 GRU",n07_file),("N20 HiVT",n20_file),("N21 RC-STGT",runs[seed]/"per_agent_metrics.csv")):
            rows=table(file)
            require([identity(r) for r in rows]==[identity(k) for k in keys],"三个模型的目标顺序有差异")
            values={m:np.array([float(r[m]) for r in rows]) for m in ERRORS}
            values["miss"]=np.array([r["miss"]=="True" for r in rows])
            by_source[s][model]={name:(summarize(values,mask) if mask.any() else {"targets":0})
                                   for name,mask in strata.items()}
    require(all(results[str(seed)]["contract"]==results["17"]["contract"] for seed in SEEDS),"三种子训练条件不一致")
    summary={"status":"verified","cache_sha256":bank.cache_sha256,"inherited_n20":old.cache_sha256,
        "seeds":results,"n07_reference_sha256":N07_SHA,"by_source":by_source,
        "scope":"三个模型使用相同目标，N21 可使用额外路端历史；分层描述无法独立识别结构或避撞效果"}
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"三种子独立结果核验.json",summary)
    write_json(out/"逐例六模式实测原值.json",examples)
    plots=render_examples(out,summary,examples,model_name="RC-STGT",comparison_displacements=prior_modes)
    colors=("#264d6f","#bd692e","#247f71")
    labels=("单车文件","合作文件无匹配","合作文件有匹配")
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    for ax,seed in zip(axes,SEEDS):
        s=str(seed)
        for j,(model,stats) in enumerate(by_source[s].items()):
            means=[stats[name].get("minADE_m",np.nan) for name in strata]
            ax.bar(np.arange(3)+(j-1)*.23,means,width=.23,label=model,color=colors[j])
        ax.set(xticks=np.arange(3),xticklabels=labels,title=f"种子 {s}")
        ax.tick_params(axis="x",labelrotation=22)
    axes[0].set_ylabel("六模态 minADE（米）")
    axes[-1].legend()
    fig.suptitle("同一验证对象按目标历史来源分层")
    for ext in ("png","svg"):
        p=out/("三个模型真实来源分层对照."+ext)
        fig.savefig(p,dpi=150)
        plots.append({"file":p.name,"sha256":file_sha(p),"source":"三种子独立结果核验.json"})
    plt.close(fig)
    write_json(out/"图表来源与哈希.json",{"status":"verified","outputs":plots,
        "sources":{f:file_sha(out/f) for f in ("逐例六模式实测原值.json","三种子独立结果核验.json")}})
    return len(plots)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--run",type=Path,action="append")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    base=args.dataset_root.resolve(); default=output_root(base)
    out=args.output or default.parents[1]/"03_验收证据"/("n21_rc_independent_"+uuid4().hex)
    sources=resolve_runs(args.run,default.parent,"n21_rc_stgt_*")
    print(f"N21独立复核完成，{audit(base,sources,out)}张中文图：{out}")
