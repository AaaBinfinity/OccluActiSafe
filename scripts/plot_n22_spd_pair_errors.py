"""绘制实际共同目标两臂的 minADE，并标出采集侧与同目标差值。"""
import os
from pathlib import Path
from uuid import uuid4
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_n22_spd_forecasts import ROOT,unique_finished
from occluactisafe.evaluation.projection_metrics import records,file_sha,dump
from occluactisafe.evaluation.spd_forecast_sources import verified


def plot(root):
    node=root/ROOT
    run=unique_finished(node/"02_运行产物","n22_spd_gru_*","SPD实际预测汇总.json")
    sig=json.loads((run/"逐文件哈希.json").read_bytes())
    out=node/"03_验收证据"/("n22_spd_pair_errors_"+uuid4().hex)
    out.mkdir(parents=True)
    results=[];sources={}
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"svg.fonttype":"none"})
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained",sharex="row",sharey="row")
    for col,seed in enumerate((17,29,43)):
        name=f"种子{seed}_全目标逐臂评分与拒绝.jsonl"
        src=verified(run/name,sig[name])
        sources[name]=sig[name]
        pairs=[r for r in records(src) if set(r["metrics"])=={"rgb","reference"}]
        x=np.array([r["metrics"]["reference"]["minADE_m"] for r in pairs])
        y=np.array([r["metrics"]["rgb"]["minADE_m"] for r in pairs])
        if len(x)!=149 or not np.isfinite(x+y).all():
            raise ValueError("共同分母或误差发生变化")
        side=np.array([r["key"].split("_")[1] for r in pairs])
        ax=axes[0,col]
        for code,label,c in (("vehicle-side","车端","#2266a2"),("infrastructure-side","路侧","#c56626")):
            m=side==code
            ax.scatter(x[m],y[m],s=12,alpha=.6,color=c,label=f"{label} n={m.sum()}")
        high=max(x.max(),y.max())
        ax.plot([0,high],[0,high],"--",color="gray",lw=.8)
        ax.set(title=f"种子 {seed}",xlabel="标注历史 minADE（米）",aspect="equal")
        if col==0: ax.set_ylabel("RGB 历史 minADE（米）")
        ax.legend(fontsize=8)
        diff=y-x;order=np.argsort(diff)
        ax=axes[1,col];ax.step(diff[order],np.arange(1,len(x)+1)/len(x),where="post",color="#42756f")
        ax.axvline(0,color="gray",ls="--");ax.set(xlabel="同目标 RGB − 标注历史 minADE（米）",ylim=(0,1.04))
        if col==0: ax.set_ylabel("经验累积比例")
        ax.set_title(f"差值均值 {diff.mean():+.2f} 米 · 中位数 {np.median(diff):+.2f} 米",fontsize=10)
        results.append(dict(seed=seed,n=len(diff),mean_delta_m=float(diff.mean()),median_delta_m=float(np.median(diff)),
            lower=int((diff<0).sum()),equal=int((diff==0).sum()),higher=int((diff>0).sum()),
            pairs=[dict(key=r["key"],token=r["token"],gt_track_id=r["id"],reference_minADE_m=a,rgb_minADE_m=b,
                        delta_m=b-a) for r,a,b in zip(pairs,x,y)]))
    fig.suptitle("四个已知路口开发 · 完整五秒共同样本 · 每个点代表一个源侧目标与锚点")
    raw=out/"三种子配对误差与同目标差值.json"
    dump(raw,dict(sources=sources,run=str(run),results=results))
    assets=[]
    for ext in ("png","svg"):
        p=out/("真实共同目标的两臂误差与差值分布."+ext)
        fig.savefig(p,dpi=160)
        assets.append(dict(file=p.name,sha256=file_sha(p),source=raw.name))
    plt.close(fig)
    dump(out/"图表来源与哈希.json",dict(raw_sha256=file_sha(raw),outputs=assets))
    print(out)


if __name__=="__main__":
    plot(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")).resolve(strict=True))
