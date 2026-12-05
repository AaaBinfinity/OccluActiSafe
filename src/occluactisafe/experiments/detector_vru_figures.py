"""同帧大类输出的细类误差、完整延迟和开发或确认阶段的可复算图表。"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .detector_site_figures import ARMS, LABELS, PHASE, _table
from .detector_vru import BROAD, PRIMARY, gates
from .resolution_trial import require
from .run_store import read_json, sha256, write_json
from .visual_fonts import configure_plot_fonts


FOLDER = "交通参与者大类实测图表"
INDEX = "图表来源与哈希.json"
NAMES = ("原细类与大类实测原值.csv", "空帧误报与端到端时延.csv",
         "按行人与骑行者对照原细类和大类召回.png", "按行人与骑行者对照原细类和大类召回.svg")


def _tables(arms):
    values, timing = [], []
    for name, label in zip(ARMS, LABELS):
        arm = arms[name]
        for domain in ("SPD", "CARLA"):
            section = arm["scores"][domain]
            row = dict(权重=label, 域=domain, 帧数=arm["frames"][domain], 两大类宏F1=section["macro_f1"])
            for cls in BROAD:
                row.update({cls+"_"+k: v for k,v in section["broad"][cls].items()})
            for cls in PRIMARY:
                row.update({cls+"_"+k: v for k,v in section["by_gt_fine"][cls].items()})
            values.append(row)
            actual = arm["timing"][domain]
            timing.append(dict(权重=label, 域=domain, 实际同帧计时帧数=actual["same_run_frames"],
                               真实检测至大类输出p95毫秒=actual["same_run_e2e_p95_ms"],
                               空帧数=arm["negative_frames"] if domain=="CARLA" else None,
                               大类空帧误报=arm["negative_fp_broad"] if domain=="CARLA" else None,
                               其他类别空帧误报=arm["negative_fp_extras"] if domain=="CARLA" else None,
                               全部保留输出空帧误报=arm["negative_fp_all"] if domain=="CARLA" else None,
                               原细类空帧误报总数=sum(arm["negative_original_by_fine"].values()) if domain=="CARLA" else None))
    return values,timing


def _plot(folder,phase,arms):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    configure_plot_fonts()
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
    x=np.arange(len(ARMS))
    try:
        for ax,cls,title in zip(axes,("pedestrian","cyclist"),("真实行人","真实骑行者")):
            raw=[arms[a]["scores"]["SPD"]["by_gt_fine"][cls] for a in ARMS]
            den=raw[0]["source_gt"]
            require(all(r["source_gt"]==den for r in raw),"四臂可见目标分母不同")
            for offset,key,label,color in ((-.19,"original_fine_recall","按原细类检出","#335E88"),
                                           (.19,"detected_as_broad_recall","按弱势交通参与者检出","#A96836")):
                vals=[r[key] for r in raw]
                bars=ax.bar(x+offset,[np.nan if v is None else v for v in vals],width=.36,color=color,label=label)
                ax.bar_label(bars,labels=["NA" if v is None else f"{v:.1%}" for v in vals],padding=2,fontsize=9)
            ax.set(xticks=x,xticklabels=LABELS,ylim=(0,1.13),ylabel="召回率",title=f"{title} · {den:,} 个标注")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.axhline(.5,color=".4",ls="--",lw=.8)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].legend(loc="lower left",bbox_to_anchor=(0,-.24),ncols=2,frameon=False)
        off=arms["official"]
        fig.suptitle(f"{PHASE[phase]} · {off['model']} · SPD {off['frames']['SPD']:,} 帧 · 全尺度",
                     fontsize=15,fontweight="bold")
        for ext,meta in (("png",{"Software":"N17"}),("svg",{"Date":None})):
            fig.savefig(folder/(NAMES[2].rsplit(".",1)[0]+"."+ext),dpi=200,metadata=meta)
    finally:
        plt.close(fig)


def write_figures(directory,phase,arms):
    """返回相对阶段目录的SHA；重复读取时核对已封存原件和图源。"""
    directory=Path(directory)
    require(directory.is_dir() and phase in PHASE and set(arms)==set(ARMS),"大类图需要完整阶段四臂")
    official=arms["official"]
    for name in ARMS[1:]:
        gates(arms[name],official)
        require(arms[name]["seed"]==int(name.split("_")[1]),"大类图seed身份不符")
    require(all(arms[a]["timing"][d]["same_run_e2e_p95_ms"] is not None for a in ARMS for d in ("SPD","CARLA")),
            "正式大类图缺少原生整链实测")
    data=json.dumps(arms,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
    source=dict(phase=phase,algorithm_sha256=official["algorithm_sha256"],code_sha256=sha256(Path(__file__)),
                all_scores_sha256=hashlib.sha256(data).hexdigest(),
                weights={a:arms[a]["weight_sha256"] for a in ARMS},
                raw_predictions={a:arms[a]["predictions_sha256"] for a in ARMS})
    target=directory/FOLDER
    if not target.exists():
        with TemporaryDirectory(dir=directory,prefix=".vru-figures-") as temp:
            out=Path(temp)/"figures"
            out.mkdir()
            values,latency=_tables(arms)
            _table(out/NAMES[0],values)
            _table(out/NAMES[1],latency)
            _plot(out,phase,arms)
            write_json(out/INDEX,dict(source=source,files={n:sha256(out/n) for n in NAMES}))
            try:
                out.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    files={n:sha256(target/n) for n in NAMES}
    require({p.name for p in target.iterdir()}==set(NAMES)|{INDEX}
            and read_json(target/INDEX)==dict(source=source,files=files),"已有大类图表内容或来源改变")
    return {(Path(FOLDER)/n).as_posix():v for n,v in {**files,INDEX:sha256(target/INDEX)}.items()}
