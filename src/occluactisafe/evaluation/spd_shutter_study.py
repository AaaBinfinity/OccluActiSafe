"""复算冻结 SPD 开发帧的参考时刻，并另存选择序列的框接点误差来源。"""
import argparse
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from occluactisafe.data.spd_projection import SPDGeometry
from occluactisafe.evaluation.projection_metrics import BANDS, dump, file_sha
from occluactisafe.evaluation.spd_shutter_reference import rescore
from occluactisafe.evaluation.spd_contact_oracle import diagnose


def figures(out, times, fit):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts

    configure_plot_fonts()
    fig,axes = plt.subplots(2,2,figsize=(11.5,7),constrained_layout=True)
    for j,(band,limit) in enumerate(BANDS.items()):
        ax = axes[0,j]
        values = [times[a]["by_distance"][band] for a in ("nominal_common","shutter_common")]
        p95 = [x["p95_m"] for x in values]
        ax.bar(["同号点云姿态","离线快门参考"],p95,color=["#63849b","#4e866b"])
        for i,(v,info) in enumerate(zip(p95,values)):
            ax.text(i,v,f'{v:.2f} m\n{info["valid_count"]}/{info["reference_count"]}',ha="center",va="bottom")
        ax.set_ylim(0,1.35*max(limit,*p95))
        ax.axhline(limit,linestyle="--",color="#ad5551")
        ax.set(ylabel="水平误差 p95（m）",title="冻结开发输出 · "+band.replace("_","–")+" m")
        ax = axes[1,j]
        rows={r["arm"]:r for r in fit["error_summary"] if r["side"]=="both" and r["band"]==band
              and r["metric"]=="ground_plane_m"}
        ordered=[rows[a] for a in ("gt_box","raw_detection","projected_footprint")]
        values=[r["p95"] for r in ordered]
        ax.bar(["官方二维框底","YOLO 框底","真底面中心投影"],values,color=["#63849b","#be905c","#4e866b"])
        for i,(v,row) in enumerate(zip(values,ordered)):
            ax.text(i,v,f'{v:.2f} m\n{row["valid"]} 个',ha="center",va="bottom")
        ax.set_ylim(0,1.35*max(limit,*values))
        ax.axhline(limit,linestyle="--",color="#ad5551")
        ax.set(ylabel="真底面高程已知时 p95（m）",title="选择折诊断 · "+band.replace("_","–")+" m")
    assets=[]
    for ext in ("png","svg"):
        path=out/("快门参考与真实框底误差分解."+ext)
        fig.savefig(path,dpi=160)
        assets.append(dict(file=path.name,sha256=file_sha(path)))
    plt.close(fig)
    dump(out/"图表来源与哈希.json",{"sources":{name:file_sha(out/name) for name in (
        "快门与名义时刻同分母定位.json","拟合框与深度诊断摘要.json")},"outputs":assets})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--output-parent",type=Path)
    args=parser.parse_args(argv)
    node=args.dataset/"artifacts/节点资料/N18_相机标定与视频融合"
    review=node/"04_开发与复核"
    out=(args.output_parent or review)/f"n18_spd_shutter_{uuid4().hex}"
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    root=Path(__file__).resolve().parents[3]
    source=Path(__file__).resolve().parent
    dump(out/"冻结评分任务身份.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=root).strip(),
         source_sha256={n:file_sha(source/n) for n in ("spd_contact_oracle.py","spd_shutter_reference.py","spd_shutter_study.py")},
         authoritative_dataset_document="https://raw.githubusercontent.com/AIR-THU/DAIR-V2X-Seq/main/dataset/v2x-seq-spd/README.md",
         detector_updates=0,detector_forwards=0,bracket_role="offline_only",new_development_parameter_selection=False))
    g=SPDGeometry(args.dataset/"V2X-Seq-SPD")
    try:
        fit=diagnose(g,review/"n18_spd_stereo_input_ca4c958463424bc1b42cc9822c378c16",
                     review/"n18_spd_stereo_3e670bf386404998ac4b7225527d2b0b",out)
        times=rescore(g,node/"02_运行产物/n18_projection_98c4d5180e5b4ec090083766a21ea249",out)
        figures(out,times,fit)
        dump(out/"实际读取的官方标定与标签哈希.json",g.digests)
        dump(out/"复算产物核验清单.json",dict(status="completed",files=[
             dict(file=p.name,sha256=file_sha(p),bytes=p.stat().st_size) for p in sorted(out.iterdir())]))
    except Exception as exc:
        dump(out/"评分中断.json",dict(status="failed",reason=repr(exc)))
        raise


if __name__ == "__main__":
    main()
