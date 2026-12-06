"""从既有 N22 预测重绘三张标题截断的轨迹图。默认核对原件，--write 才写入独立补图目录。"""
import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
from PIL import Image

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(REPO)]
from evaluate_n22_spd_forecasts import plt, trajectory_case
from evaluate_n22_spd_rc import DEV, FUTURE, INDEX, INPUT, INPUT_HASH, LEDGER, NODE, PROOF, REPORT, VAL, read, require
from occluactisafe.evaluation.projection_metrics import file_sha, records
from occluactisafe.evaluation.spd_forecast_sources import verified
from occluactisafe.experiments.prediction_matrix import publish

RUN=NODE/"02_运行产物/n22_spd_rc_c651d8a92bd843f2b05fd0727eaaf34b"
INDEX_SHA="8bf521b02d3871e1120d995e6361f4d7eb7fb7100b0bcf5dea37c2273a9c7689"
CASES=((DEV,"reference","spd_infrastructure-side_0052_009629","003991",159),
       (DEV,"rgb","spd_infrastructure-side_0054_009969","002391",200),
       (VAL,"reference","spd_vehicle-side_0078_014378","007208",1283))


def text_bounds(fig):
    fig.canvas.draw()
    title=fig._suptitle
    area=title.get_window_extent(fig.canvas.get_renderer())
    width,height=fig.canvas.get_width_height()
    require(0<=area.x0<area.x1<=width and 0<=area.y0<area.y1<=height, "标题超出实际画布边界")
    return {"canvas_px":[width,height],"title_bounds_px":[float(x) for x in area.extents],"title":title.get_text()}


def original_files(root):
    directory=root/RUN
    index=read(verified(directory/INDEX,INDEX_SHA))
    require(len(index)==47,"原封存的47件清单不同")
    for name,digest in index.items():
        verified(directory/name,digest)
    return index


def redraw(root,write=False):
    old=original_files(root)
    if not write:
        return {"status":"checked","source_run":str(root/RUN),"source_files":len(old),"index_sha256":INDEX_SHA}
    proof=read(verified(root/INPUT/PROOF,INPUT_HASH))
    source=root/RUN
    meta=list(records(verified(root/INPUT/LEDGER,proof["checksums"][LEDGER])))
    targets=list(records(verified(root/INPUT/FUTURE,proof["checksums"][FUTURE])))
    report=read(source/REPORT)
    predfile=report["forward"]["17"]["path"]
    sources={str(RUN/INDEX):INDEX_SHA,str(RUN/REPORT):old[REPORT],str(RUN/predfile):old[predfile],
             str(INPUT/PROOF):INPUT_HASH,str(INPUT/LEDGER):proof["checksums"][LEDGER],str(INPUT/FUTURE):proof["checksums"][FUTURE]}
    out=root/NODE/"03_验收证据"/("n22_spd_rc_case_gallery_"+uuid4().hex)
    out.mkdir(parents=True,exist_ok=False)
    outputs=[]; cases=[]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,
                        "svg.fonttype":"none","path.simplify":False})
    try:
        with np.load(verified(source/predfile,old[predfile]),allow_pickle=False) as pred:
            xy,logits=pred["predictions_world_xy_m"],pred["logits"]
        for role,arm,key,track,index in CASES:
            matching=[r for r in targets if (r["role"],r["key"],r["gt_track_id"])==(role,key,track)]
            require(len(matching)==1,"原案例目标身份有误")
            case=matching[0];other="reference" if arm=="rgb" else "rgb"
            require(case[arm+"_history"]==index and case[other+"_history"] is None and case["future"] is not None and
                    (meta[index]["key"],meta[index]["arm"])==(key,arm),"原案例历史/未来资格发生变化")
            fig,name=trajectory_case(case,meta,xy,logits,arm+"_only")
            layout=text_bounds(fig)
            anchor=np.asarray(meta[index]["history"][-1]["xy_m"])
            curves=fig.axes[0].lines
            expected=[np.asarray([p["xy_m"] for p in meta[index]["history"]]),np.asarray(case["future"]),*xy[index]]
            require(len(curves)==8 and all(np.array_equal(line.get_xydata(),points-anchor) for line,points in
                    zip(curves,expected,strict=True)),"历史、离线真实未来或任一候选轨迹坐标发生改变")
            for ext in ("png","svg"):
                original=name+"."+ext
                sources[str(RUN/original)]=old[original]
                path=out/(name+"_宽版."+ext)
                fig.savefig(path,dpi=155)
                if ext=="png":
                    with Image.open(path) as image:
                        require(image.width>=1200,"宽版图片分辨率不足")
                        image.verify()
                else:
                    labels=[t.text or "" for t in ElementTree.parse(path).iter("{http://www.w3.org/2000/svg}text")]
                    require(all(s in labels for s in layout["title"].splitlines()),"SVG 标题行缺失")
                outputs.append({"file":path.name,"sha256":file_sha(path),"original_file":original,"original_sha256":old[original]})
            plt.close(fig)
            cases.append({"frame":key,"track_id":track,"token":case["token"],"arm":arm,"input_index":index,
                          "seed":17,"coordinate_paths_verified":len(curves),"title_layout":layout})
        require(old==original_files(root),"绘制后原47件结果改变")
        gallery=out/"补充图表来源与哈希.json"
        publish(gallery,{"status":"verified","source_run":str(RUN),"source_path_base":"dataset_root",
                        "sources":sources,"cases":cases,"outputs":outputs,"model_forwards":0,"training_updates":0,
                        "source_code_sha256":{n:file_sha(REPO/n) for n in
                        ("scripts/redraw_n22_spd_rc_cases.py","scripts/evaluate_n22_spd_forecasts.py")},
                        "scope":"保留原47件及截断的三组旧图；补充图使用相同历史、未来与六条模型预测。"})
        final=out/"补图产物与哈希.json"
        publish(final,{p.name:file_sha(p) for p in sorted(out.iterdir()) if p.is_file()})
        return {"status":"verified","directory":str(out),"figures":len(outputs),"index_sha256":file_sha(final),
                "gallery_sha256":file_sha(gallery)}
    except BaseException as exc:
        publish(out/"绘图失败.json",{"status":"failed","error":repr(exc)})
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    print(json.dumps(redraw(args.dataset_root.resolve(strict=True),args.write),ensure_ascii=False,indent=2))
