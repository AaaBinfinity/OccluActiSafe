"""使用原作者发布的 HiVT-64 和 Argoverse 1.1 官方 5 段小样例执行前向。"""
import __future__
import argparse
import ast
from io import BytesIO
from itertools import permutations, product
import json
import os
from pathlib import Path
import sys
import tarfile
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.prediction.evaluate import sha256, write_json
from prepare_n20_hivt import root_path
from prepare_n20_hivt_native import COMMIT


DATASET = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
NODE = DATASET/"artifacts/节点资料/N20_官方HiVT基线"


class NativeMap:
    """按发布的索引表取相交车道包围盒，再将原 XML 中心线和属性交给作者函数。"""
    def __init__(self, root):
        self.lanes, self.boxes, self.ids = {}, {}, {}
        for xml in sorted((root/"maps").glob("*.xml")):
            city = xml.stem.split("_")[2]
            dom = ET.parse(xml).getroot()
            nodes = {r.get("id"):(float(r.get("x")),float(r.get("y"))) for r in dom.iter("node")}
            lanes = {}
            for r in dom.iter("way"):
                points = np.asarray([nodes[n.get("ref")] for n in r.iter("nd")])
                tags = {t.get("k"):t.get("v") for t in r.iter("tag")}
                lanes[int(r.get("lane_id"))] = points,tags
            self.lanes[city] = lanes
        with tarfile.open(root/"hd_maps.tar.gz","r:gz") as package:
            for member in package:
                name = Path(member.name).name
                if name.startswith(".") or not member.isfile():
                    continue
                city = name.split("_")[0]
                if name.endswith("_halluc_bbox_table.npy"):
                    self.boxes[city] = np.load(BytesIO(package.extractfile(member).read()),allow_pickle=False)
                if name.endswith("_tableidx_to_laneid_map.json"):
                    ids = json.load(package.extractfile(member))
                    self.ids[city] = np.array([int(ids[str(i)]) for i in range(len(ids))])
        if set(self.lanes) != {"PIT","MIA"} or any(len(self.ids[c]) != len(self.boxes[c]) for c in self.lanes):
            raise ValueError("官方地图与索引行数不符")

    def get_lane_ids_in_xy_bbox(self,x,y,city,radius):
        box = self.boxes[city]
        selected = (box[:,0] <= float(x)+radius) & (box[:,2] >= float(x)-radius)
        selected &= (box[:,1] <= float(y)+radius) & (box[:,3] >= float(y)-radius)
        return self.ids[city][selected].tolist()

    def get_lane_segment_centerline(self,i,c):
        return self.lanes[c][i][0]

    def lane_is_in_intersection(self,i,c):
        return self.lanes[c][i][1]["is_intersection"]=="True"

    def lane_has_traffic_control_measure(self,i,c):
        return self.lanes[c][i][1]["has_traffic_control"]=="True"

    def get_lane_turn_direction(self,i,c):
        return self.lanes[c][i][1]["turn_direction"]


def native_runtime(env):
    native = env/"作者原版"
    origin = native/"原作者版本与来源.json"
    catalog = json.loads(origin.read_bytes())
    if catalog["commit"] != COMMIT:
        raise ValueError("原作者提交变化")
    changes = {row["file"]:row["sha256"] for row in json.loads((native/"运行时兼容文件.json").read_bytes())}
    for row in catalog["files"]:
        key = row["path"]
        if sha256(native/"upstream"/key)!=row["sha256"] or sha256(native/"compat"/key)!=changes.get(key,row["sha256"]):
            raise ValueError(f"原作者文件校验失败 {key}")
    sys.path[:0] = [str(native/"compat"),str(native/"packages"),str(env/"packages")]
    import pandas as pd
    from models.hivt import HiVT
    from utils import TemporalData
    if not Path(sys.modules[HiVT.__module__].__file__).resolve().is_relative_to((native/"compat").resolve()):
        raise ValueError("请用新 Python 进程运行原生样例，避免与清华版同名模块混淆")
    path = native/"upstream/datasets/argoverse_v1_dataset.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"process_argoverse","get_lane_features"}]
    # 直接执行作者的两个完整函数。其余模块依赖（可视化、DataSet 等）与前向无关。
    scope = dict(np=np,pd=pd,torch=torch,os=os,permutations=permutations,product=product)
    exec(compile(tree,str(path),"exec",flags=__future__.annotations.compiler_flag),scope)
    checkpoint = native/"weights/作者HiVT64.ckpt"
    receipt = json.loads((native/"作者64维权重来源.json").read_bytes())
    if receipt["commit"]!=COMMIT or sha256(checkpoint)!=receipt["sha256"]:
        raise ValueError("原作者权重校验失败")
    from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
    if set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint))!={"pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"}:
        raise ValueError("原作者权重的类型清单变化")
    with torch.serialization.safe_globals([ModelCheckpoint]):
        weight = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model = HiVT(**dict(weight["hyper_parameters"]))
    model.load_state_dict(weight["state_dict"],strict=True)
    model.eval()
    if (model.historical_steps,model.future_steps,model.num_modes)!=(20,30,6):
        raise ValueError("权重时域与原生 Argoverse 协议不符")
    return model, TemporalData, scope["process_argoverse"], dict(commit=COMMIT,source_manifest=sha256(origin),
        compat_sha256=sha256(native/"运行时兼容文件.json"),weight=receipt,loader_sha256=sha256(path))


def plot_examples(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Microsoft YaHei","DejaVu Sans"]
    fig, axes = plt.subplots(2,3,figsize=(13.2,8),layout="constrained")
    for ax,row in zip(axes.flat,rows):
        with np.load(out/row["arrays"]) as data:
            hist, observed, pred, truth, weights = (data[k] for k in
               ("history","history_mask","predicted","truth","weights"))
            ax.plot(*hist[observed].T,color="0.25",linewidth=2,label="20 步历史")
            for k, mode in enumerate(pred):
                ax.plot(*np.vstack((hist[-1],mode)).T,color="#307fbd",alpha=.3+.65*float(weights[k]))
            ax.plot(*truth.T,color="#c3403b",marker=".",markersize=2,label="30 步实测")
            ax.set_aspect("equal",adjustable="datalim")
            ax.set(title=f'{row["city"]} · {row["scene"]}',xlabel="局部 x / m",ylabel="局部 y / m")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center")
    fig.suptitle("Argoverse 1.1 公开样例与原作者 HiVT-64 的六条预测")
    files = []
    for ext in ("png","svg"):
        path = out/f"原作者模型五段轨迹对照.{ext}"
        fig.savefig(path,dpi=150)
        files.append({"file":path.name,"sha256":sha256(path)})
    plt.close(fig)
    write_json(out/"图表来源与哈希.json",{"sources":{r["arrays"]:sha256(out/r["arrays"]) for r in rows},"files":files})


def run(root, env, out):
    torch.set_num_threads(4)
    root,env,out = root.resolve(),env.resolve(),out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest = root/"原生样例来源与成员哈希.json"
    record = json.loads(manifest.read_bytes())
    for row in record["members"]:
        if sha256(root/row["file"]) != row["sha256"]:
            raise ValueError("Argoverse 原始样例不匹配")
    if sha256(root/"hd_maps.tar.gz")!=record["packages"]["hd_maps.tar.gz"]["sha256"]:
        raise ValueError("Argoverse 地图包不匹配")
    model, data_cls, prepare, identity = native_runtime(env)
    import pandas as pd
    geometry = NativeMap(root)
    history_dir = out/"仅历史的原图输入"
    history_dir.mkdir()
    rows = []
    for path in sorted((root/"scenes").glob("*.csv")):
        df = pd.read_csv(path)
        times = np.sort(df.TIMESTAMP.unique())
        hist = df[df.TIMESTAMP.isin(times[:20])]
        source = history_dir/path.name
        hist.to_csv(source,index=False,float_format="%.17g")
        parts = prepare("test",str(source),geometry,50.)
        if parts["y"] is not None or parts["positions"][:,20:].count_nonzero() or not parts["padding_mask"][:,20:].all():
            raise ValueError("前向输入包含未来观测")
        data = data_cls(**parts)
        agent = int(parts["agent_index"])
        with torch.inference_mode():
            modes,logits = model(data)
            xy = (modes[:,agent,:,:2] @ data.rotate_mat[agent].T).numpy()
            weights = torch.softmax(logits[agent],-1).numpy()
        history = parts["positions"][agent,:20].numpy()
        origin = parts["origin"].numpy()[0]
        theta = float(parts["theta"])
        c,s = np.cos(theta),np.sin(theta)
        true = df[(df.OBJECT_TYPE=="AGENT") & df.TIMESTAMP.isin(times[20:])].sort_values("TIMESTAMP")
        truth = (true[["X","Y"]].to_numpy()-origin) @ np.array([[c,-s],[s,c]])
        xy += history[-1]
        if not (xy.shape==(6,30,2) and truth.shape==(30,2) and np.isfinite(xy).all() and
                np.isclose(weights.sum(),1.) and parts["lane_actor_index"].shape[1]>0):
            raise ValueError("原生预测形状、时域、地图边或概率断言失败")
        npz = out/f"原生样例_{path.stem}_轨迹原值.npz"
        np.savez_compressed(npz,history=history,history_mask=(~parts["padding_mask"][agent,:20]).numpy(),
                        predicted=xy,truth=truth,weights=weights,logits=logits[agent].detach().numpy())
        err = np.linalg.norm(truth[None]-xy,axis=-1)
        rows.append(dict(scene=path.stem,city=parts["city"],source_sha256=sha256(path),history_sha256=sha256(source),
               actors=parts["num_nodes"],lane_vectors=len(parts["lane_vectors"]),lane_edges=parts["lane_actor_index"].shape[1],
               anchor_s=float(times[19]),future_frames=len(truth),shape=list(xy.shape),weights=weights.tolist(),
               minADE_m=float(err.mean(axis=1).min()),minFDE_m=float(err[:,-1].min()),arrays=npz.name,arrays_sha256=sha256(npz)))
    if len(rows)!=5:
        raise ValueError("官方小样例场数不符")
    plot_examples(out, rows)
    write_json(out/"原生模型与五个官方样例.json",dict(status="completed",device="cpu",model="原作者 HiVT-64 官方已训练权重",
        identity=identity,official_sample_manifest=sha256(manifest),upstream_preprocessor="original process_argoverse(test, history-only CSV), original get_lane_features",
        project_training=False,rows=rows,figure_manifest_sha256=sha256(out/"图表来源与哈希.json")))
    print(out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DATASET/"补充输入/N20/argoverse_av1_1")
    parser.add_argument("--env",type=Path,default=root_path())
    parser.add_argument("--output",type=Path,default=NODE/"04_开发与复核"/("n20_argoverse_"+uuid4().hex))
    args=parser.parse_args()
    run(args.root,args.env,args.output)
