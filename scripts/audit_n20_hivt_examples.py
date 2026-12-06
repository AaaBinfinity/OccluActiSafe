"""复算官方样例的原始预测和全部图片，同时验证真实训练更新拒绝有效标签 NaN。"""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch

from check_n20_tfd_examples import NODE, HiVTAdapter, fixture, sha256, write_json
from prepare_n20_hivt import root_path
from occluactisafe.prediction.hivt_train import update


def audit(native, tfd, out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    samples = []
    for directory,name,key in ((native,"原生模型与五个官方样例.json","rows"),(tfd,"清华与项目样例及机制核验.json","samples")):
        doc = json.loads((directory/name).read_bytes())
        if doc["status"]!="completed":
            raise ValueError("缺少完整样例回执")
        records=[]
        for row in doc[key]:
            archive=directory/row["arrays"]
            assert sha256(archive)==row["arrays_sha256"]
            with np.load(archive,allow_pickle=False) as data:
                pred,truth,weights=data["predicted"],data["truth"],data["weights"]
                assert np.isfinite(pred).all() and np.isfinite(weights).all() and np.isclose(weights.sum(),1)
                error=np.linalg.norm(pred-truth[None],axis=-1)
                ade,fde=float(error.mean(axis=-1).min()),float(error[:,-1].min())
                if "minADE_m" in row:
                    np.testing.assert_allclose([ade,fde],[row["minADE_m"],row["minFDE_m"]],rtol=0,atol=1e-10)
                records.append(dict(file=archive.name,sha256=sha256(archive),frames=pred.shape[1],modes=pred.shape[0],
                                    minADE_m=ade,minFDE_m=fde))
        listing=directory/"图表来源与哈希.json"
        assert sha256(listing)==doc["figure_manifest_sha256"]
        graph=json.loads(listing.read_bytes())
        for source,digest in graph["sources"].items():
            assert sha256(directory/source)==digest
        for item in graph["files"]:
            assert sha256(directory/item["file"])==item["sha256"]
        samples.append(dict(directory=str(directory),result_sha256=sha256(directory/name),predictions=records,charts=len(graph["files"])))
    assert [len(d["predictions"]) for d in samples]==[5,2]
    torch.manual_seed(17)
    model=HiVTAdapter(historical_steps=20,future_steps=40)
    batch=fixture()
    batch["target_origin"]=np.zeros((2,2))
    truth=np.zeros((2,40,2),np.float32)
    truth[0,5,0]=np.nan
    bank=SimpleNamespace(inputs=lambda i:batch,labels=lambda i:(truth,np.ones((2,40),bool)))
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    ident=[p.detach().clone() for p in model.parameters()]
    try:
        update(model,opt,bank,[0,1],{"gradient_clip":1.},"cpu")
    except RuntimeError as exc:
        if "训练损失非有限" not in str(exc):
            raise
        reason=str(exc)
    else:
        raise AssertionError("有效未来 NaN 未被拒绝")
    assert not opt.state and all(torch.equal(a,b) for a,b in zip(ident,model.parameters()))
    path=root_path()/"作者原版/weights/作者HiVT64.ckpt"
    old_failure=None
    try:
        torch.load(path,map_location="cpu",weights_only=True)
    except pickle.UnpicklingError as exc:
        old_failure=str(exc)
    assert old_failure and "ModelCheckpoint" in old_failure
    receipt = dict(status="completed",examples=samples,finite_supervision_guard={"valid_nan_rejected":reason,"steps":0,"parameters_unchanged":True},
        original_load_failure={"original_run":"n20_argoverse_3e416eea72af4edea1f8f63c257628bc","original_source":"d337831",
            "reproduced_cause":old_failure,"required_global":"pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
            "fixed_source":"69af299","weights_only":True,"verification":samples[0]["result_sha256"]})
    write_json(out/"官方样例独立复算与错误留证.json",receipt)
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    dev=NODE/"04_开发与复核"
    p.add_argument("--native",type=Path,default=dev/"n20_argoverse_524e454696104b0f9a17de5b9d8e9dfc")
    p.add_argument("--tfd",type=Path,default=dev/"n20_tfd_examples_683ef8d6d5e44dd4a73a88a713bcec24")
    p.add_argument("--output",type=Path,default=NODE/"03_验收证据"/("n20_examples_audit_"+uuid4().hex))
    a=p.parse_args()
    audit(a.native.resolve(),a.tfd.resolve(),a.output.resolve())
