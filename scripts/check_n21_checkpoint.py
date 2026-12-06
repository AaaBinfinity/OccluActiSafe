"""M08 两个机制场景的一次真实更新、恢复与不兼容配置检查。"""
import argparse
import os
from pathlib import Path
import sys
from uuid import uuid4

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.evaluation.rc_mechanisms import constant_velocity_batch
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.rc_stgt import RCSTGT, scene_loss
from occluactisafe.prediction.train import load_checkpoint, save_checkpoint


def run(directory):
    directory.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(17)
    torch.set_num_threads(2)
    def network():
        return RCSTGT(historical_steps=20,future_steps=40,dropout=0.)
    data,truth,mask=constant_velocity_batch(b=2,n=1)
    model=network()
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    before=model.displacement[-1].weight.detach().clone()
    loss,_=scene_loss(model(data),truth,mask)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    assert not torch.equal(before,model.displacement[-1].weight)
    model.eval()
    with torch.no_grad():
        original=model(data)
    contract={"modes":6,"normalization":"metric CV mechanism","history":20,"future":40}
    ckpt=directory/"best.pt"
    save_checkpoint(ckpt,model,opt,contract,{"steps":1})
    restored=network().eval()
    restored_opt=torch.optim.AdamW(restored.parameters(),lr=.0003)
    rejected=[]
    for name,wrong in (("modes",3),("normalization","wrong")):
        try:
            load_checkpoint(ckpt,restored,restored_opt,{**contract,name:wrong})
        except ValueError:
            rejected.append(name)
    assert rejected==["modes","normalization"]
    progress=load_checkpoint(ckpt,restored,restored_opt,contract)
    assert progress["steps"]==1 and len(opt.state)==len(restored_opt.state)>0
    with torch.no_grad():
        after=restored(data)
    for key in ("pred","mode_logits"):
        torch.testing.assert_close(original[key],after[key],atol=0,rtol=0)
    write_json(directory/"checkpoint_roundtrip.json",dict(status="completed",device="cpu",scenes=2,targets=2,updates=1,
        loss=float(loss.detach()),gradient_norm=float(grad),parameters_changed=True,pred_and_logits_exact=True,
        optimizer_states_restored=len(restored_opt.state),restored_steps=progress["steps"],rejected=rejected,
        weight_sha256=sha256(ckpt),project_training_exposure=0))
    print(directory,flush=True)


if __name__=="__main__":
    root=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=root/"artifacts/节点资料/N21_可靠性时空图预测/03_验收证据"/("n21_two_scene_"+uuid4().hex))
    run(p.parse_args().output.resolve())
