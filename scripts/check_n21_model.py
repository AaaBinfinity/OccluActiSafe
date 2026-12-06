"""N21 因果、掩码、检查点与十二条匀速机制拟合，原始记录仅写硬盘。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from occluactisafe.common.device import inventory, seed_everything, select_device
from occluactisafe.evaluation.rc_mechanisms import check_mechanisms, constant_velocity_batch
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.prediction.evaluate import sha256, write_json
from occluactisafe.prediction.rc_stgt import RCSTGT, scene_loss
from occluactisafe.prediction.telemetry import StepLog
from occluactisafe.prediction.train import enforce_budget, load_checkpoint, save_checkpoint, working_set_bytes

DATASET=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))


def create():
    return RCSTGT(historical_steps=20,future_steps=40,num_modes=6,dropout=0)


def charts(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"]=["Microsoft YaHei","DejaVu Sans"]
    with (out/"smoke_train.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    sources={k:sha256(out/k) for k in ("smoke_train.csv","匀速夹具与输出原值.npz")}
    names=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,key,label in zip(axes.flat,("loss","train_minADE_m","gradient_norm_before_clip","step_seconds"),
                  ("监督损失","训练 minADE / m","裁剪前梯度范数","更新耗时 / s")):
        ax.plot([int(r["global_step"]) for r in rows],[float(r[key]) for r in rows],linewidth=1)
        ax.set(xlabel="优化更新",ylabel=label)
    fig.suptitle("12 条匀速机制轨迹 · 逐更新原值")
    def save(fig,name):
        for ext in ("png","svg"):
            path=out/f"{name}.{ext}"; fig.savefig(path,dpi=150)
            names.append(dict(file=path.name,sha256=sha256(path)))
        plt.close(fig)
    save(fig,"匀速夹具逐更新指标")
    with np.load(out/"匀速夹具与输出原值.npz") as d:
        fig,axes=plt.subplots(3,4,figsize=(13,9),layout="constrained")
        for i,ax in enumerate(axes.flat):
            truth=d["truth"][i,0]; all_modes=d["pred"][i,0]
            winner=np.linalg.norm(all_modes-truth,axis=-1).mean(-1).argmin()
            ax.plot(*d["history"][i,0].T,color="#20282b",label="历史")
            ax.plot(*truth.T,color="#b84742",label="匀速夹具真值")
            ax.plot(*all_modes[winner].T,":",color="#276a9b",label="最小误差模式")
            ax.set_aspect("equal",adjustable="datalim")
            ax.set(xlabel="x / m",ylabel="y / m",title=f"轨迹 {i+1}")
        fig.suptitle("机制夹具各轨迹的历史、目标与拟合后预测")
        axes.flat[0].legend(fontsize=7)
        save(fig,"十二条机制轨迹拟合结果")
    write_json(out/"图表来源与哈希.json",dict(sources=sources,files=names))


def run(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(status="started",fixture=True,project_training_exposure=0,completed_updates=0)
    start=time.perf_counter()
    cfg=yaml.safe_load((ROOT/"configs/runtime/n06.yaml").read_bytes())["training_budget"]
    try:
        torch.set_num_threads(4)
        torch.manual_seed(17)
        model=create().eval()
        info=check_mechanisms(model)
        for name,key in (("test_shapes","shapes"),("empty_inputs_report","empty"),("causality_audit","causality"),
                         ("permutation_equivariance","permutation"),("loss_unit_cases","loss"),("空间图与道路关系","graph")):
            write_json(out/(name+".json"),info[key])
        other,_,_=constant_velocity_batch()
        with torch.no_grad():
            row=model(other,return_diagnostics=True)
            state=other["state_mask"].clone();state[...,1]=False
            one=model({**other,"state_mask":state,"observed_mask":state},return_diagnostics=True)
        np.savez_compressed(out/"source_gate_cases.npz",dual_gates=row["gate_weight"].numpy(),
                            dual_valid=other["state_mask"].numpy(),vehicle_only_gates=one["gate_weight"].numpy(),one_valid=state.numpy())
        write_json(out/"来源门控断言.json",info["sources"])
        device=select_device("cuda:0",torch)
        with execution_lock(DATASET/"artifacts/节点资料/N17_检测器比较/.gpu_0.lock"):
            seed_everything(17,torch)
            env=inventory(torch,device)
            torch.cuda.set_per_process_memory_fraction(min(1.,cfg["max_gpu_allocator_mib"]*1024**2/env["total_bytes"]),device)
            write_json(out/"实测环境与结构.json",dict(environment=env,
                layers={k:str(m) for k,m in model.named_children()},parameters=sum(p.numel() for p in model.parameters()),
                source_sha256={name:sha256(ROOT/"src/occluactisafe/prediction"/name) for name in
                               ("rc_stgt.py","source_fusion.py","temporal.py","spatial.py","map_encoder.py","losses.py")},
                device_scope="机制断言CPU、十二条夹具优化CUDA",cases=12,dropout=0.,augmentation=False,
                optimizer="AdamW",lr=.001,weight_decay=.01,gradient_clip_norm=1.,max_updates=1800,
                stop="每10次更新后直接评测同12条夹具，minADE<0.1m后结束"))
            model=create().to(device)
            batch,truth,mask=constant_velocity_batch(b=12,n=1)
            batch={k:v.to(device) for k,v in batch.items()}
            truth,mask=truth.to(device),mask.to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            contract={"scope":"12 distinct CV mechanism fixtures only","historical_steps":20,"future_steps":40,
                      "modes":6,"normalization":"fixture metric coordinate values","seed":17,"dropout":0.}
            trace=StepLog(out/"smoke_train.csv")
            before=model.displacement[-1].weight.detach().clone()
            try:
                for step in range(1,1801):
                    enforce_budget(cfg,start,output_dir=out)
                    tick=time.perf_counter()
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    result=model(batch)
                    loss,metrics=scene_loss(result,truth,mask)
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step()
                    torch.cuda.synchronize(device)
                    trace.append(dict(global_step=step,epoch=step,batch_index=0,target_count=12,loss=loss.item(),
                        regression_loss=metrics["reg"],classification_loss=metrics["mode"],train_minADE_m=metrics["train_minADE"],
                        gradient_norm_before_clip=norm.item(),learning_rate=.001,step_seconds=time.perf_counter()-tick,
                        elapsed_seconds=time.perf_counter()-start,gpu_allocated_mib=torch.cuda.memory_allocated(device)/1024**2,
                        gpu_reserved_mib=torch.cuda.memory_reserved(device)/1024**2,host_working_set_mib=working_set_bytes()/1024**2,
                        batch_target_indices=json.dumps(list(range(12)))))
                    status["completed_updates"]=step
                    if step%10==0:
                        model.eval()
                        with torch.inference_mode():
                            measured=model(batch)
                            distances=(measured["pred"]-truth[:,:,None]).norm(dim=-1)
                            scores=distances.mean(-1).amin(-1)
                        if float(scores.mean())<.1:
                            break
                else:
                    raise RuntimeError("十二条匀速机制夹具未在预定上限内达到 minADE<0.1m")
            finally:
                trace.close()
            changed=not torch.equal(before,model.displacement[-1].weight)
            assert changed
            save_checkpoint(out/"best.pt",model,optimizer,contract,{"step":step})
            check=create().to(device).eval()
            opt=torch.optim.AdamW(check.parameters(),lr=.001)
            try:
                load_checkpoint(out/"best.pt",check,opt,{**contract,"normalization":"incompatible"})
            except ValueError:
                pass
            else:
                raise AssertionError("错误归一化契约应拒绝")
            progress=load_checkpoint(out/"best.pt",check,opt,contract)
            with torch.inference_mode():
                reloaded=check(batch)
            torch.testing.assert_close(measured["pred"],reloaded["pred"],rtol=0,atol=0)
            torch.testing.assert_close(measured["mode_logits"],reloaded["mode_logits"],rtol=0,atol=0)
            assert progress["step"]==step and opt.state
            write_json(out/"checkpoint_roundtrip.json",dict(pred_and_logits_exact=True,parameters_changed=changed,
                optimizer_states=len(opt.state),restored_step=step,incorrect_normalization_rejected=True,sha256=sha256(out/"best.pt")))
            np.savez_compressed(out/"匀速夹具与输出原值.npz",history=batch["features"][:,:,:,0,:2].cpu().numpy(),
                            truth=truth.cpu().numpy(),pred=measured["pred"].cpu().numpy(),weights=measured["weights"].cpu().numpy(),
                            per_target_minADE_m=scores.cpu().numpy())
            status.update(status="completed",minADE_m=float(scores.mean()),denominator=12,per_target_minADE_m=scores.flatten().tolist())
        charts(out)
    except BaseException as exc:
        status.update(status="failed",error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        status["elapsed_s"]=time.perf_counter()-start
        write_json(out/"机制拟合状态.json",status)
        write_json(out/"产物哈希.json",{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="产物哈希.json"})
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DATASET/"artifacts/节点资料/N21_可靠性时空图预测/04_开发与复核"/("n21_mechanism_"+uuid4().hex))
    run(p.parse_args().output)
