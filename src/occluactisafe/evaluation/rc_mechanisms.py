"""N21 的模型机制夹具，和正式 TFD 训练数据及监督分开。"""
import torch
from occluactisafe.common.coordinates import Pose2D
from occluactisafe.data.windows import build_causal_window, input_hash
from occluactisafe.prediction.rc_stgt import scene_loss


def constant_velocity_batch(b=2,n=3,t=20,f=40):
    tau=(torch.arange(t)-t+1)*.1
    index=torch.arange(b*n).reshape(b,n).float()
    heading=(index*.61)-1.2
    speed=1.5+index*.31
    velocity=torch.stack((speed*heading.cos(),speed*heading.sin()),-1)
    anchor=torch.stack((index*1.1,index.remainder(3)*3.),-1)
    x=torch.zeros(b,n,t,2,12)
    x[...,0:2]=(anchor[:,:,None,:]+tau[None,None,:,None]*velocity[:,:,None,:])[:,:,:,None,:]
    x[...,2:4]=velocity[:,:,None,None,:]
    x[...,6]=heading.sin()[:,:,None,None]
    x[...,7]=heading.cos()[:,:,None,None]
    x[...,9]=.9; x[...,10:]=.25
    observation=torch.ones(b,n,t,2,dtype=torch.bool)
    agent=torch.ones(b,n,dtype=torch.bool)
    if n>=3:
        agent[:,-1]=False
    observation &= agent[:,:,None,None]
    lane=torch.zeros(b,2,2,12)
    lane[:,0,:,0]=torch.tensor([0.,1.]); lane[:,1,:,1]=torch.tensor([0.,1.])
    relation=torch.zeros(b,n,n,dtype=torch.bool)
    batch=dict(features=x,feature_mask=observation[...,None].expand_as(x).clone(),
        state_mask=observation.clone(),observed_mask=observation.clone(),sample_dt=torch.full_like(x[...,0],.1),
        age_sec=torch.zeros_like(x[...,0]),history_times=tau.expand(b,-1).clone(),agent_mask=agent,
        anchor_position=anchor,anchor_velocity=velocity,anchor_heading=heading,anchor_age=torch.zeros(b,n),
        anchor_velocity_known=agent.clone(),anchor_heading_known=agent.clone(),anchor_age_known=agent.clone(),
        categories=torch.zeros(b,n,dtype=torch.long),size_m=torch.ones(b,n,2),
        size_mask=agent[...,None].expand(b,n,2).clone(),same_lane=relation.clone(),conflict=relation.clone(),
        same_lane_known=relation.clone(),conflict_known=relation.clone(),lane_vectors=lane,
        lane_mask=torch.ones(b,2,2,dtype=torch.bool))
    truth=anchor[:,:,None,:]+velocity[:,:,None,:]*(torch.arange(1,f+1)*.1)[None,None,:,None]
    mask=agent[...,None].expand(b,n,f).clone()
    return batch,truth,mask


def check_mechanisms(model):
    model.eval()
    batch,truth,mask=constant_velocity_batch()
    def replace(**changes):
        return model({**batch,**changes},return_diagnostics=True)
    with torch.inference_mode():
        a=replace()
        assert a["pred"].shape==(2,3,6,40,2) and a["mode_logits"].shape==(2,3,6)
        for v in a.values():
            assert torch.isfinite(v).all()
        torch.testing.assert_close(a["weights"].sum(-1),batch["agent_mask"].float())
        assert a["gate_weight"].shape==(2,3,20,2) and not a["pred"][:,-1].any()
        st=batch["state_mask"].clone(); st[:,:,:,1]=False
        ft=batch["feature_mask"].clone(); ft[:,:,:,1,:]=False
        x=batch["features"].clone()
        clean=replace(state_mask=st,observed_mask=st,feature_mask=ft,features=x)
        x[:,:,:,1,:]=1e6
        polluted=replace(state_mask=st,observed_mask=st,feature_mask=ft,features=x)
        torch.testing.assert_close(clean["pred"],polluted["pred"],rtol=0,atol=0)
        torch.testing.assert_close(clean["mode_logits"],polluted["mode_logits"],rtol=0,atol=0)
        assert not clean["gate_weight"][...,1].any()
        assert clean["gate_weight"][...,0][st[...,0]].eq(1).all()
        st.zero_(); st[1,0,0,0]=True
        empty=replace(state_mask=st,observed_mask=st,feature_mask=st[...,None].expand_as(x),
                      lane_mask=torch.zeros_like(batch["lane_mask"]),lane_vectors=torch.full_like(batch["lane_vectors"],float("nan")))
        assert empty["prediction_valid"].tolist()==[[False]*3,[True,False,False]]
        assert torch.isfinite(empty["pred"]).all() and not empty["gate_weight"][~st].any()
        late=replace(Y_future=truth*1e8)
        for key in ("gate_weight","pred","adjacency","mode_logits","lane_valid"):
            torch.testing.assert_close(a[key],late[key],atol=0,rtol=0)
        perm=torch.tensor([2,0,1])
        reordered={}
        for key,v in batch.items():
            if key in {"conflict","conflict_known","same_lane","same_lane_known"}:
                reordered[key]=v[:,perm][:,:,perm]
            elif key not in {"lane_vectors","lane_mask","history_times"}:
                reordered[key]=v[:,perm]
        after=replace(**reordered)
        for key in ("pred","mode_logits"):
            torch.testing.assert_close(a[key],after[key][:,perm.argsort()],atol=5e-5,rtol=1e-5)
        coord=batch["anchor_position"].clone();coord[:,1,0]+=100
        conflict=batch["conflict"].clone();conflict[:,0,1]=True
        unknown=replace(anchor_position=coord,conflict=conflict)
        known=replace(anchor_position=coord,conflict=conflict,conflict_known=conflict)
        assert not unknown["adjacency"][:,0,1].any() and known["adjacency"][:,0,1].all()
        aged=batch["age_sec"].clone(); aged[...,1]=1.
        older=replace(age_sec=aged)
        assert (older["gate_weight"][:,:2,:,1]<a["gate_weight"][:,:2,:,1]).all()
    row=dict(clock_domain="n21_fixture",observation_time=0.,source_available_time=0.,arrival_time=0.,usable_time=0.,
             track_id="seen",x=2.,y=3.,source_row=1)
    late_record={**row,"track_id":"late","arrival_time":.1,"usable_time":.1}
    def window(rows):
        return build_causal_window(rows,0.,Pose2D(0.,0.,0.),clock_domain="n21_fixture",history_steps=20)
    previous,following=window([row]),window([row,late_record])
    assert input_hash(previous)==input_hash(following) and "late" not in following["track_ids"]
    # 在 F=40 的 6 条模式中，第2号索引与有效标签完全一致。
    samples=truth[:,:,None].expand(-1,-1,6,-1,-1).clone()+10
    samples[:,:,2]=truth
    logits=torch.full((2,3,6),-20.);logits[:,:,2]=20
    prepared=dict(pred=samples,mode_logits=logits,prediction_valid=batch["agent_mask"])
    mask=mask.clone();mask[1,0]=False;mask[:,:,13:]=False
    loss,info=scene_loss(prepared,truth,mask)
    assert set(i for i,v in zip(info["winner"],(mask.any(-1)&batch["agent_mask"]).flatten()) if v)=={2}
    assert info["reg"]==0 and info["mode"]<1e-6
    for value in (float("nan"),9999.):
        changed=torch.where(mask[...,None],truth,value)
        torch.testing.assert_close(loss,scene_loss(prepared,changed,mask)[0])
    nothing,denominator=scene_loss(prepared,truth,torch.zeros_like(mask))
    assert nothing is None and denominator["valid_targets"]==0
    try:
        invalid=truth.clone();invalid[0,0,0]=float("nan");scene_loss(prepared,invalid,mask)
    except ValueError:
        pass
    else:
        raise AssertionError("有效未来 NaN 应拒绝")
    return dict(shapes={"pred":list(a["pred"].shape),"logits":list(a["mode_logits"].shape),
                        "mode_sum":a["weights"].sum(-1).tolist()},
        empty={"usable":empty["prediction_valid"].tolist(),"finite":True,"zero_gates_without_state":True},
        sources={"vehicle_only_holds_exact":True,"roadside_masked_fill":1000000.,"known_age_penalty":True},
        causality={"future_label_isolated":True,"late_identity_ignored":True,"input_sha256":input_hash(previous)},
        permutation={"order":perm.tolist(),"atol":5e-5,"rtol":1e-5,
                     "max_difference_m":float((a["pred"]-after["pred"][:,perm.argsort()]).abs().max())},
        graph={"unknown_conflict_masked":True,"confirmed_far_conflict_retained":True},
        loss={"winner":2,"reg":info["reg"],"mode":info["mode"],"valid_targets":info["valid_targets"],
              "masked_invariance":True,"empty_skipped":True,"valid_nan_rejected":True})
