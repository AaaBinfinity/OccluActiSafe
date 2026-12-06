"""SPD 两臂预测的事后身份对齐、同目标未来和覆盖率。"""
from collections import Counter,defaultdict
import numpy as np

from occluactisafe.prediction.spd_window import SLOTS,STEP,nearest


def future(points,anchor):
    selected=[]
    times=sorted(t for t in points if t>anchor)
    for i in range(1,SLOTS+1):
        t=nearest(times,anchor+STEP*i)
        if t is None:
            return None,"incomplete_50_future"
        if len(points[t])!=1:
            return None,"ambiguous_future_identity"
        selected.append(points[t][0])
    return selected,None


def coverage(rows):
    groups=defaultdict(Counter)
    for r in rows:
        for key in (r["role"],r["role"]+"/"+r["side"]):
            counts=groups[key]
            counts["all_anchor_targets"]+=1
            for k in ("pixel_matched","metric_at_anchor","rgb_history","reference_history","future"):
                counts[k]+=int(r[k] is not None and r[k] is not False)
            counts["both_arms_histories"]+=int(r["rgb_history"] is not None and r["reference_history"] is not None)
            for key2 in ("rgb","reference"):
                counts[key2+"_scored"]+=int(r[key2+"_history"] is not None and r["future"] is not None)
            counts["common_scored"]+=int(all(r[k] is not None for k in ("rgb_history","reference_history","future")))
            for reason in r["reasons"]:
                counts["rejection/"+reason]+=1
    return dict(groups)


def scores(xy,logits,truth):
    errors=np.linalg.norm(xy-np.asarray(truth)[None],axis=-1)
    end=errors[:,-1];ade=errors.mean(axis=-1)
    top=int(np.argmax(logits))
    return dict(ADE_m=float(ade[top]),FDE_m=float(end[top]),minADE_m=float(ade.min()),
                minFDE_m=float(end.min()),miss=bool(end.min()>2.))
