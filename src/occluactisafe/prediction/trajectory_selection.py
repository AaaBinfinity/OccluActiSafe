"""在终点监督候选中选择最接近同种子速度残差首选的一条轨迹。"""
import numpy as np


def select(ep, el, vp, vl):
    """输入全是历史决定的预测。精确同距按原候选 logit、再按原索引选择。"""
    if ep.ndim != 4 or ep.shape[1:] != (6,50,2) or ep.shape != vp.shape or el.shape != ep.shape[:2] or vl.shape != el.shape:
        raise ValueError("两模型必须同目标、六候选、五十步米制二维预测")
    if not all(np.isfinite(a).all() for a in (ep,el,vp,vl)):
        raise ValueError("预测或logit非有限")
    i = np.arange(len(ep))
    vt = vl.argmax(axis=1)
    delta = np.asarray(ep, dtype=np.float64) - np.asarray(vp[i,vt], dtype=np.float64)[:,None]
    distance = np.linalg.norm(delta, axis=-1).mean(axis=-1)
    eligible = distance == distance.min(axis=1, keepdims=True)
    chosen = np.argmax(np.where(eligible, el, -np.inf), axis=1)
    return dict(chosen=chosen, endpoint_top1=el.argmax(axis=1), velocity_top1=vt, distance_m=distance,
                selected_xy_m=ep[i,chosen])
