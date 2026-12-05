"""用封存的逐源离线身份复核两个独立 N09 回放臂的共同截止覆盖。"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ARMS = ('vehicle', 'joint')
SENSORS = {'vehicle': 'vehicle-side', 'roadside': 'infrastructure-side'}
DETAILS = '双臂逐物理目标覆盖明细.jsonl'
SUMMARY = '双臂物理目标覆盖汇总.json'


def _rows(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            yield json.loads(line)


def _references(path):
    owners = defaultdict(set)
    pairs = defaultdict(dict)
    pending = defaultdict(list)
    for row in _rows(path):
        seq, target = row['sequence_id'], row['target_id']
        vehicle, roadside = row['frame_id'], row['paired_roadside_frame']
        if not all(isinstance(v, str) and v for v in (seq, target, vehicle, roadside)):
            raise ValueError('共同参考缺少序列、物理目标或配对的两侧帧')
        pair = (seq, vehicle, roadside)
        if pair not in pairs:
            for sensor, frame in ((SENSORS['vehicle'], vehicle), (SENSORS['roadside'], roadside)):
                pending[f'spd_{sensor}_{seq}_{frame}'].append(pair)
        if target in pairs[pair]:
            raise ValueError(f'重复的物理目标配对帧：{pair} {target}')
        captures = tuple(float(row[side+'_capture_s']) for side in SENSORS)
        if not all(math.isfinite(t) for t in captures):
            raise ValueError('无效的参考采集时间')
        tracks = tuple(row[side+'_track_id'] for side in SENSORS)
        reasons = tuple(row.get(side+'_excluded_reason') for side in SENSORS)
        pairs[pair][target] = (captures,tracks,reasons)
        for side, capture in zip(SENSORS, captures):
            track = row[side+'_track_id']
            if track is not None:
                owners[(seq, side, track, capture)].add(target)
    return owners, pairs, pending


def _attributions(agents, owners, arm, episode, seq, cutoff):
    groups = defaultdict(list)
    stats = Counter()
    used_ids, used_keys = set(), set()
    for agent in agents:
        uid = agent['unified_id']
        if uid in used_ids or not agent['sources']:
            raise ValueError('同截止存在重复统一 ID 或无来源组')
        used_ids.add(uid)
        names, proven = set(), set()
        uncertain = False
        members = []
        for source in agent['sources']:
            key = tuple(source['key'])
            ep, side, session, sensor, local = key
            if (ep != episode or session != episode or sensor != SENSORS.get(side)
                    or arm == 'vehicle' and side != 'vehicle' or key in used_keys):
                raise ValueError(f'回放臂、来源命名空间或唯一性不符：{key}')
            used_keys.add(key)
            obs, last, available, state, age = (float(source[k]) for k in
                ('observation_time', 'last_seen_time', 'source_available_time', 'state_time', 'age_s'))
            if (not all(math.isfinite(t) for t in (obs,last,available,state,age))
                    or max(obs,last,available,state) > cutoff or available < obs or age < 0
                    or not math.isclose(age, cutoff-last, rel_tol=0, abs_tol=1e-6)):
                raise ValueError(f'来源观测时钟晚于截止、时效错误或无效：{key}')
            linked = owners.get((seq, side, local, obs), ())
            names.update(linked)
            if len(linked) == 1:
                proven.update(linked)
            else:
                uncertain = True
            members.append(dict(key=key, observation_time=obs, last_seen_time=last,
                source_available_time=available,state_time=state,age_s=age, physical_ids=sorted(linked)))
        if not names:
            stats['unattributed_agents'] += 1
        if len(proven) > 1:
            stats['wrong_merge_agents'] += 1
        if uncertain and names:
            stats['uncertain_agents'] += 1
        stats['agents'] += 1
        group = dict(unified_id=uid, wrong_merge=len(proven)>1, ambiguous=uncertain, sources=members)
        for target in names:
            groups[target].append(group)
    return groups, stats


def _classify(groups):
    wrong = any(g['wrong_merge'] for g in groups)
    ambiguous = any(g['ambiguous'] for g in groups)
    split = len(groups)>1
    if not groups:
        status = 'missed'
    elif wrong or ambiguous or split:
        status = 'identity_issue'
    else:
        status = 'correct'
    return dict(status=status, ambiguous=ambiguous, wrong_merge=wrong, split=split, candidates=groups)


def _track_summary(observations):
    totals = Counter()
    tracks = []
    for (seq,target), frames in sorted(observations.items()):
        frames.sort()
        correct = [(f, uid, cutoff) for f, status, uid, cutoff in frames if status == 'correct']
        linked = switches = comparable = breaks = issue_breaks = 0
        for (a, status_a, uid_a, _), (b, status_b, uid_b, _) in zip(frames, frames[1:]):
            if b == a:
                raise ValueError(f'同一物理目标车端帧重复：{seq} {target} {a}')
            if b != a+1:
                continue
            comparable += 1
            if status_a == status_b == 'correct':
                linked += int(uid_a==uid_b)
                switches += int(uid_a!=uid_b)
            if status_a == 'correct':
                breaks += int(status_b == 'missed')
                issue_breaks += int(status_b == 'identity_issue')
        continuous = len(frames)>1 and linked == len(frames)-1
        totals.update(linked_consecutive_frames=linked, comparable_consecutive_frames=comparable,
            identity_switches=switches, observed_to_missing_breaks=breaks, observed_to_identity_issue_breaks=issue_breaks,
            covered_tracks=int(bool(correct)), continuous_tracks=int(continuous))
        tracks.append(dict(sequence=seq, physical_target=target, reference_frames=len(frames), correct_frames=len(correct),
            first_correct_replay_cutoff_s=min((c for _,_,c in correct), default=None), actual_first_usable_s=None,
            comparable_consecutive_frames=comparable, linked_consecutive_frames=linked, identity_switches=switches,
            observed_to_missing_breaks=breaks, continuous=continuous))
    return dict(totals), tracks


def score_coverage(online: Path, references: Path, out: Path) -> dict:
    """首次同时收到两侧指定帧的截止；真值只用于已经封存的回放评分。"""
    owners, pairs, pending = _references(references)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {arm:Counter() for arm in ARMS}
    agent_counts = {arm:Counter() for arm in ARMS}
    history = {arm:defaultdict(list) for arm in ARMS}
    paired = Counter({key:0 for key in ('both_correct','vehicle_only','joint_only','both_missed','with_identity_issue','neither_correct')})
    arrived, scored = set(), set()
    last_cutoff, episodes = {}, {}
    expected_frames = sum(len(targets) for targets in pairs.values())
    with (out/DETAILS).open('x', encoding='utf-8') as detail:
        for snap in _rows(online):
            seq, ep, cutoff = snap['sequence'], snap['episode'], float(snap['cutoff_s'])
            if (not math.isfinite(cutoff) or cutoff <= last_cutoff.get(seq,-math.inf)
                    or episodes.setdefault(seq,ep) != ep):
                raise ValueError('同序列截止时刻未单调递增或来源 episode 改变')
            last_cutoff[seq] = cutoff
            changed = set()
            for frame in snap['frame_keys']:
                if frame in arrived or not any(frame.startswith(f'spd_{sensor}_{seq}_') for sensor in SENSORS.values()):
                    raise ValueError(f'到达帧键不属于本序列或重复：{frame}')
                arrived.add(frame)
                changed.update(pending.get(frame,()))
            eligible = []
            for pair in sorted(changed-scored):
                _, vehicle, roadside = pair
                if (f'spd_vehicle-side_{seq}_{vehicle}' in arrived
                        and f'spd_infrastructure-side_{seq}_{roadside}' in arrived):
                    eligible.append(pair)
            if not eligible:
                continue
            groups = {}
            for arm in ARMS:
                groups[arm], stats = _attributions(snap['arms'][arm]['agents'],owners,arm,ep,seq,cutoff)
                agent_counts[arm].update(stats)
                agent_counts[arm]['scored_cutoffs'] += 1
            for pair in eligible:
                scored.add(pair)
                _, vehicle, roadside = pair
                for target, (captures,tracks,reasons) in pairs[pair].items():
                    if max(captures)>cutoff:
                        raise ValueError('在双侧参考帧采集前评分')
                    arms = {}
                    for arm in ARMS:
                        row = arms[arm] = _classify(groups[arm].get(target,[]))
                        status = row['status']
                        uid = row['candidates'][0]['unified_id'] if status=='correct' else None
                        history[arm][(seq,target)].append((int(vehicle), status, uid, cutoff))
                        counter = counts[arm]
                        counter['reference_frames'] += 1
                        counter[status+'_frames'] += 1
                        for field in ('ambiguous','wrong_merge','split'):
                            counter[field+'_frames'] += int(row[field])
                    vc,jc=(arms[a]['status']=='correct' for a in ARMS)
                    paired[{(True,True):'both_correct',(True,False):'vehicle_only',
                            (False,True):'joint_only',(False,False):'neither_correct'}[vc,jc]]+=1
                    paired['both_missed'] += int(all(a['status']=='missed' for a in arms.values()))
                    paired['with_identity_issue'] += int(any(a['status']=='identity_issue' for a in arms.values()))
                    detail.write(json.dumps(dict(sequence=seq,episode=ep,target_id=target,frame_id=vehicle,
                        paired_roadside_frame=roadside,vehicle_capture_s=captures[0],roadside_capture_s=captures[1],
                        reference_track_ids=dict(zip(SENSORS,tracks)), reference_exclusions=dict(zip(SENSORS,reasons)),
                        cutoff_s=cutoff,actual_lead_s=None,arms=arms),ensure_ascii=False,separators=(',',':'))+'\n')
    if len(scored)!=len(pairs) or not expected_frames:
        raise ValueError(f'双侧共同截止缺失或共同参考为空：{len(scored)}/{len(pairs)}')
    result = dict(reference_frames=expected_frames, physical_targets=len(history['vehicle']), arms={}, paired=dict(paired),
                  actual_lead_s=None, clock_basis='source_processing_replay_not_verified_vehicle_receiver_time',
                  continuity='相同序列同一物理目标，数值连续的车端采集帧。连续轨迹要求至少两帧、全程同一正确统一ID且无参考帧缺口。')
    track_results = {}
    for arm, counter in counts.items():
        for k in ('correct','missed','identity_issue','ambiguous','wrong_merge','split'):
            counter[k+'_frames'] += 0
        continuity, track_results[arm] = _track_summary(history[arm])
        for key in ('agents','unattributed_agents','uncertain_agents','wrong_merge_agents','scored_cutoffs'):
            agent_counts[arm][key] += 0
        result['arms'][arm] = dict(counter,**continuity,coverage=counter['correct_frames']/expected_frames,
                                   source_group_audit=dict(agent_counts[arm]))
    first, deltas = [], []
    for v,j in zip(track_results['vehicle'],track_results['joint'],strict=True):
        identity = (v['sequence'], v['physical_target'])
        if identity != (j['sequence'],j['physical_target']):
            raise ValueError('双臂物理目标跟踪分母不一致')
        tv,tj = v['first_correct_replay_cutoff_s'],j['first_correct_replay_cutoff_s']
        delta = None if tv is None or tj is None else tv-tj
        if delta is not None:
            deltas.append(delta)
        first.append(dict(sequence=identity[0],target_id=identity[1],vehicle_first_correct_replay_s=tv,
            joint_first_correct_replay_s=tj,vehicle_minus_joint_replay_s=delta,actual_lead_s=None))
    track_results['paired_first_on_replay_clock'] = first
    result['paired_first_on_replay_clock'] = dict(both_correct_tracks=len(deltas),
        median_vehicle_minus_joint_s=median(deltas) if deltas else None,field_lead_s=None)
    (out/'双臂逐物理轨迹连续性.json').write_text(json.dumps(track_results,ensure_ascii=False,indent=2)+'\n','utf8')
    (out/SUMMARY).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf8')
    return result
