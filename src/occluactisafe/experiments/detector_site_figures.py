"""N17 四权重研究评分的原值表与分尺度可视化。"""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .detector_site_scoring import BANDS, PRIMARY, SCOPES, SEEDS
from .resolution_trial import require
from .run_store import read_json, sha256, write_json
from .visual_fonts import configure_plot_fonts


ARMS = ('official', *(f'seed_{s}' for s in SEEDS))
LABELS = ('官方基线', *(f'种子 {s}' for s in SEEDS))
CLASSES = dict(vehicle='车辆',pedestrian='行人',cyclist='骑行者')
TITLE = {'ALL':'全部目标','>32':'最长边大于32像素','>96':'最长边大于96像素'}
PHASE = {'dev':'同路口开发','confirm':'同路口独立片段确认'}
FOLDER = '分尺度比较图表'
INDEX = '图表来源与哈希.json'


def _table(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_sources(directory, arms, metric_directories=None):
    hashes, aps = {}, {}
    for name in ARMS:
        source=(metric_directories[name] if metric_directories is not None else directory/name)/'验证指标.json'
        if not source.is_file():
            continue
        raw=read_json(source)
        require(all(raw[k]==arms[name][k] for k in ('weight_sha256','data_index_sha256','config_sha256'))
                and raw['status']=='completed', '绘图源指标的权重或数据身份不符')
        hashes[name]=sha256(source)
        domain=raw['domains']['SPD']
        for cls in PRIMARY:
            aps[name,cls]=(domain.get('ap50_by_class',{}).get(cls),domain.get('ap50_95_by_class',{}).get(cls))
    return hashes,aps


def _rows(arms, aps):
    table, resources = [], []
    for name,label in zip(ARMS,LABELS):
        arm=arms[name]
        subsets=[('全路口','全部','双视角',arm['summary'])]
        subsets.extend(('路口',k,'双视角',v) for k,v in arm['by_site'].items())
        subsets.extend(('视角','全部',k,v) for k,v in arm['by_camera'].items())
        subsets.extend(('路口和视角',site,side,v) for site,parts in arm['by_site_camera'].items() for side,v in parts.items())
        for subset,site,side,section in subsets:
            for kind,key,names in [('研究范围','scopes',SCOPES),('互斥像素档','bands',BANDS)]:
                for scope in names:
                    for cls in PRIMARY:
                        values=section[key][scope][cls]
                        ap=aps.get((name,cls),(None,None)) if (subset,scope)==('全路口','ALL') else (None,None)
                        table.append(dict(权重=label,分层=subset,路口=site,视角=side,帧数=section['frames'],
                            用途=kind,原图最长边范围=scope,类别=CLASSES[cls],GT=values['gt'],预测数=values['pred'],
                            TP=values['tp'],FP=values['fp'],FN=values['fn'],精确率=values['precision'],
                            召回率=values['recall'],F1=values['f1'],AP50=ap[0],AP50至95=ap[1]))
        resources.append(dict(权重=label,SPD帧数=arm['sample_size']['SPD'],CARLA帧数=arm['sample_size']['CARLA'],
                              CARLA空帧数=arm['carla_negative_frames'],CARLA空帧误报数=arm['carla_negative_fp'],
                              CARLA每空帧误报=arm['carla_negative_fp']/arm['carla_negative_frames'],
                              SPD检测p95毫秒=arm['detector_p95_ms']['SPD'],CARLA检测p95毫秒=arm['detector_p95_ms']['CARLA']))
    return table,resources


def _draw(folder,phase,arms):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize
    import numpy as np
    configure_plot_fonts()
    baseline=arms['official']
    sizes=baseline['sample_size']
    cols=('precision','recall','f1')
    col_labels=('精确率','召回率','F1')
    cmap=plt.get_cmap('Blues').with_extremes(bad='#eceff1')
    with plt.rc_context({'svg.hashsalt':'n17-site-comparison-v1'}):
        for scope in SCOPES:
            fig,axes=plt.subplots(1,3,figsize=(12.4,4.7))
            fig.subplots_adjust(left=.105,right=.97,top=.72,bottom=.22,wspace=.18)
            for i,cls in enumerate(PRIMARY):
                numbers=[[arms[n]['summary']['scopes'][scope][cls][k] for k in cols] for n in ARMS]
                values=np.asarray(numbers,dtype=float)
                ax=axes[i]
                ax.imshow(values,cmap=cmap,norm=Normalize(0,1),aspect='auto')
                gt=baseline['summary']['scopes'][scope][cls]['gt']
                ax.set_title(f'{CLASSES[cls]}   GT {gt:,}',loc='left',fontsize=12,pad=10)
                ax.set_xticks(range(3),col_labels)
                ax.set_yticks(range(4),LABELS if i==0 else ['']*4)
                ax.tick_params(length=0,pad=6)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                for y,row in enumerate(numbers):
                    for x,val in enumerate(row):
                        text='NA' if val is None else f'{val:.1%}'
                        ax.text(x,y,text,ha='center',va='center',fontsize=10,
                                color='white' if val is not None and val>=.62 else '#192c38')
                        if x<2 and (val is None or val<.5):
                            ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,fill=False,linewidth=1.3,edgecolor='#a33c23'))
            fig.text(.065,.94,f'{PHASE[phase]} · {TITLE[scope]}',fontsize=19,fontweight='bold',va='top')
            fig.text(.065,.823,f"{baseline['model']}  |  SPD {sizes['SPD']:,} 帧、双视角  |  原始分数 ≥ 0.25，同类匹配 IoU ≥ 0.50",
                     fontsize=11,color='#3a5260')
            fig.text(.065,.105,'红框表示精确率或召回率不足 50% 或无分母。三类宏 F1 及行人 F1 另与官方权重比较。',
                     fontsize=10,color='#384c5a')
            fig.text(.065,.048,f"共同资源约束另表记录 CARLA {sizes['CARLA']} 帧（含 {baseline['carla_negative_frames']} 个空帧）与双域检测 p95。",fontsize=9,color='#485965')
            try:
                for ext in ('png','svg'):
                    opts={'metadata':{'Date':None}} if ext=='svg' else {}
                    fig.savefig(folder/(TITLE[scope]+'四权重比较.'+ext),dpi=240,**opts)
            finally:
                plt.close(fig)


def write_figures(directory, phase, arm_scores, *, metric_directories=None):
    """在指定阶段目录原子发布图表，返回相对该目录的全部文件 SHA-256。"""
    directory=Path(directory)
    require(phase in PHASE and set(arm_scores)==set(ARMS) and directory.is_dir(),'阶段或四权重输出不完整')
    baseline=arm_scores['official']
    require(baseline['seed'] is None and baseline['stage']=='pretrained','官方基线身份错误')
    for seed in SEEDS:
        arm=arm_scores[f'seed_{seed}']
        require(arm['seed']==seed and arm['stage']=='finetuned' and all(arm[k]==baseline[k]
                for k in ('model','sample_size','carla_negative_frames','config_sha256','data_index_sha256')),
                '绘图四权重架构或分母不一致')
    hashes,aps=_metric_sources(directory,arm_scores,metric_directories)
    source=dict(phase=phase,score_sha256=hashlib.sha256(json.dumps(arm_scores,sort_keys=True,
                ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')).hexdigest(),
                original_metrics_sha256=hashes,prediction_sha256={n:arm_scores[n]['predictions_sha256'] for n in ARMS},
                weights={n:arm_scores[n]['weight_sha256'] for n in ARMS},code_sha256=sha256(Path(__file__)),
                note='三个平行研究范围单独核验。TP、FN按原图GT框最长边分层，未匹配FP按预测框最长边分层。'
                     '三类AP仅引用实测的全尺度SPD原值，其他表格空值表示无分母或无该层实测AP。')
    target=directory/FOLDER
    names={'逐类逐路口指标原值.csv','双域延迟与空帧原值.csv',
           *(TITLE[s]+'四权重比较.'+ext for s in SCOPES for ext in ('png','svg'))}
    if not target.exists():
        with TemporaryDirectory(dir=directory,prefix='.n17-figures-') as temp:
            out=Path(temp)/'figures'
            out.mkdir()
            table,resources=_rows(arm_scores,aps)
            _table(out/'逐类逐路口指标原值.csv',table)
            _table(out/'双域延迟与空帧原值.csv',resources)
            _draw(out,phase,arm_scores)
            write_json(out/INDEX,dict(source=source,outputs={name:sha256(out/name) for name in sorted(names)}))
            try:
                out.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    index=read_json(target/INDEX)
    actual={name:sha256(target/name) for name in sorted(names)}
    require(index==dict(source=source,outputs=actual) and {p.name for p in target.iterdir()}==names|{INDEX},
            '已有图表来源、内容或文件集合改变')
    return {(Path(FOLDER)/name).as_posix():digest for name,digest in {**actual,INDEX:sha256(target/INDEX)}.items()}
