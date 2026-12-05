"""用已核验的 N17 验证记录绘制论文用比较图，不加载模型。"""
from itertools import accumulate
from math import ceil, floor
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .detector_comparison_data import MODELS, SEEDS

SEED_STYLE = {17: ('#126F88', 'o'), 29: ('#B65B13', 's'), 43: ('#7057A3', '^')}
INK, SECONDARY, RULE = '#172D3A', '#435967', '#D7E0E2'
TEAL, PURPLE = '#08766F', '#715099'
HEAT = LinearSegmentedColormap.from_list(
    'native_score', ['#F2F6F6', '#CFE5E2', '#90C6BF', '#458F8B', '#155955', '#0A3635'])
GROUPS = (
    ('YOLO26n', SEEDS, 'YOLO26n   ·   长程 B32'),
    ('YOLOv8n', SEEDS, 'YOLOv8n   ·   长程 B32'),
    ('YOLO11n', SEEDS, 'YOLO11n   ·   长程 B32'),
    ('YOLO26x', (17, 29), 'YOLO26x   ·   长程 B1'),
    ('YOLO26x', (43,), 'YOLO26x   ·   五轮 B1'),
    ('YOLOv8x', SEEDS, 'YOLOv8x   ·   五轮 B4'),
    ('YOLO11x', SEEDS, 'YOLO11x   ·   五轮 B4'),
)
LONG_NOTE = 'B 表示训练批量。长程组最多 300 轮、至少 15 轮、耐心 10 轮；五轮组固定训练 5 轮。'


def cjk_family():
    for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'SimHei'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError('需要微软雅黑、思源黑体等中文字体来绘制 N17 对比图')


def page(title, subtitle, note, *, height=6.4):
    fig = Figure(figsize=(12.4, height), facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.06, .953, title, fontsize=23, weight='bold', color=INK, va='top')
    fig.text(.061, .875, subtitle, fontsize=11, color=SECONDARY, va='top')
    fig.text(.06, .039, note, fontsize=9, color=SECONDARY, va='bottom', linespacing=1.5)
    return fig


def axis_style(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(RULE)
    ax.tick_params(length=0, pad=6, labelcolor=SECONDARY)
    ax.grid(axis=grid, color=RULE, linewidth=.7, alpha=.85)
    ax.set_axisbelow(True)


def heat_panel(ax, cells, rows, columns, title, *, colormap=HEAT):
    norm = Normalize(0, 100)
    ax.imshow(np.ma.masked_invalid(cells), cmap=colormap, norm=norm, aspect='auto',
              interpolation='nearest')
    ax.set_facecolor('#F0F0ED')
    ax.set_title(title, fontsize=14.5, color=INK, weight='bold', loc='left', pad=15)
    ax.set_xticks(range(len(columns)), columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=7, colors=SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    for i, row in enumerate(cells):
        for j, score in enumerate(row):
            label = '—' if np.isnan(score) else f'{score:.2f}'
            color = SECONDARY
            if np.isfinite(score):
                rgb = np.array(colormap(norm(score))[:3])
                linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                luminance = linear @ [0.2126, 0.7152, 0.0722]
                contrast_black = (luminance + .05) / .05
                contrast_white = 1.05 / (luminance + .05)
                color = 'black' if contrast_black >= contrast_white else 'white'
            ax.text(j, i, label, ha='center', va='center', fontsize=12.5, color=color)


def heat_pair(fig, matrices, columns, titles, labels, *, top=.719):
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.239, right=.948, top=top, bottom=.16, wspace=.20)
    heat_panel(axes[0], matrices[0], labels, columns, titles[0])
    heat_panel(axes[1], matrices[1], [''] * len(labels), columns, titles[1])
    for ax in axes:
        for boundary in (2.5, 3.5, 4.5):
            ax.axhline(boundary, color='white', linewidth=5)


def overview(data):
    lookup = {(r['model'], r['seed']): r for r in data['runs']}
    matrices = []
    for field in ('best_map50', 'best_map50_95'):
        matrices.append(np.array([
            [100 * lookup[model, seed][field] if seed in seeds else np.nan for seed in SEEDS]
            for model, seeds, _ in GROUPS]))
    fig = page('十八次训练的验证精度',
               '每格对应一份最佳权重（best.pt）在相同 3,185 帧上的原生复验，指标以百分数表示。',
               LONG_NOTE + '\n横线分隔不同实验条件。“—”表示该配方没有安排这个 seed。')
    heat_pair(fig, matrices, [f'seed {s}' for s in SEEDS], ['mAP50（%）', 'mAP50–95（%）'],
              [label for _, _, label in GROUPS])
    return fig


def seed_handles():
    return [Line2D([], [], marker=marker, color=color, linestyle='none', markersize=7,
                   label=f'seed {seed}') for seed, (color, marker) in SEED_STYLE.items()]


def seed_comparison(data):
    lookup = {(r['model'], r['seed']): r['best_map50_95'] * 100 for r in data['runs']}
    fig = page('相同配方下，三个 seed 的结果相差多少？',
               '每个点代表一份最佳权重的复验。灰线连接该型号的最低值和最高值，黑色菱形标记三次的算术均值。',
               '每个型号有 3 个 seed；两幅图的横轴按各组实测范围分别标度。YOLO26x 的训练预算和批量单独见总览图。')
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.145, right=.960, top=.72, bottom=.236, wspace=.45)
    panels = [(MODELS[:3], 'n 档  ·  长程，batch 32'), (MODELS[4:], 'x 档  ·  五轮，batch 4')]
    for ax, (models, title) in zip(axes, panels):
        axis_style(ax, 'x')
        ax.set_title(title, loc='left', fontsize=14, weight='bold', pad=14)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models)-.49, -.52)
        scores = [lookup[m, s] for m in models for s in SEEDS]
        ax.set_xlim(floor((min(scores) - .15) * 2) / 2,
                    ceil((max(scores) + .17) * 2) / 2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xlabel('最佳权重复验 mAP50–95（%）', labelpad=11)
        for y, model in enumerate(models):
            vals = [lookup[model, s] for s in SEEDS]
            ax.hlines(y, min(vals), max(vals), color='#9CAAAF', linewidth=2)
            for seed, val, dy in zip(SEEDS, vals, (-.145, 0, .145)):
                color, marker = SEED_STYLE[seed]
                ax.scatter(val, y+dy, marker=marker, color=color, s=61,
                           edgecolor='white', linewidth=.8, zorder=4)
            ax.scatter(mean(vals), y, color=INK, marker='D', s=50,
                       edgecolor='white', linewidth=1, zorder=5)
    fig.legend(handles=seed_handles()+[Line2D([], [], marker='D', linestyle='none', color=INK, label='均值')],
               loc='lower left', bbox_to_anchor=(.052, .090), ncol=4, frameon=False, handletextpad=.25)
    return fig


def trajectories(data):
    fig = page('验证精度随训练时间的变化',
               '每个点是一轮完整验证的 mAP50–95；点之间按实测时间连接。大空心圈标出训练记录选中的最佳轮。',
               '横轴是完整轮次的累计墙钟时间（小时），含训练、逐轮验证和保存。各面板横轴按实际用时范围分别标度。\n'
               'YOLO26x 的 seed 43 只跑五轮；seed 29 的停机和未完整轮次另计。纵轴在同一尺寸的三个面板内共用。', height=8.2)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.075, right=.965, top=.768, bottom=.17, wspace=.28, hspace=.53)
    budgets = ['长程 · B32'] * 3 + ['长程＋五轮 · B1', '五轮 · B4', '五轮 · B4']
    run_lookup = {(r['model'], r['seed']): r for r in data['runs']}
    for i, (ax, model, budget) in enumerate(zip(axes.flat, MODELS, budgets)):
        axis_style(ax)
        ax.set_title(f'{model}   |   {budget}', loc='left', fontsize=12, weight='bold', pad=7)
        limits = [100*r['map50_95'] for r in data['epochs'] if r['model'][-1] == model[-1]]
        ax.set_ylim(5*floor((min(limits)-.8)/5), 5*ceil((max(limits)+.8)/5))
        for seed in SEEDS:
            rows = sorted((r for r in data['epochs'] if r['model']==model and r['seed']==seed),
                          key=lambda r: r['epoch'])
            times = list(accumulate(r['seconds']/3600 for r in rows))
            values = [r['map50_95'] * 100 for r in rows]
            color, marker = SEED_STYLE[seed]
            ax.plot(times, values, color=color, marker=marker, markersize=3.7, linewidth=1.5, alpha=.95)
            best = run_lookup[model, seed]['selected_epoch'] - 1
            ax.scatter(times[best], values[best], s=93, edgecolor=color, facecolor='none', linewidth=1.35)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if i % 3 == 0:
            ax.set_ylabel('mAP50–95（%）')
        if i >= 3:
            ax.set_xlabel('累计时间（小时）')
    fig.legend(handles=seed_handles(), loc='upper right', bbox_to_anchor=(.97,.837),
               ncol=3, frameon=False, handletextpad=.25)
    return fig


def time_to_best(data):
    fig = page('多久达到最佳轮，又训练了多久？',
               '深色表示从开训到入选轮的累计时间，浅色表示此后至末轮的时间。条末数字为完整轮耗时合计（小时）。',
               '两面板横轴刻度不同。耗时含逐轮验证与保存；YOLO26x/29 未计停机及中断尾部。\n'
               'n 档 YOLOv8n/17 使用升级后的 32 GB 系统内存，其余八项使用 16 GB。', height=7.1)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.187, right=.948, top=.736, bottom=.205, wspace=.45)
    for ax, models, title in zip(axes, (MODELS[:3], MODELS[3:]), ('n 档   ·   每项 15–21 轮', 'x 档   ·   每项 5 或 15 轮')):
        axis_style(ax, 'x')
        labels = []
        sub = sorted((r for r in data['runs'] if r['model'] in models), key=lambda r:(models.index(r['model']),r['seed']))
        xmax = max(r['total_seconds'] for r in sub)/3600
        for i, row in enumerate(sub):
            seq = sorted((e for e in data['epochs'] if e['run_id']==row['run_id']), key=lambda e:e['epoch'])
            best_time = sum(e['seconds'] for e in seq if e['epoch']<=row['selected_epoch'])/3600
            total = row['total_seconds']/3600
            ax.barh(i, best_time, height=.58, color=TEAL, zorder=2)
            ax.barh(i, max(0,total-best_time), left=best_time, height=.58, color='#BFD6D3', zorder=2)
            ax.text(total+.02*xmax, i, f'{total:.2f}', va='center', color=INK, fontsize=9.5)
            labels.append(f"{row['model']} / {row['seed']}")
        ax.set_yticks(range(len(sub)), labels)
        ax.set_ylim(len(sub)-.45, -.7)
        ax.set_xlim(0, xmax*1.17)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(title, loc='left', pad=12, fontsize=13.5, weight='bold')
        ax.set_xlabel('累计训练用时（小时）', labelpad=6)
        for boundary in (2.5, 5.5):
            ax.axhline(boundary, color=RULE, linewidth=.75)
    fig.legend(handles=[Patch(color=TEAL,label='截至最佳轮'),Patch(color='#BFD6D3',label='最佳轮之后')],
               loc='lower left',bbox_to_anchor=(.052,.10), frameon=False, ncol=2)
    return fig


def classes_chart(data):
    labels = [f"{label}  ({len(seeds)})" for _, seeds, label in GROUPS]
    names = ('vehicle', 'pedestrian', 'cyclist')
    matrices = []
    for field in ('ap50_95','recall'):
        matrices.append(np.array([[100 * mean(r[field] for r in data['classes']
                           if r['model']==model and r['seed'] in seeds and r['class_name']==name)
                           for name in names] for model,seeds,_ in GROUPS]))
    fig = page('车辆、行人和骑行者的识别差异',
               '括号内为同配方的 seed 数。每格为该组最佳权重分类指标的算术均值（%），每个 seed 等权。',
               '验证集 GT：车辆 20,079 个，行人 1,427 个，骑行者 6,091 个。\n'
               '召回率按各权重原生平均 F1 选点（IoU 0.50）；项目固定阈值的分域准入需另行评测。')
    heat_pair(fig, matrices, ['车辆','行人','骑行者'], ['分类 AP50–95（%）','原生召回率（%）'], labels)
    return fig


def speed_quality(data):
    fig = page('五轮大模型的精度与训练耗时',
               '相同的 batch 4、960 像素与五轮预算；每幅图配对同一个 seed。横轴为五轮的平均耗时，纵轴为最佳权重复验 mAP50–95。',
               '每轮含 17,003 张训练图、3,185 帧原生验证及保存。三个面板共用坐标轴范围；两端连线对应同一个 seed。')
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.961, top=.715, bottom=.25, wspace=.14)
    subset = [r for r in data['runs'] if r['model'] in MODELS[4:]]
    x = [r['epoch_seconds_mean']/60 for r in subset]
    y = [r['best_map50_95']*100 for r in subset]
    for ax, seed in zip(axes, SEEDS):
        axis_style(ax, 'both')
        ax.set_title(f'seed {seed}', fontsize=14, weight='bold', pad=12)
        rows = sorted((r for r in subset if r['seed']==seed),key=lambda r:r['model'])
        xs = [r['epoch_seconds_mean']/60 for r in rows]
        ys = [r['best_map50_95']*100 for r in rows]
        ax.plot(xs, ys, color='#9BAAAF', linewidth=1.4)
        for r, xi, yi in zip(rows,xs,ys):
            is_v8 = r['model']=='YOLOv8x'
            ax.scatter(xi, yi, s=86, marker='o' if is_v8 else 's', color=TEAL if is_v8 else PURPLE, zorder=3)
            ax.annotate(f'{yi:.2f}%', (xi,yi),xytext=(0,9 if is_v8 else -18),
                        textcoords='offset points',ha='center',fontsize=10,color=INK)
        ax.set_xlim(floor(min(x))-.35, ceil(max(x))+.4)
        ax.set_ylim(floor(min(y)*2)/2-.20, ceil(max(y)*2)/2+.22)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[0].set_ylabel('mAP50–95（%）')
    axes[1].set_xlabel('每轮平均耗时（分钟）', labelpad=9)
    handles = [Line2D([],[],marker=m,linestyle='none',color=c,markersize=8,label=n)
               for n,m,c in [('YOLOv8x','o',TEAL),('YOLO11x','s',PURPLE)]]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.055,.102),ncol=2,frameon=False)
    return fig


def render_figures(data, output):
    """生成六张各自独立的 PNG/SVG 对，返回中文图名及其依赖的原值表。"""
    charts = {
        '十八项训练验证精度总览': (overview, ['runs']),
        '同配方模型与随机种子波动': (seed_comparison, ['runs']),
        '逐轮验证精度与累计训练用时': (trajectories, ['runs','epochs']),
        '达到最佳轮与训练结束的用时': (time_to_best, ['runs','epochs']),
        '车辆行人与骑行者检测对比': (classes_chart, ['classes']),
        '五轮大模型的精度与耗时': (speed_quality, ['runs']),
    }
    settings = {'font.family':cjk_family(), 'font.size':10, 'text.color':INK, 'axes.labelcolor':INK,
                'axes.unicode_minus':False, 'svg.fonttype':'none', 'svg.hashsalt':'N17-model-comparison',
                'figure.facecolor':'white', 'savefig.facecolor':'white'}
    with mpl.rc_context(settings):
        for name,(draw,_) in charts.items():
            fig = draw(data)
            fig.savefig(output / (name+'.png'), dpi=300, metadata={'Title':name})
            fig.savefig(output / (name+'.svg'), metadata={'Title':name, 'Date':None})
            fig.clear()
    return {name: sources for name,(_,sources) in charts.items()}
