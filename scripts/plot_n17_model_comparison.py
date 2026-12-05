"""在 IDE 直接运行即可导出 N17 的六组比较图。命令行可指定节点、输出或只读核验。"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from occluactisafe.experiments import detector_comparison_data
from occluactisafe.experiments.run_store import sha256


SUMMARY = Path('03_验收证据/n17_x_five_20261204/十八项训练汇总/十八项训练汇总.json')
RUNS = '02_运行产物'
OUTPUT_NAME = 'n17_model_figures_20261205'
TABLES = {'runs': '十八项训练与最佳权重复验.csv', 'epochs': '逐轮验证与用时.csv',
          'classes': '最佳权重分类复验.csv'}
FIGURE_NOTES = {
    '十八项训练验证精度总览': '逐 seed 对照 best.pt 复验的 mAP50 和 mAP50–95。',
    '同配方模型与随机种子波动': '分组展示三族 n 和五轮 batch 4 两族 x 的三个 seed 原值、范围与算术均值。',
    '逐轮验证精度与累计训练用时': '按型号绘制各 seed 随累计完整轮用时变化的训练中 mAP50–95，标出入选的权重轮次。',
    '达到最佳轮与训练结束的用时': '展示每项训练从开始到入选轮、再到停止轮经过的完整轮累计小时数。',
    '车辆行人与骑行者检测对比': '按型号和训练预算分七组，比较 best.pt 复验的各类 AP50–95 和原生召回率，组内各 seed 等权。',
    '五轮大模型的精度与耗时': '仅配对相同 seed、batch 4 的 YOLOv8x 与 YOLO11x，比较平均每轮分钟数与复验 mAP50–95。'}
GUIDE = '图表说明.md'
MANIFEST = '产物清单.json'
SOURCE_FILES = ('scripts/plot_n17_model_comparison.py',
                'src/occluactisafe/experiments/detector_comparison_data.py',
                'src/occluactisafe/experiments/detector_comparison_figures.py')


def portable_tables(data, node):
    """CSV 的来源地址相对节点根保存，移动硬盘更换盘符后可沿目录和哈希复核。"""
    tables = {}
    sources = {}
    for table in TABLES:
        rows = []
        for original in data[table]:
            row = original.copy()
            for key in row:
                if key == 'source' or key.endswith('_source'):
                    name = Path(row[key]).relative_to(node).as_posix()
                    digest = row[key + '_sha256']
                    if sources.setdefault(name, digest) != digest:
                        raise ValueError(f'同一输入的 SHA-256 出现冲突 {name}')
                    row[key] = name
            rows.append(row)
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        tables[table] = buffer.getvalue().encode('utf-8-sig')
    return tables, [{'path': name, 'sha256': value} for name, value in sorted(sources.items())]


def source_hashes():
    return [{'path': name, 'sha256': sha256(PROJECT_ROOT / name)} for name in SOURCE_FILES]


def validate_figure_map(figures):
    if not isinstance(figures, dict) or set(figures) != set(FIGURE_NOTES):
        raise ValueError('须提供六组 PNG/SVG 图及其数据来源')
    for stem, tables in figures.items():
        if (not isinstance(tables, list) or not tables or
                not all(isinstance(key, str) and key in TABLES for key in tables) or
                len(tables) != len(set(tables))):
            raise ValueError(f'图表缺少有效的数据表引用 {stem}')


def guide_text(figures):
    lines = ['# N17 十八项训练比较图', '',
             '数据覆盖三族 n、x 型号各三个 seed（17、29、43）。每项在包含 2,885 张 SPD 和 300 张 CARLA 图像的 model_val 上验证。'
             '三类有效标注为车辆 20,079、行人 1,427、骑行者 6,091。手推车与交通锥的标注均为 0，分类表只列有标注的类别。', '',
             '## 图片与原值', '',
             '每图同时提供 PNG 和可缩放的 SVG。下列 CSV 保留完整数值，图表标记中的数字按显示精度舍入。', '',
             '| 图片基名 | 读图说明 | 采用的原值表 |', '| --- | --- | --- |']
    for stem, note in FIGURE_NOTES.items():
        inputs = '、'.join(TABLES[key] for key in figures[stem])
        lines.append(f'| {stem} | {note} | {inputs} |')
    lines.extend(['', '## 读取指标', '',
                  '训练用图每轮 17,003 张。三族 n 均为 batch 32 和 300/15/10（上限/最低/耐心）。'
                  'YOLO26x 的 seed 17、29 为 batch 1 和 300/15/10，seed 43 为 batch 1 和 5/5/5。'
                  'YOLOv8x 与 YOLO11x 均为 batch 4 和 5/5/5。模型间比较须保留这些条件。'
                  'YOLOv8n/17 用升级后的 32 GB 系统内存，另八个 n 用 16 GB，跨任务用时受机器状态影响。'
                  '各 run 的本机训练任务.json 中，environment_report 指向当次环境预检。', '',
                  '训练按原生 fitness 从 model_val 选择最佳轮。selected 指该轮训练期间的验证，last 指最后一轮验证，'
                  'best 指正常收尾时用 best.pt 重新验证。weights/last.pt 保存结束轮权重，weights/best.pt 保存所选最佳轮权重。'
                  '这两次对最佳模型的测量值可能略有差异。', '',
                  'AP50 取匹配 IoU 0.50，AP50–95 平均 0.50 到 0.95 共十档。mAP 再对三个有标注类别等权平均。'
                  '原生 P、R 和 F1 取 IoU 0.50，按这份权重在验证集上的三类平均 F1 平滑曲线选择共同置信度。'
                  '不同权重的阈值可不同。原生指标使用 0～1 标度。N16 固定置信度 0.25 的分域准入仍待评测。', '',
                  '每轮秒数包含训练、逐轮验证及保存。累计用时只加总完整轮次。'
                  'YOLO26x/29 中断尾部的额外 9,506 次曝光在训练汇总中另列。推理延迟需单独测量。', '',
                  '## CSV 列名', '',
                  '| 英文列 | 含义 |', '| --- | --- |',
                  '| model / seed / run_id | 型号、随机种子、真实运行标识 |',
                  '| group / batch | 训练预算组、批量大小 |',
                  '| epochs / epoch / selected_epoch | 实际完整轮数、当前轮、最佳权重所属轮 |',
                  '| max_epochs / min_epochs / patience / stop | 最大轮数、最低轮数、早停耐心、停止原因 |',
                  '| exposures / updates | 完整轮次训练图像曝光次数、实际优化更新次数 |',
                  '| seconds / total_seconds / epoch_seconds_mean | 当前完整轮用时、各完整轮合计、单轮均值（秒） |',
                  '| precision / recall / f1 | 精确率、召回率和 F1。逐轮表中的精确率/召回率为原生三类均值 |',
                  '| map50 / map50_95 / ap50 / ap50_95 | 三类平均 AP50、三类平均 AP50–95、单类 AP50、单类 AP50–95 |',
                  '| best_… / selected_… / last_… | 最佳权重复验、训练中最佳轮、训练中最后一轮的对应指标或来源 |',
                  '| class_id / class_name / gt | 类别编号、英文类名、该类验证集标注数 |',
                  '| source / selected_source / last_source / time_source / summary_source | 本行原值、最佳轮、最后轮、逐轮耗时、十八项汇总的节点内相对路径 |',
                  '| *_source_sha256 / source_sha256 | 相应来源原文件 SHA-256 |',
                  '| recipe_sha256 / best_sha256 / last_sha256 | 训练配方、best.pt、last.pt 的 SHA-256 |',
                  '', '每张图的来源表、各输入原件、绘图入口及源码的 SHA-256 均登记在同目录的产物清单中。', ''])
    return '\n'.join(lines)


def file_record(directory, name):
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'需要普通产物文件 {path}')
    return {'path': name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def inventory(directory, figures):
    validate_figure_map(figures)
    names = {GUIDE, *TABLES.values()}
    for stem in figures:
        png, svg = stem + '.png', stem + '.svg'
        with (directory / png).open('rb') as stream:
            if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                raise ValueError(f'PNG 格式无效 {png}')
        if ET.parse(directory / svg).getroot().tag != '{http://www.w3.org/2000/svg}svg':
            raise ValueError(f'SVG 格式无效 {svg}')
        names.update((png, svg))
    found = {p.name for p in directory.iterdir()} - {MANIFEST}
    if found != names:
        raise ValueError(f'输出文件集合不符，差异为 {sorted(found ^ names)}')
    return [file_record(directory, name) for name in sorted(names)]


def expected_manifest(directory, figures, data, tables, origins, code):
    files = inventory(directory, figures)
    hashes = {item['path']: item['sha256'] for item in files}
    for key, content in tables.items():
        if hashes[TABLES[key]] != hashlib.sha256(content).hexdigest():
            raise ValueError(f'CSV 原值与冻结输入不符 {TABLES[key]}')
    if (directory / GUIDE).read_bytes() != guide_text(figures).encode('utf-8'):
        raise ValueError('图表说明与清单所列来源不同')
    return {'schema_version': 1, 'node': 'N17', 'files': files, 'figures': figures, 'tables': TABLES,
            'row_counts': {key: len(data[key]) for key in TABLES},
            'input_summary': {'path': SUMMARY.as_posix(), 'sha256': data['summary_sha256']},
            'inputs': origins, 'code': code}


def verify(directory, data, tables, origins, code, expected_sha=None):
    manifest_path = directory / MANIFEST
    if manifest_path.is_symlink():
        raise ValueError(f'产物清单必须为普通文件 {manifest_path}')
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and expected_sha.lower() != digest:
        raise ValueError(f'产物清单 SHA-256 与指定值不同 {digest}')
    recorded = json.loads(raw)
    if recorded != expected_manifest(directory, recorded['figures'], data, tables, origins, code):
        raise ValueError('产物清单与当前文件、冻结输入或生成源码不符')
    return digest


def publish_directory(source, target):
    """只在目标不存在时原子发布，包含并发创建空目标目录的情形。"""
    if os.name == 'nt':
        source.rename(target)  # Windows rename 对已存在的目标报错。
        return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith('linux'):
        status = libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)  # RENAME_NOREPLACE
    elif sys.platform == 'darwin':
        status = libc.renamex_np(os.fsencode(source), os.fsencode(target), 4)  # RENAME_EXCL
    else:
        raise OSError('当前平台缺少已实现的原子无覆盖目录发布操作')
    if status != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(target))


def export(node, output, verify_only=False, expected_sha=None):
    # 只需打开已登记的输入文件；Windows 只读挂载可能禁止查询节点目录句柄的最终路径。
    node = Path(os.path.abspath(node))
    output = Path(output).absolute()
    data = detector_comparison_data.load_comparison(node / SUMMARY, node / RUNS)
    tables, origins = portable_tables(data, node)
    code = source_hashes()
    if verify_only or expected_sha or os.path.lexists(output):
        return verify(output, data, tables, origins, code, expected_sha)
    from occluactisafe.experiments.detector_comparison_figures import render_figures
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.n17-模型比较-', dir=output.parent) as temp:
        staging = Path(temp) / '待发布'
        staging.mkdir()
        for key, content in tables.items():
            (staging / TABLES[key]).write_bytes(content)
        figures = render_figures(data, staging)
        validate_figure_map(figures)
        (staging / GUIDE).write_bytes(guide_text(figures).encode('utf-8'))
        manifest = expected_manifest(staging, figures, data, tables, origins, code)
        (staging / MANIFEST).write_bytes(
            (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
        digest = verify(staging, data, tables, origins, source_hashes())
        try:
            publish_directory(staging, output)
        except FileExistsError:
            # 并发调用若先发布，核实它的产物后复用；既有空目录或损坏包会明确失败。
            return verify(output, data, tables, origins, code)
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-root', type=Path, help='N17 节点根目录，默认读取本机快速配置的 OUTPUT_ROOT')
    parser.add_argument('--output', type=Path, help='比较图输出目录，默认在本节点 02_运行产物 中')
    parser.add_argument('--verify-only', action='store_true', help='只读核验现有输出和原件')
    parser.add_argument('--expected-manifest-sha256', help='只读核验时钉住产物清单 SHA-256')
    args = parser.parse_args(argv)
    node = args.node_root
    if node is None:
        config = runpy.run_path(str(PROJECT_ROOT / 'configs/experiments/n17_local_fast.py'))
        node = Path(config['OUTPUT_ROOT'])
    node = PROJECT_ROOT / node
    output = (PROJECT_ROOT / args.output).absolute() if args.output else node / RUNS / OUTPUT_NAME
    digest = export(node, output, args.verify_only, args.expected_manifest_sha256)
    print(f'已核验六组比较图和三份原值表。\n目录 {output}\n产物清单 SHA-256 {digest}')


if __name__ == '__main__':
    main()
