"""N20 原值图集。文件名和来源清单可直接在硬盘原位归档。"""
import csv
from pathlib import Path

from .evaluate import sha256, write_json


def render(directory):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory = Path(directory)
    gallery = directory / "中文图集"
    gallery.mkdir(exist_ok=True)
    sources, assets = {}, []
    definitions = (
        ("step_metrics.csv", "global_step", "逐步损失与训练误差",
         (("loss", "Laplace + classification loss"), ("regression_loss", "Laplace NLL"),
          ("classification_loss", "Soft-target cross entropy"), ("train_minADE_m", "Batch minADE (m)"))),
        ("step_metrics.csv", "global_step", "逐步梯度与资源",
         (("gradient_norm_before_clip", "Gradient norm before clipping"), ("learning_rate", "Learning rate"),
          ("step_seconds", "Update duration (s)"), ("elapsed_seconds", "Elapsed time (s)"),
          ("gpu_reserved_mib", "GPU reserved (MiB)"), ("gpu_allocated_mib", "GPU allocated (MiB)"),
          ("host_working_set_mib", "Host working set (MiB)"), ("target_count", "Targets per update"))),
        ("epoch_metrics.csv", "epoch", "逐轮完整验证",
         (("ADE_m", "Top-1 ADE (m)"), ("FDE_m", "Top-1 FDE (m)"),
          ("minADE_m", "minADE (m)"), ("minFDE_m", "minFDE (m)"),
          ("MissRate", "Miss rate (>2 m)"), ("scored", "Scored targets"))),
    )
    with matplotlib.rc_context({"path.simplify": False}):
        for filename, x, stem, series in definitions:
            source = directory / filename
            if not source.is_file():
                continue
            sources[filename] = sha256(source)
            with source.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                continue
            figure, axes = plt.subplots(len(series) // 2, 2, figsize=(11, 2.6 * len(series) // 2 + 1.5),
                                        squeeze=False, layout="constrained")
            try:
                figure.suptitle(f"HiVT | {directory.parent.name} | {directory.name}")
                for axis, (key, label) in zip(axes.flat, series):
                    valid = [row for row in rows if row[key] != ""]
                    axis.plot([int(row[x]) for row in valid], [float(row[key]) for row in valid],
                              linewidth=1, marker="." if len(valid) < 10 else None)
                    axis.set(xlabel=x, ylabel=label)
                    axis.grid(alpha=.25)
                for ext in ("png", "svg"):
                    path = gallery / f"{stem}.{ext}"
                    figure.savefig(path, dpi=150)
                    assets.append({"path": path.name, "sha256": sha256(path)})
            finally:
                plt.close(figure)
    receipt = {"sources": sources, "assets": assets, "smoothing": False, "downsampling": False}
    write_json(gallery / "训练图表来源与哈希.json", receipt)
    return receipt
