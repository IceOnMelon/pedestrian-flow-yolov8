"""从进入事件 CSV 生成累计客流曲线（课程报告插图用）。

用法：
    python tools/plot_counts.py output/run_20261201_234500
    python tools/plot_counts.py output/run_xxx --out docs/images/count_curve.png

依赖：matplotlib（requirements.txt 已列出，可选安装）。
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from pathlib import Path


def load_events(run_dir: Path):
    pattern = str(run_dir / "logs" / "events_*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"找不到事件 CSV：{pattern}")
    path = max(files, key=os.path.getmtime)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return path, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="绘制行人/车辆累计进入曲线")
    parser.add_argument("run_dir", help="运行结果目录，如 output/run_20261201_234500")
    parser.add_argument("--out", default=None, help="输出 PNG 路径，默认写到 run/reports/")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    csv_path, rows = load_events(run_dir)
    if not rows:
        print(f"[WARN] 事件表为空：{csv_path}")
        return 1

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] 未安装 matplotlib，请先 pip install matplotlib")
        return 2

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    times = [int(r["timestamp_ms"]) / 1000.0 for r in rows]
    person = [int(r["person_total"]) for r in rows]
    vehicle = [int(r["vehicle_total"]) for r in rows]
    total = [int(r["total"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    ax.step(times, person, where="post", label=f"行人累计 ({person[-1]})", color="#18a058", linewidth=2)
    ax.step(times, vehicle, where="post", label=f"车辆累计 ({vehicle[-1]})", color="#1f6feb", linewidth=2)
    ax.step(times, total, where="post", label=f"合计 ({total[-1]})", color="#888888", linewidth=1.5, linestyle="--")
    ax.set_xlabel("视频时间（秒）")
    ax.set_ylabel("累计进入数量")
    ax.set_title("行人 / 车辆累计进入曲线")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(loc="upper left")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    if args.out:
        out = Path(args.out)
    else:
        out = run_dir / "reports" / "counts_curve.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"[OK] 已保存：{out}")
    print(f"     行人 {person[-1]} / 车辆 {vehicle[-1]} / 合计 {total[-1]}，事件数 {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
