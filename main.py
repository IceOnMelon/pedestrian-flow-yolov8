"""命令行入口：解析参数 -> 合并配置 -> 启动 Pipeline。

本系统处理本地视频文件，输入用 -s/--source 指定视频路径。
默认统计「行人 + 车辆」首次进入统计区域的数量，每条轨迹只计一次。

用法示例：
    python main.py -s demo5.mp4
    python main.py -s demo5.mp4 --show
    python main.py -s demo5.mp4 --roi 60,240,2280,1400 --conf 0.3
    python main.py -s demo5.mp4 --roi none --max-frames 300 --no-save-video
"""

import argparse
import os
import sys
from pathlib import Path

from src.config import Config
from src.pipeline import Pipeline
from src.utils import is_video_file, parse_rect

# 项目根目录：所有配置里的相对路径都以它为基准，而不是当前工作目录
ROOT = Path(__file__).resolve().parent


def _resolve(path_str: str) -> str:
    """相对路径优先按 cwd 解析，找不到再回退到项目根目录。

    这样从任意目录执行 `python 路径/main.py` 也能正常工作，
    不必强制先 cd 进项目目录。
    """
    p = Path(str(path_str))
    if p.is_absolute() or p.exists():
        return str(p)
    candidate = ROOT / p
    return str(candidate) if candidate.exists() else str(p)


def _resolve_config_paths(config: Config) -> None:
    """把配置里所有路径项统一解析成可用路径（含模型、追踪配置、输出目录）。"""
    config.source["path"] = _resolve(config.source.get("path", ""))
    config.detector["model"] = _resolve(config.detector.get("model", ""))
    config.tracker["config"] = _resolve(config.tracker.get("config", ""))
    # 输出目录固定落在项目根目录下，避免从别的目录运行时结果散落各处
    out = Path(str(config.output.get("dir", "output")))
    config.output["dir"] = str(out if out.is_absolute() else ROOT / out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pedestrian_flow",
        description="基于 YOLOv8 + ByteTrack 的行人/车辆检测与进入统计系统",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- 输入（仅本地视频文件） ----------
    parser.add_argument("-s", "--source", type=str, default="demo5.mp4",
                        help="本地视频文件路径，如 demo5.mp4")
    parser.add_argument("--loop", action="store_true", default=None,
                        help="视频播放结束后回到首帧循环（演示用）")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="最多处理的帧数，0 表示处理整段视频")
    parser.add_argument("--skip-frames", type=int, default=None,
                        help="抽帧间隔：0/1 逐帧处理，2 表示每 2 帧取 1 帧")

    # ---------- 模型与推理 ----------
    parser.add_argument("-m", "--model", type=str, default=None,
                        help="YOLOv8 权重文件，如 data/models/yolov8n.pt")
    parser.add_argument("--conf", type=float, default=None,
                        help="置信度阈值，漏检多调低、误检多调高")
    parser.add_argument("--iou", type=float, default=None, help="NMS 的 IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=None, help="推理输入尺寸（32 的倍数）")
    parser.add_argument("--device", type=str, default=None, help="cpu / 0 / 0,1")
    parser.add_argument("--classes", type=int, nargs="+", default=None,
                        help="保留的类别 ID，默认 0 1 2 3 5 7（行人 + 车辆）")

    # ---------- 追踪 ----------
    parser.add_argument("--tracker", type=str, default=None,
                        help="追踪配置文件，默认 configs/bytetrack.yaml")

    # ---------- 统计区域与去重 ----------
    parser.add_argument("--roi", type=str, default=None,
                        help="统计区域 x1,y1,x2,y2（按原始视频分辨率），如 60,240,2280,1400")
    parser.add_argument("--no-roi", dest="roi", action="store_const", const="none",
                        help="不限制统计区域，整帧都算")
    parser.add_argument("--min-hits", type=int, default=None,
                        help="轨迹连续出现多少帧后才允许计数（过滤误检）")
    parser.add_argument("--dedupe-window", type=float, default=None,
                        help="断轨换 ID 去重的时间窗（秒）")
    parser.add_argument("--dedupe-iou", type=float, default=None,
                        help="判定为同一目标的 IoU 阈值")
    parser.add_argument("--dedupe-distance", type=float, default=None,
                        help="判定为同一目标的中心距 / 目标高度 比例")

    # ---------- 输出与显示 ----------
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出根目录，默认 output/，每次运行自动建时间戳子目录")
    parser.add_argument("--save-video", dest="save_video", action="store_true", default=None,
                        help="保存标注后的视频（默认开启）")
    parser.add_argument("--no-save-video", dest="save_video", action="store_false",
                        help="不保存标注视频")
    parser.add_argument("--show", action="store_true", default=None,
                        help="实时窗口显示（按 q 或 Esc 退出）")
    parser.add_argument("--display-width", type=int, default=None,
                        help="实时窗口最大宽度，默认 1280；0 表示原分辨率")
    parser.add_argument("--log-interval", type=int, default=None,
                        help="每 N 帧写一条逐帧日志，0 表示只记录进入事件")
    parser.add_argument("--log-level", default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="日志级别")

    # ---------- 配置 ----------
    parser.add_argument("-c", "--config", type=str, default="configs/default.yaml",
                        help="YAML 配置文件路径")
    parser.add_argument("--version", action="version", version="pedestrian_flow 2.0.0")
    return parser


def main(argv=None) -> int:
    # Windows 控制台默认 gbk，统一成 utf-8 才能正常打印中文统计结果
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover - 非 TTY / 旧 Python
        pass

    args = build_parser().parse_args(argv)

    config_path = _resolve(args.config)
    if not os.path.isfile(config_path):
        print(f"[WARN] 配置文件不存在：{args.config}（已在当前目录与项目根目录下查找），"
              f"将使用内置默认配置", file=sys.stderr)
    config = Config.from_yaml(config_path)

    overrides = {k: v for k, v in vars(args).items() if v is not None}
    no_roi = False
    if "roi" in overrides:
        raw = str(overrides["roi"]).strip()
        if raw.lower() in ("none", "full", "off", ""):
            no_roi = True
            overrides.pop("roi")
        else:
            try:
                overrides["roi"] = list(parse_rect(raw))
            except ValueError as exc:
                print(f"[ERROR] --roi 参数非法：{exc}\n"
                      f"        正确格式：x1,y1,x2,y2，例如 60,240,2280,1400", file=sys.stderr)
                return 2

    config.merge_overrides(overrides)
    if no_roi:
        config.counter["roi"] = None
    # 相对路径统一以项目根目录为基准，避免"必须先 cd 进项目"的隐性要求
    _resolve_config_paths(config)

    # 输入只接受本地视频文件，启动前先做一次友好校验，避免深层报错
    video_path = str(config.source.get("path", ""))
    if not os.path.isfile(video_path):
        print(f"[ERROR] 找不到视频文件：{video_path}\n"
              f"        请把视频放入项目目录并用 -s 指定路径。", file=sys.stderr)
        return 2
    if not is_video_file(video_path):
        print(f"[ERROR] 不支持的文件类型：{video_path}\n"
              f"        支持 mp4/avi/mov/mkv/flv/wmv/m4v。", file=sys.stderr)
        return 2

    pipeline = Pipeline(config)
    try:
        pipeline.build()
        result = pipeline.run()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as exc:
        print(f"[ERROR] 初始化失败：{exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，已保存已有结果。", file=sys.stderr)
        pipeline.stop()
        return 130
    finally:
        pipeline.release()

    print("\n" + "=" * 56)
    print(f"  行人 {result['person_count']} 人 | 车辆 {result['vehicle_count']} 辆 | "
          f"合计 {result['total_count']}")
    print(f"  处理 {result['frames']} 帧，{result['elapsed']:.1f}s，平均 {result['avg_fps']:.1f} fps")
    print(f"  结果目录：{result['run_dir']}")
    if result.get("video"):
        print(f"  标注视频：{result['video']}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
