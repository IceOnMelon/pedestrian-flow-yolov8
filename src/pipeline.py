"""流程编排模块：把采集、检测、追踪、计数、可视化、日志串成一条主循环。

Pipeline 只负责「顺序 + 异常处理 + 资源生命周期」，不实现任何算法细节，
因此各模块可单独替换（例如把 YOLOv8 换成 RT-DETR，只需重写 detector）。

单帧处理顺序（与 docs/数据契约.md 第 6 节一致）：
    read -> tracker.update -> counter.update -> visualizer.render -> logger.* -> 写视频
顺序不可调换：计数依赖追踪结果，绘制依赖计数状态。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .counter import CounterState, CrossEvent, LineCounter
from .detector import PersonDetector
from .record_logger import FlowLogger
from .tracker import ByteTracker, Track
from .utils import FPSCounter, ensure_dir
from .video_source import VideoSource
from .visualizer import Visualizer


class Pipeline:
    """一次完整运行（一个视频源）的编排器。"""

    def __init__(self, config: Config):
        self.cfg = config
        self.source: Optional[VideoSource] = None
        self.detector: Optional[PersonDetector] = None
        self.tracker: Optional[ByteTracker] = None
        self.counter: Optional[LineCounter] = None
        self.visualizer: Optional[Visualizer] = None
        self.logger: Optional[FlowLogger] = None

        self._writer: Optional[cv2.VideoWriter] = None
        self._stop = False
        self._show = bool(config.visualizer.get("show", False))
        self._video_path: Optional[Path] = None
        self._run_dir: Optional[Path] = None

    # ------------------------------------------------------------------ 装配
    def build(self) -> "Pipeline":
        """按配置实例化各模块（工厂式装配），返回自身便于链式调用。"""
        cfg = self.cfg
        src_cfg, det_cfg = cfg.source, cfg.detector
        trk_cfg, cnt_cfg = cfg.tracker, cfg.counter

        # 1) 采集
        resize = src_cfg.get("resize")
        self.source = VideoSource(
            path=src_cfg["path"],
            loop=bool(src_cfg.get("loop", False)),
            max_frames=int(src_cfg.get("max_frames", 0) or 0),
            resize=tuple(resize) if resize else None,
            skip_frames=int(src_cfg.get("skip_frames", 0) or 0),
        )
        self.source.open()

        # 2) 检测（加载 + 预热，避免首帧耗时拉低 FPS 统计）
        self.detector = PersonDetector(
            model_path=det_cfg["model"],
            conf=float(det_cfg["conf"]),
            iou=float(det_cfg["iou"]),
            imgsz=int(det_cfg["imgsz"]),
            device=str(det_cfg["device"]),
            classes=det_cfg.get("classes"),
        )
        # 预热：CUDA 首次调用有 10 s 左右的初始化开销，必须在计时开始前吃掉，
        # 否则短片段跑出来的 FPS 会被首帧拖到个位数
        self.detector.warmup()

        # 3) 追踪（复用检测器的模型实例，不重复加载权重）
        self.tracker = ByteTracker(
            model=self.detector.model,
            tracker_cfg=str(trk_cfg.get("config", "configs/bytetrack.yaml")),
            persist=bool(trk_cfg.get("persist", True)),
            conf=float(det_cfg["conf"]),
            iou=float(det_cfg["iou"]),
            imgsz=int(det_cfg["imgsz"]),
            device=str(det_cfg["device"]),
            classes=det_cfg.get("classes"),
            trail_length=int(cfg.visualizer.get("trail_length", 30)),
        )

        # 4) 计数（冷却按秒配置，换算成帧，避免换帧率后失效）
        line = tuple(float(v) for v in cnt_cfg["line"])
        line = self._sanity_check_line(line)
        cooldown = max(1, int(round(float(cnt_cfg.get("cooldown_sec", 1.5)) * self.source.fps)))
        self.counter = LineCounter(
            line=line,
            count_mode=str(cnt_cfg.get("count_mode", "both")),
            positive_label=str(cnt_cfg.get("positive_label", "进")),
            negative_label=str(cnt_cfg.get("negative_label", "出")),
            min_displacement=float(cnt_cfg.get("min_displacement", 4.0)),
            cooldown=cooldown,
            fps=self.source.fps,
        )

        # 5) 可视化
        vis = cfg.visualizer
        self.visualizer = Visualizer(
            line=line,
            draw_track_id=bool(vis.get("draw_track_id", True)),
            draw_trail=bool(vis.get("draw_trail", True)),
            line_color=vis.get("line_color", (0, 255, 255)),
            color_in=vis.get("color_in", (0, 200, 0)),
            color_out=vis.get("color_out", (0, 0, 255)),
            labels=(str(cnt_cfg.get("positive_label", "进")), str(cnt_cfg.get("negative_label", "出"))),
        )

        # 6) 日志与输出目录
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = Path(cfg.output.get("dir", "output")) / f"run_{stamp}"
        ensure_dir(self._run_dir / "videos")
        log_cfg = cfg.logging
        self.logger = FlowLogger(
            output_dir=str(self._run_dir),
            save_csv=bool(cfg.output.get("save_csv", True)),
            log_interval=int(cfg.output.get("log_interval", 30)),
            level=str(log_cfg.get("level", "INFO")),
            console=bool(log_cfg.get("console", True)),
            file=bool(log_cfg.get("file", True)),
        )

        # 7) 输出视频
        if bool(cfg.output.get("save_video", True)):
            self._open_writer()

        self.logger.info(
            f"装配完成：{self.source.path} | {self.source.size[0]}x{self.source.size[1]} "
            f"@{self.source.fps:.1f}fps | 共 {len(self.source)} 帧 | 设备 {det_cfg['device']}"
        )
        self.logger.info(
            f"计数线 {line} | 模式 {cnt_cfg.get('count_mode')} | 冷却 {cooldown} 帧 "
            f"(= {cnt_cfg.get('cooldown_sec')} s) | 输出 {self._run_dir}"
        )
        return self

    def _open_writer(self) -> None:
        """创建输出视频写入器（fps 按抽帧后的实际播放速度设置）。"""
        assert self.source is not None
        w, h = self.source.size
        eff_fps = self.source.fps / (max(0, int(self.cfg.source.get("skip_frames", 0) or 0)) + 1)
        name = Path(self.source.path).stem
        self._video_path = self._run_dir / "videos" / f"annotated_{name}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*str(self.cfg.output.get("video_codec", "mp4v")))
        writer = cv2.VideoWriter(str(self._video_path), fourcc, max(1.0, eff_fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"无法创建输出视频（编码 {fourcc}）：{self._video_path}")
        self._writer = writer

    def _sanity_check_line(self, line: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """计数线超出画面时回退到画面中线，避免整场统计为 0 却毫无提示。"""
        assert self.source is not None
        w, h = self.source.size
        xs, ys = (line[0], line[2]), (line[1], line[3])
        if max(xs) < 0 or min(xs) > w or max(ys) < 0 or min(ys) > h:
            fallback = (0.0, h / 2, float(w), h / 2)
            if self.logger:
                self.logger.warning(f"计数线 {line} 超出画面 {w}x{h}，已回退到中线 {fallback}")
            return fallback
        return line

    # ------------------------------------------------------------------ 单帧
    def process_frame(self, frame: np.ndarray, frame_index: int) -> Tuple[np.ndarray, List[CrossEvent], List[Track]]:
        """单帧处理：追踪 -> 计数 -> 可视化，返回 (标注帧, 事件列表, 轨迹列表)。"""
        assert self.tracker and self.counter and self.visualizer
        tracks = self.tracker.update(frame)
        events = self.counter.update(tracks, frame_index)
        state = self.counter.state()
        canvas = self.visualizer.render(frame, tracks, state, self._fps_now())
        return canvas, events, tracks

    # ------------------------------------------------------------------ 主循环
    def run(self) -> dict:
        """执行主循环，返回统计结果字典。"""
        assert self.source and self.counter and self.logger
        fps_meter = FPSCounter(window=30)
        start = time.perf_counter()
        frames = 0
        progress = None
        try:
            from tqdm import tqdm
            progress = tqdm(total=len(self.source) or None, desc="处理中", unit="帧", ncols=80,
                            disable=not self.cfg.logging.get("console", True))
        except ImportError:  # pragma: no cover
            progress = None

        self._fps_value = 0.0
        try:
            while not self._stop:
                ok, frame = self.source.read()
                if not ok or frame is None:
                    break
                frame_index = self.source.frame_index

                tracks = self.tracker.update(frame)
                events = self.counter.update(tracks, frame_index)
                state = self.counter.state()
                fps_now = fps_meter.update()
                self._fps_value = fps_now

                canvas = self.visualizer.render(frame, tracks, state, fps_now)

                for ev in events:
                    self.logger.log_event(ev, state)
                self.logger.log_frame(
                    frame_index=frame_index,
                    timestamp_ms=int(round(frame_index / self.source.fps * 1000)),
                    person_count=len(tracks),
                    state=state,
                    fps=fps_now,
                )

                if self._writer is not None:
                    self._writer.write(canvas)
                if self._show and not self._display(canvas):
                    break

                frames += 1
                if progress is not None:
                    progress.update(1)
        except KeyboardInterrupt:
            # 用户中断：不丢已统计的数据，继续走下面的汇总保存
            self.logger.warning("收到中断信号，提前结束并保存已有结果")
        finally:
            if progress is not None:
                progress.close()

        elapsed = max(1e-6, time.perf_counter() - start)
        state = self.counter.state()
        avg_fps = frames / elapsed
        summary = self.logger.save_summary(
            config=self.cfg.to_dict(), state=state, elapsed=elapsed, fps=avg_fps,
            extra={"source": str(self.source.path), "run_dir": str(self._run_dir),
                   "video": str(self._video_path) if self._video_path else None},
        )
        self.logger.info(
            f"完成：处理 {frames} 帧，用时 {elapsed:.1f}s ({avg_fps:.1f} fps)，"
            f"进 {state.total_in} 人 / 出 {state.total_out} 人 / 在场 {state.occupancy}"
        )
        self.logger.info(f"结果目录：{self._run_dir}（汇总 {summary.name}）")

        return {
            "total_in": state.total_in,
            "total_out": state.total_out,
            "occupancy": state.occupancy,
            "frames": frames,
            "elapsed": elapsed,
            "avg_fps": avg_fps,
            "run_dir": str(self._run_dir),
            "video": str(self._video_path) if self._video_path else None,
        }

    def _fps_now(self) -> float:
        return getattr(self, "_fps_value", 0.0)

    def _display(self, canvas: np.ndarray) -> bool:
        """实时显示；无 GUI 环境自动降级并提示一次。返回 False 表示应退出循环。"""
        try:
            cv2.imshow("pedestrian_flow", canvas)
            key = cv2.waitKey(1) & 0xFF
            return key not in (27, ord("q"))
        except cv2.error:
            self.logger.warning("当前环境不支持窗口显示，已自动关闭 --show")
            self._show = False
            return True

    def stop(self) -> None:
        """外部中断（Ctrl+C / 关闭窗口）时安全停止并收尾。"""
        self._stop = True

    def release(self) -> None:
        """释放视频源、写盘句柄等全部资源。"""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.source is not None:
            self.source.release()
        if self.logger is not None:
            self.logger.close()
        if self._show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
