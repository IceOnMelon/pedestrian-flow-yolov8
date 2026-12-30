"""流程编排模块：把采集、检测、追踪、计数、可视化、日志串成一条主循环。

Pipeline 只负责「顺序 + 异常处理 + 资源生命周期」，不实现任何算法细节，
因此各模块可单独替换（例如把 YOLOv8 换成 RT-DETR，只需重写 detector）。

单帧处理顺序（与 docs/数据契约.md 第 6 节一致）：
    read -> tracker.update -> counter.update -> visualizer.render -> logger.* -> 写视频
顺序不可调换：计数依赖追踪结果，绘制依赖计数状态。

本版本统计的是「首次进入统计区域的行人/车辆数量」：每条轨迹只计一次，
断轨换 ID 由 EntryCounter 做空间-时间去重，不会重复累计。
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .classes import CATEGORY_PERSON, CATEGORY_VEHICLE, display_classes
from .config import Config
from .counter import EntryCounter, EntryEvent
from .detector import YoloDetector
from .record_logger import FlowLogger
from .tracker import ByteTracker, Track
from .utils import FPSCounter, Rect, clamp_rect, ensure_dir
from .video_source import VideoSource
from .visualizer import Visualizer


class Pipeline:
    """一次完整运行（一个视频源）的编排器。"""

    def __init__(self, config: Config):
        self.cfg = config
        self.source: Optional[VideoSource] = None
        self.detector: Optional[YoloDetector] = None
        self.tracker: Optional[ByteTracker] = None
        self.counter: Optional[EntryCounter] = None
        self.visualizer: Optional[Visualizer] = None
        self.logger: Optional[FlowLogger] = None

        self._writer: Optional[cv2.VideoWriter] = None
        self._stop = False
        self._show = bool(config.visualizer.get("show", False))
        self._video_path: Optional[Path] = None
        self._run_dir: Optional[Path] = None
        self._fps_value = 0.0
        self._roi: Optional[Rect] = None
        self._roi_warning: Optional[str] = None
        self._summary_path: Optional[Path] = None
        self._window_ready = False
        self._window_name = "pedestrian_flow"

    # ------------------------------------------------------------------ 装配
    def build(self) -> "Pipeline":
        """按配置实例化各模块（工厂式装配），返回自身便于链式调用。"""
        cfg = self.cfg
        src_cfg, det_cfg = cfg.source, cfg.detector
        trk_cfg, cnt_cfg = cfg.tracker, cfg.counter
        vis_cfg = cfg.visualizer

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
        self.detector = YoloDetector(
            model_path=det_cfg["model"],
            conf=float(det_cfg["conf"]),
            iou=float(det_cfg["iou"]),
            imgsz=int(det_cfg["imgsz"]),
            device=str(det_cfg["device"]),
            classes=det_cfg.get("classes"),
        )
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
            trail_length=int(vis_cfg.get("trail_length", 30)),
        )

        # 4) 统计区域：配置里按原始视频分辨率填写，这里换算到 resize 后的坐标
        self._roi = self._resolve_roi(cnt_cfg.get("roi"))

        # 5) 计数（同一目标只计一次 + 断轨换 ID 去重）
        self.counter = EntryCounter(
            roi=self._roi,
            min_hits=int(cnt_cfg.get("min_hits", 3)),
            dedupe_window_sec=float(cnt_cfg.get("dedupe_window_sec", 0.5)),
            dedupe_iou=float(cnt_cfg.get("dedupe_iou", 0.2)),
            dedupe_distance_ratio=float(cnt_cfg.get("dedupe_distance_ratio", 0.3)),
            fps=self.source.fps,
        )

        # 6) 可视化
        self.visualizer = Visualizer(
            roi=self._roi,
            draw_track_id=bool(vis_cfg.get("draw_track_id", True)),
            draw_trail=bool(vis_cfg.get("draw_trail", True)),
            draw_roi=bool(vis_cfg.get("draw_roi", True)),
            roi_color=vis_cfg.get("roi_color", (0, 255, 255)),
            font_scale=float(vis_cfg.get("font_scale", 0.55)),
        )

        # 7) 日志与输出目录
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

        # 8) 输出视频
        if bool(cfg.output.get("save_video", True)):
            self._open_writer()

        classes = det_cfg.get("classes") or []
        if self._roi_warning:
            self.logger.warning(self._roi_warning)
        self.logger.info(
            f"装配完成：{self.source.path} | {self.source.size[0]}x{self.source.size[1]} "
            f"@{self.source.fps:.1f}fps | 共 {len(self.source)} 帧 | 设备 {det_cfg['device']}"
            f" | imgsz {det_cfg['imgsz']}"
        )
        self.logger.info(f"检测类别：{display_classes(classes)}")
        self.logger.info(
            f"统计区域：{self._roi} | 最少连续帧 {self.counter.min_hits} | "
            f"去重时间窗 {cnt_cfg.get('dedupe_window_sec')} s "
            f"({self.counter.dedupe_window_frames} 帧) | 输出 {self._run_dir}"
        )
        return self

    def _resolve_roi(self, roi_cfg) -> Optional[Rect]:
        """把配置里的 ROI 换算到实际处理分辨率，并裁剪到画面内。"""
        assert self.source is not None
        if roi_cfg is None:
            return None
        if len(tuple(roi_cfg)) != 4:
            raise ValueError(f"counter.roi 需要 4 个坐标：{roi_cfg!r}")

        x1, y1, x2, y2 = (float(v) for v in roi_cfg)
        native_w, native_h = self.source.native_size
        proc_w, proc_h = self.source.size
        if native_w > 0 and native_h > 0 and (native_w, native_h) != (proc_w, proc_h):
            sx, sy = proc_w / native_w, proc_h / native_h
            x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy

        rect = clamp_rect((x1, y1, x2, y2), proc_w, proc_h)
        if rect == (0.0, 0.0, float(proc_w), float(proc_h)) and (
            (x1, y1, x2, y2) != (0.0, 0.0, float(proc_w), float(proc_h))
        ):
            self._roi_warning = f"统计区域 {roi_cfg} 裁剪后为空，已回退到整帧 {rect}"
        return rect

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

    # ------------------------------------------------------------------ 单帧
    def process_frame(
        self, frame: np.ndarray, frame_index: int
    ) -> Tuple[np.ndarray, List[EntryEvent], List[Track]]:
        """单帧处理：追踪 -> 计数 -> 可视化，返回 (标注帧, 事件列表, 轨迹列表)。"""
        assert self.tracker and self.counter and self.visualizer
        tracks = self.tracker.update(frame)
        events = self.counter.update(tracks, frame_index)
        state = self.counter.state()
        canvas = self.visualizer.render(frame, tracks, state, self._fps_value, events)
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

                canvas = self.visualizer.render(frame, tracks, state, fps_now, events)

                for ev in events:
                    self.logger.log_event(ev, state)
                person_in_frame = sum(1 for t in tracks if t.category == CATEGORY_PERSON)
                vehicle_in_frame = sum(1 for t in tracks if t.category == CATEGORY_VEHICLE)
                self.logger.log_frame(
                    frame_index=frame_index,
                    timestamp_ms=int(round(frame_index / self.source.fps * 1000)),
                    person_in_frame=person_in_frame,
                    vehicle_in_frame=vehicle_in_frame,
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
            extra={
                "source": str(self.source.path),
                "run_dir": str(self._run_dir),
                "video": str(self._video_path) if self._video_path else None,
                "roi": list(self._roi) if self._roi else None,
                "unique_objects": self.counter.unique_object_count,
            },
        )
        self._summary_path = summary
        self.logger.info(
            f"完成：处理 {frames} 帧，用时 {elapsed:.1f}s ({avg_fps:.1f} fps)，"
            f"行人 {state.person_count} / 车辆 {state.vehicle_count} / 合计 {state.total}"
        )
        self.logger.info(f"结果目录：{self._run_dir}（汇总 {summary.name}）")

        return {
            "person_count": state.person_count,
            "vehicle_count": state.vehicle_count,
            "total_count": state.total,
            "frames": frames,
            "elapsed": elapsed,
            "avg_fps": avg_fps,
            "run_dir": str(self._run_dir),
            "video": str(self._video_path) if self._video_path else None,
            "summary": str(summary),
            "class_counts": dict(state.class_counts),
        }

    def _display(self, canvas: np.ndarray) -> bool:
        """实时显示；无 GUI 环境自动降级并提示一次。返回 False 表示应退出循环。"""
        try:
            if not self._window_ready:
                # WINDOW_NORMAL 允许缩放，否则 2550x1592 的原图会超出屏幕
                cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
                h, w = canvas.shape[:2]
                max_w = int(self.cfg.visualizer.get("display_width", 1280) or 0)
                max_h = int(self.cfg.visualizer.get("display_height", 800) or 0)
                scale = 1.0
                if max_w > 0 and w > max_w:
                    scale = min(scale, max_w / w)
                if max_h > 0 and h > max_h:
                    scale = min(scale, max_h / h)
                cv2.resizeWindow(
                    self._window_name, max(1, int(w * scale)), max(1, int(h * scale))
                )
                self._window_ready = True

            cv2.imshow(self._window_name, canvas)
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
                cv2.destroyWindow(self._window_name)
            except cv2.error:
                pass
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
