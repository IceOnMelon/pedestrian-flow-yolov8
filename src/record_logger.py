"""日志与存储模块：进入事件、逐帧明细、汇总报表。

输出物（均位于本次运行的 run 目录下）：
- logs/events_*.csv      进入事件明细（一个新目标一行）
- logs/frames_*.csv      逐帧明细（按 log_interval 抽样）
- logs/run_*.log         运行日志（文本，便于排查）
- reports/summary_*.json 运行汇总（参数快照 + 统计结果）

CSV 使用 utf-8-sig 编码，Excel 直接打开不乱码。
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .counter import EntryEvent, EntryState


class FlowLogger:
    """客流数据的记录器：顺序写入，close() 时统一收尾。"""

    EVENT_FIELDS = [
        "frame_index", "timestamp_ms", "track_id", "cls_id", "class_name",
        "category", "px", "py", "person_total", "vehicle_total", "total",
    ]
    FRAME_FIELDS = [
        "frame_index", "timestamp_ms", "person_in_frame", "vehicle_in_frame",
        "person_total", "vehicle_total", "total", "fps",
    ]

    def __init__(
        self,
        output_dir: str,
        save_csv: bool = True,
        log_interval: int = 30,
        level: str = "INFO",
        console: bool = True,
        file: bool = True,
    ):
        """output_dir 为本次运行的目录（由 Pipeline 按时间戳创建）。"""
        self.run_dir = Path(output_dir)
        self.logs_dir = self.run_dir / "logs"
        self.reports_dir = self.run_dir / "reports"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.save_csv = bool(save_csv)
        self.log_interval = int(log_interval)
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._event_fp = None
        self._event_writer = None
        self._frame_fp = None
        self._frame_writer = None
        if self.save_csv:
            self._event_fp = open(self.logs_dir / f"events_{self.stamp}.csv", "w",
                                  newline="", encoding="utf-8-sig")
            self._event_writer = csv.DictWriter(self._event_fp, fieldnames=self.EVENT_FIELDS)
            self._event_writer.writeheader()

            self._frame_fp = open(self.logs_dir / f"frames_{self.stamp}.csv", "w",
                                  newline="", encoding="utf-8-sig")
            self._frame_writer = csv.DictWriter(self._frame_fp, fieldnames=self.FRAME_FIELDS)
            self._frame_writer.writeheader()

        # ---- 文本日志 ----
        self.logger = logging.getLogger(f"pedestrian_flow.{self.stamp}")
        self.logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
        self.logger.propagate = False
        self.logger.handlers.clear()

        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        if console:
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            self.logger.addHandler(sh)
        if file:
            fh = logging.FileHandler(self.logs_dir / f"run_{self.stamp}.log", encoding="utf-8")
            fh.setFormatter(fmt)
            self.logger.addHandler(fh)

        self.event_count = 0
        self.frame_rows = 0

    # ------------------------------------------------------------------ 写入
    def log_event(self, event: EntryEvent, state: EntryState) -> None:
        """记录一次"新目标进入"事件。"""
        self.event_count += 1
        if self._event_writer is None:
            return
        try:
            self._event_writer.writerow({
                "frame_index": event.frame_index,
                "timestamp_ms": event.timestamp_ms,
                "track_id": event.track_id,
                "cls_id": event.cls_id,
                "class_name": event.class_name,
                "category": event.category,
                "px": round(float(event.point[0]), 1),
                "py": round(float(event.point[1]), 1),
                "person_total": event.person_total,
                "vehicle_total": event.vehicle_total,
                "total": event.total,
            })
            self._event_fp.flush()      # 逐条落盘，进程被 Ctrl+C 打断也不丢
        except OSError as exc:
            raise IOError(f"写入事件 CSV 失败（磁盘满或文件被占用）：{exc}") from exc

    def log_frame(self, frame_index: int, timestamp_ms: int, person_in_frame: int,
                  vehicle_in_frame: int, state: EntryState, fps: float) -> None:
        """记录逐帧统计（由调用方按 log_interval 控制频率）。"""
        if self._frame_writer is None:
            return
        if self.log_interval > 0 and frame_index % self.log_interval != 0:
            return
        self.frame_rows += 1
        self._frame_writer.writerow({
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "person_in_frame": person_in_frame,
            "vehicle_in_frame": vehicle_in_frame,
            "person_total": state.person_count,
            "vehicle_total": state.vehicle_count,
            "total": state.total,
            "fps": round(float(fps), 2),
        })

    def log_line(self, level: int, message: str) -> None:
        """写文本日志，同时输出到控制台。"""
        self.logger.log(level, message)

    def info(self, message: str) -> None:
        self.log_line(logging.INFO, message)

    def warning(self, message: str) -> None:
        self.log_line(logging.WARNING, message)

    # ------------------------------------------------------------------ 收尾
    def save_summary(self, config: Dict, state: EntryState, elapsed: float,
                     fps: float, extra: Optional[Dict] = None) -> Path:
        """保存运行汇总 JSON，返回文件路径。"""
        data = {
            "person_count": state.person_count,
            "vehicle_count": state.vehicle_count,
            "total_count": state.total,
            "class_counts": dict(state.class_counts),
            "total_frames": state.frame_index + 1,
            "elapsed_sec": round(float(elapsed), 2),
            "avg_fps": round(float(fps), 2),
            "events": self.event_count,
            "start_time": self.stamp,
            "end_time": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config": config,
        }
        if extra:
            data.update(extra)
        path = self.reports_dir / f"summary_{self.stamp}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def close(self) -> None:
        """刷新并关闭所有文件句柄。"""
        for fp in (self._event_fp, self._frame_fp):
            if fp is not None and not fp.closed:
                fp.flush()
                fp.close()
        self._event_fp = self._frame_fp = None
        self._event_writer = self._frame_writer = None

    def __enter__(self) -> "FlowLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
