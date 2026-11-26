"""日志与存储模块：事件日志、逐帧明细、汇总报表。

输出物：
- logs/run_YYYYmmdd_HHMMSS.log   运行日志（文本，便于排查）
- logs/events_*.csv              越线事件明细（一次穿越一行）
- logs/frames_*.csv              逐帧明细（可按 log_interval 抽样）
- reports/summary_*.json         运行汇总（参数快照 + 统计结果）
"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .counter import CounterState, CrossEvent
from .tracker import Track


class FlowLogger:
    """客流数据的记录器：线程内顺序写入，close() 时统一落盘收尾。"""

    EVENT_FIELDS = [
        "frame_index", "timestamp_ms", "track_id",
        "x1", "y1", "x2", "y2", "conf", "direction",
        "total_in", "total_out", "occupancy",
    ]
    FRAME_FIELDS = [
        "frame_index", "timestamp_ms", "person_count",
        "total_in", "total_out", "occupancy", "fps",
    ]

    def __init__(self, output_dir: str, save_csv: bool = True, log_interval: int = 30):
        """自动创建 output_dir/{videos,logs,reports} 目录结构。"""
        raise NotImplementedError

    def log_event(self, event: CrossEvent, state: CounterState) -> None:
        """记录一次越线事件。"""
        raise NotImplementedError

    def log_frame(self, frame_index: int, timestamp_ms: int, person_count: int,
                  state: CounterState, fps: float) -> None:
        """记录逐帧统计（按 log_interval 抽样调用）。"""
        raise NotImplementedError

    def log_line(self, level: int, message: str) -> None:
        """写文本日志，同时输出到控制台。"""
        raise NotImplementedError

    def save_summary(self, config: Dict, state: CounterState, elapsed: float, fps: float) -> Path:
        """保存运行汇总 JSON，返回文件路径。"""
        raise NotImplementedError

    def close(self) -> None:
        """刷新并关闭所有文件句柄。"""
        raise NotImplementedError

    def __enter__(self) -> "FlowLogger":
        raise NotImplementedError

    def __exit__(self, exc_type, exc, tb) -> None:
        raise NotImplementedError
