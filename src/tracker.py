"""追踪模块：基于 ByteTrack 为每帧行人分配稳定 track_id。

ByteTrack 的核心是「二次匹配」：先用高分框匹配已有轨迹，
再用低分框与未匹配轨迹做 IoU 关联，从而在遮挡、模糊时仍保持 ID 不变。
本项目直接复用 ultralytics 内置的 ByteTrack 实现（tracker=bytetrack.yaml），
本类负责：状态持久化、轨迹缓存、按 ID 提供历史中心点（供计数与轨迹绘制）。
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np


@dataclass
class Track:
    """一条轨迹在当前帧的快照。"""

    track_id: int
    xyxy: tuple
    conf: float
    cls_id: int = 0
    age: int = 0                                        # 已存活帧数
    history: Deque[tuple] = field(default_factory=deque)  # 历史中心点，用于画轨迹

    @property
    def center(self) -> tuple:
        """框底边中点（脚点）。"""
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError


class ByteTracker:
    """ByteTrack 追踪器封装（检测 + 关联一体化，内部复用 YOLO 模型）。"""

    def __init__(
        self,
        model,
        tracker_cfg: str = "bytetrack.yaml",
        persist: bool = True,
        conf: float = 0.35,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str = "cpu",
        classes=(0,),
        trail_length: int = 30,
    ):
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> List[Track]:
        """输入一帧，返回本帧所有活跃轨迹（已带 track_id）。"""
        raise NotImplementedError

    def get_history(self, track_id: int) -> List[tuple]:
        """取某条轨迹的历史中心点序列。"""
        raise NotImplementedError

    def reset(self) -> None:
        """清空追踪状态（切换视频源时调用）。"""
        raise NotImplementedError

    @property
    def active_ids(self) -> List[int]:
        """当前帧仍存在的轨迹 ID 列表。"""
        raise NotImplementedError
