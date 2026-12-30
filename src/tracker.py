"""追踪模块：基于 ByteTrack 为每帧目标分配稳定 track_id。

ByteTrack 的核心是「二次匹配」：先用高分框匹配已有轨迹，
再用低分框与未匹配轨迹做 IoU 关联，从而在遮挡、模糊时仍保持 ID 不变。
本项目直接复用 ultralytics 内置的 ByteTrack 实现（tracker=bytetrack.yaml），
本类负责：状态持久化、轨迹缓存、按 ID 提供历史中心点（供计数与轨迹绘制）。

支持多类别：同一个 ByteTrack 实例同时追踪行人、小汽车、摩托车、公交车等，
每条 Track 保留自己的 cls_id，计数模块据此区分行人与车辆。

字段与坐标约定见 docs/数据契约.md 第 3.2 节：
    Track.center 固定为「框底边中点」(脚点)。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .classes import category_of, class_name, class_name_cn

Point = Tuple[float, float]


@dataclass
class Track:
    """一条轨迹在当前帧的快照。"""

    track_id: int
    xyxy: tuple
    conf: float
    cls_id: int = 0
    age: int = 0
    history: Deque[Point] = field(default_factory=lambda: deque(maxlen=30))

    def __post_init__(self) -> None:
        self.track_id = int(self.track_id)
        self.xyxy = tuple(float(v) for v in self.xyxy)
        self.conf = float(self.conf)

    @property
    def center(self) -> Point:
        """框底边中点（脚点），作为"人踩线的位置"参与越线判定。"""
        x1, _, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, y2

    @property
    def width(self) -> float:
        return max(0.0, self.xyxy[2] - self.xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.xyxy[3] - self.xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def class_name(self) -> str:
        return class_name(self.cls_id)

    @property
    def class_name_cn(self) -> str:
        return class_name_cn(self.cls_id)

    @property
    def category(self) -> str:
        """person / vehicle / other。"""
        return category_of(self.cls_id)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "xyxy": list(self.xyxy),
            "conf": self.conf,
            "cls_id": self.cls_id,
            "class_name": self.class_name,
            "category": self.category,
            "age": self.age,
            "center": list(self.center),
        }


class ByteTracker:
    """ByteTrack 追踪器封装（检测 + 关联一体化，内部复用 YOLO 模型）。"""

    def __init__(
        self,
        model,
        tracker_cfg: str = "bytetrack.yaml",
        persist: bool = True,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 1280,
        device: str = "cpu",
        classes: Optional[Sequence[int]] = (0,),
        trail_length: int = 30,
    ):
        self._model = model
        self.tracker_cfg = str(tracker_cfg)
        self.persist = bool(persist)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = int(device) if str(device).isdigit() else device
        self.classes = list(classes) if classes is not None else None
        self.trail_length = max(1, int(trail_length))

        self._history: Dict[int, Deque[Point]] = {}
        self._ages: Dict[int, int] = {}
        self._active: List[int] = []

    # ------------------------------------------------------------------ 主流程
    def update(self, frame: np.ndarray) -> List[Track]:
        """输入一帧，返回本帧所有活跃轨迹（已带 track_id）。"""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        results = self._model.track(
            source=frame,
            persist=self.persist,
            tracker=self.tracker_cfg,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            # 本帧没有成功分配的轨迹：历史保留，等 track_buffer 到期后由 ByteTrack 自行回收
            self._active = []
            return []

        ids = boxes.id.int().cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.int().cpu().numpy() if boxes.cls is not None else np.zeros(len(ids), dtype=int)

        tracks: List[Track] = []
        for tid, box, cf, cl in zip(ids, xyxy, confs, clss):
            tid = int(tid)
            if tid < 0:
                continue
            history = self._history.setdefault(tid, deque(maxlen=self.trail_length))
            age = self._ages.get(tid, 0) + 1
            self._ages[tid] = age

            track = Track(track_id=tid, xyxy=tuple(box), conf=float(cf), cls_id=int(cl), age=age, history=history)
            cx, cy = track.center
            if math.isfinite(cx) and math.isfinite(cy):
                history.append((cx, cy))
                tracks.append(track)

        self._active = [t.track_id for t in tracks]
        return tracks

    def get_history(self, track_id: int) -> List[Point]:
        """取某条轨迹的历史中心点序列。"""
        return list(self._history.get(track_id, ()))

    def reset(self) -> None:
        """清空追踪状态（切换视频源时调用）。"""
        self._history.clear()
        self._ages.clear()
        self._active = []
        # ultralytics 把每条流的 tracker 缓存在 predictor 上，切源时必须一起重置
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            try:
                predictor.trackers = []
            except Exception:  # pragma: no cover - 不同版本内部结构可能变化
                pass

    @property
    def active_ids(self) -> List[int]:
        """当前帧仍存在的轨迹 ID 列表。"""
        return list(self._active)
