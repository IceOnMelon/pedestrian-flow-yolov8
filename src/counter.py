"""计数模块：把追踪轨迹换算成「行人 / 车辆」统计数量。

本模块提供两种计数器：

1. ``EntryCounter``（当前主流程使用）
   统计「首次进入统计区域」的目标：每条轨迹只计一次，并用「轨迹 ID +
   空间/时间近邻匹配」抑制 ByteTrack 断轨后换 ID 造成的重复计数。
   适合课程设计里"走进画面的算一个、不能重复计算"的需求。

2. ``LineCounter``（保留的历史实现，可选）
   经典越线计数：脚点从计数线一侧穿到另一侧时计一次，区分进/出。
   它的几何算法完整保留，便于对比实验或扩展成"越线 + 区域"双模式。

方向约定（LineCounter，务必与 README 第 7.4 节一致）：
    沿 A->B 方向看，脚点从「左侧」穿到「右侧」= in；反之为 out。
    对水平线 A(0,360) B(1280,360)：画面下方(y>360)为侧正，从上方走到下方 = in。
"""

from __future__ import annotations

import math
from collections import Counter as _ClassVotes
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .classes import (
    CATEGORIES,
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    DEFAULT_CLASSES,
    category_of,
    class_name,
    class_name_cn,
)
from .tracker import Track
from .utils import (
    Line,
    Point,
    Rect,
    iou_xyxy,
    is_finite_point,
    point_in_rect,
    segment_intersection,
)

CANON_IN = "in"
CANON_OUT = "out"


@dataclass
class CounterState:
    """计数器的对外状态快照，供可视化与日志模块读取。"""

    total_in: int = 0
    total_out: int = 0
    frame_index: int = 0

    @property
    def occupancy(self) -> int:
        """当前在场人数（进 - 出，不会小于 0）。"""
        return max(0, self.total_in - self.total_out)

    @property
    def total(self) -> int:
        """累计通过人次。"""
        return self.total_in + self.total_out

    def to_dict(self) -> dict:
        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "occupancy": self.occupancy,
            "total": self.total,
            "frame_index": self.frame_index,
        }


@dataclass
class CrossEvent:
    """一次越线事件。"""

    track_id: int
    direction: str        # "in" / "out"
    frame_index: int
    point: Point
    timestamp_ms: int

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "direction": self.direction,
            "frame_index": self.frame_index,
            "point": list(self.point),
            "timestamp_ms": self.timestamp_ms,
        }


class LineCounter:
    """基于计数线的双向客流统计器。"""

    def __init__(
        self,
        line: Tuple[float, float, float, float],
        count_mode: str = "both",
        positive_label: str = "in",
        negative_label: str = "out",
        min_displacement: float = 4.0,
        cooldown: int = 15,
        fps: float = 25.0,
    ):
        """line: (x1, y1, x2, y2)；count_mode: both / in / out。"""
        if len(tuple(line)) != 4:
            raise ValueError(f"计数线需要 4 个坐标，实际 {line!r}")
        x1, y1, x2, y2 = (float(v) for v in line)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"计数线坐标非法（NaN/inf）：{line!r}")
        if (x1, y1) == (x2, y2):
            raise ValueError(f"计数线两端点重合，无法确定直线：{line!r}")
        if count_mode not in ("both", "in", "out"):
            raise ValueError(f"count_mode 只能是 both/in/out，当前 {count_mode!r}")
        if min_displacement < 0:
            raise ValueError("min_displacement 不能为负")
        if cooldown < 0:
            raise ValueError("cooldown 不能为负")

        self.line: Line = (x1, y1, x2, y2)
        self.count_mode = count_mode
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.min_displacement = float(min_displacement)
        self.cooldown = int(cooldown)
        self.fps = float(fps) if fps and fps > 0 else 25.0

        self._state = CounterState()
        self._sides: Dict[int, float] = {}        # track_id -> 上一帧侧别（叉积符号）
        self._points: Dict[int, Point] = {}       # track_id -> 上一帧脚点
        self._last_seen: Dict[int, int] = {}      # track_id -> 最后出现帧号
        self._last_count: Dict[int, int] = {}     # track_id -> 最后一次计数帧号

    # ------------------------------------------------------------------ 对外接口
    def set_fps(self, fps: float) -> None:
        """由 Pipeline 注入源视频帧率，用于换算事件时间戳。"""
        if fps and fps > 0:
            self.fps = float(fps)

    def update(self, tracks: List[Track], frame_index: int) -> List[CrossEvent]:
        """更新所有轨迹的越线状态，返回本帧新产生的越线事件。"""
        events: List[CrossEvent] = []
        if not tracks:
            self._state.frame_index = int(frame_index)
            self._cleanup(int(frame_index))
            return events

        for track in tracks:
            event = self._update_one(track, int(frame_index))
            if event is not None:
                events.append(event)

        self._state.frame_index = int(frame_index)
        self._cleanup(int(frame_index))
        return events

    def state(self) -> CounterState:
        return CounterState(
            total_in=self._state.total_in,
            total_out=self._state.total_out,
            frame_index=self._state.frame_index,
        )

    def reset(self) -> None:
        """重置计数与轨迹侧别缓存。"""
        self._state = CounterState()
        self._sides.clear()
        self._points.clear()
        self._last_seen.clear()
        self._last_count.clear()

    # ------------------------------------------------------------------ 单条轨迹
    def _update_one(self, track: Track, frame_index: int) -> Optional[CrossEvent]:
        tid = getattr(track, "track_id", None)
        if not isinstance(tid, int) or tid < 0:
            return None

        center = track.center
        if not is_finite_point(center):
            # 坐标非法：丢弃该轨迹的缓存，避免脏数据延续到下一帧
            self._drop(tid)
            return None

        center = (float(center[0]), float(center[1]))
        self._last_seen[tid] = frame_index
        side = self._side(center, self.line)

        prev_side = self._sides.get(tid)
        if prev_side is None:
            # 首次出现：只记录状态，不计数（没有前一帧无法判断方向）
            self._sides[tid] = side
            self._points[tid] = center
            return None

        if side == 0.0 or prev_side == 0.0:
            # 恰好落在线上或刚从线上离开：等下一帧再判，避免在线上反复触发
            self._sides[tid] = side if side != 0.0 else prev_side
            self._points[tid] = center
            return None

        if (prev_side > 0) == (side > 0):
            # 同一侧：正常移动，更新状态
            self._sides[tid] = side
            self._points[tid] = center
            return None

        # ---- 跨越计数线 ----
        prev_point = self._points.get(tid, center)
        if math.dist(prev_point, center) < self.min_displacement:
            # 位移过小视为检测框抖动：不更新历史点，让真实慢速移动在后续帧累积位移
            return None

        direction = self._judge_direction(prev_side, side)
        self._sides[tid] = side
        self._points[tid] = center
        if direction is None:
            return None

        last = self._last_count.get(tid)
        if last is not None and frame_index - last < self.cooldown:
            # 冷却期内重复穿越：视为抖动/折返，不计入
            return None

        if not self._mode_allows(direction):
            return None

        point = segment_intersection(prev_point, center, self.line[:2], self.line[2:]) or center
        self._last_count[tid] = frame_index
        if direction == CANON_IN:
            self._state.total_in += 1
        else:
            self._state.total_out += 1

        return CrossEvent(
            track_id=tid,
            direction=direction,
            frame_index=frame_index,
            point=point,
            timestamp_ms=int(round(frame_index / self.fps * 1000)),
        )

    # ------------------------------------------------------------------ 内部工具
    @staticmethod
    def _side(point: Point, line: Line) -> float:
        """返回点在计数线哪一侧（叉积符号）。"""
        ax, ay, bx, by = line
        px, py = point
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        # 把接近 0 的值归零，避免浮点误差把"在线上"判成某一侧
        return 0.0 if abs(cross) < 1e-6 else cross

    def _judge_direction(self, prev_side: float, curr_side: float) -> Optional[str]:
        """根据侧别变化方向给出 in/out；未跨越或方向不明返回 None。"""
        if prev_side == 0.0 or curr_side == 0.0:
            return None
        if prev_side < 0 < curr_side:
            return CANON_IN
        if prev_side > 0 > curr_side:
            return CANON_OUT
        return None

    def _mode_allows(self, direction: str) -> bool:
        if self.count_mode == "both":
            return True
        return direction == self.count_mode

    def _drop(self, tid: int) -> None:
        self._sides.pop(tid, None)
        self._points.pop(tid, None)
        self._last_seen.pop(tid, None)

    def _cleanup(self, frame_index: int) -> None:
        """清理长时间未出现的轨迹，防止长期运行时字典无限增长。"""
        age_limit = max(300, self.cooldown * 20)
        stale = [tid for tid, seen in self._last_seen.items() if frame_index - seen > age_limit]
        for tid in stale:
            self._drop(tid)
            self._last_count.pop(tid, None)

    @property
    def labels(self) -> Tuple[str, str]:
        """(in 的显示名, out 的显示名)。"""
        return self.positive_label, self.negative_label

# ======================================================================
# 区域进入计数（当前主流程）
# ======================================================================


@dataclass
class EntryState:
    """进入统计的对外快照，供可视化与日志读取。"""

    counts: Dict[str, int] = field(
        default_factory=lambda: {CATEGORY_PERSON: 0, CATEGORY_VEHICLE: 0}
    )
    class_counts: Dict[str, int] = field(
        default_factory=lambda: {class_name(cid): 0 for cid in DEFAULT_CLASSES}
    )
    frame_index: int = 0

    @property
    def person_count(self) -> int:
        return int(self.counts.get(CATEGORY_PERSON, 0))

    @property
    def vehicle_count(self) -> int:
        return int(self.counts.get(CATEGORY_VEHICLE, 0))

    @property
    def total(self) -> int:
        """累计进入的目标总数（行人与车辆之和）。"""
        return sum(int(v) for v in self.counts.values())

    def count_of(self, category: str) -> int:
        return int(self.counts.get(category, 0))

    def to_dict(self) -> dict:
        return {
            "person_count": self.person_count,
            "vehicle_count": self.vehicle_count,
            "total": self.total,
            "class_counts": dict(self.class_counts),
            "frame_index": self.frame_index,
        }


@dataclass
class EntryEvent:
    """一次"新目标进入统计区域"事件。"""

    track_id: int
    cls_id: int
    category: str
    frame_index: int
    point: Point
    timestamp_ms: int
    person_total: int = 0
    vehicle_total: int = 0
    total: int = 0

    @property
    def class_name(self) -> str:
        return class_name(self.cls_id)

    @property
    def class_name_cn(self) -> str:
        return class_name_cn(self.cls_id)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "cls_id": self.cls_id,
            "class_name": self.class_name,
            "category": self.category,
            "frame_index": self.frame_index,
            "point": list(self.point),
            "timestamp_ms": self.timestamp_ms,
            "person_total": self.person_total,
            "vehicle_total": self.vehicle_total,
            "total": self.total,
        }


@dataclass
class _CountedObject:
    """已计数目标的身份记录，用于跨 ID 去重。

    同一个物理目标在 ByteTrack 断轨后可能获得新 ID；只要新轨迹出现在
    旧轨迹最后一次位置的附近且时间间隔足够短，就把它映射到同一个对象，
    不再重复累计。``track_ids`` 记录所有被合并进来的轨迹 ID，便于排查。
    """

    object_id: int
    category: str
    cls_id: int
    center: Point
    bbox: Tuple[float, float, float, float]
    height: float
    first_frame: int
    last_frame: int
    track_ids: Set[int] = field(default_factory=set)

    def update(self, track: Track, frame_index: int) -> None:
        self.center = track.center
        self.bbox = tuple(float(v) for v in track.xyxy)
        self.height = track.height
        self.last_frame = int(frame_index)


class EntryCounter:
    """统计「首次进入画面/统计区域」的行人与车辆，同一目标只计一次。

    计数条件（三个同时满足才计一次）：
    1. 轨迹已连续出现 ``min_hits`` 帧（过滤偶发误检）；
    2. 脚点落在 ``roi`` 内（roi=None 表示整帧）；
    3. 该轨迹 ID 没有被计过，且不与最近计过的同类别目标空间重叠
       （抑制断轨换 ID 造成的重复计数）。

    去重逻辑不依赖外观特征（ReID），只用「上一次位置 + 时间间隔」：
    ByteTrack 断轨后重新出现的框，通常在原框附近，且间隔只有几帧到
    一两秒；而真正的新目标进入位置通常离已计目标更远，因此可以区分。
    """

    def __init__(
        self,
        roi: Optional[Rect] = None,
        min_hits: int = 3,
        dedupe_window_sec: float = 0.5,
        dedupe_iou: float = 0.2,
        dedupe_distance_ratio: float = 0.3,
        fps: float = 25.0,
        categories: Iterable[str] = CATEGORIES,
    ):
        """roi: (x1,y1,x2,y2) 像素；None 表示整帧；fps 用于把秒换算成帧。"""
        if roi is not None:
            if len(tuple(roi)) != 4:
                raise ValueError(f"统计区域需要 4 个坐标，实际 {roi!r}")
            x1, y1, x2, y2 = (float(v) for v in roi)
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                raise ValueError(f"统计区域坐标非法（NaN/inf）：{roi!r}")
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"统计区域必须满足 x2>x1 且 y2>y1：{roi!r}")
            self.roi: Optional[Rect] = (x1, y1, x2, y2)
        else:
            self.roi = None

        if int(min_hits) < 1:
            raise ValueError("min_hits 必须 >= 1")
        if float(dedupe_window_sec) < 0:
            raise ValueError("dedupe_window_sec 不能为负")
        if not 0.0 <= float(dedupe_iou) <= 1.0:
            raise ValueError("dedupe_iou 必须在 [0,1] 内")
        if float(dedupe_distance_ratio) < 0:
            raise ValueError("dedupe_distance_ratio 不能为负")

        self.min_hits = int(min_hits)
        self.dedupe_iou = float(dedupe_iou)
        self.dedupe_distance_ratio = float(dedupe_distance_ratio)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.dedupe_window_sec = float(dedupe_window_sec)
        self.dedupe_window_frames = max(0, int(round(self.dedupe_window_sec * self.fps)))
        self.categories = tuple(categories)

        self._state = EntryState()
        self._objects: Dict[int, _CountedObject] = {}   # 任意 track_id -> 已计数对象
        self._class_votes: Dict[int, _ClassVotes] = {}  # 未计数轨迹的类别投票
        self._next_object_id = 1

    # ------------------------------------------------------------------ 对外接口
    def set_fps(self, fps: float) -> None:
        """由 Pipeline 注入源视频帧率，用于换算时间窗口与事件时间戳。"""
        if fps and fps > 0:
            self.fps = float(fps)
            self.dedupe_window_frames = max(0, int(round(self.dedupe_window_sec * self.fps)))

    def update(self, tracks: List[Track], frame_index: int) -> List[EntryEvent]:
        """处理一帧的所有轨迹，返回本帧新产生的进入事件。"""
        events: List[EntryEvent] = []
        frame_index = int(frame_index)

        for track in tracks:
            event = self._update_one(track, frame_index)
            if event is not None:
                events.append(event)

        self._state.frame_index = frame_index
        return events

    def state(self) -> EntryState:
        """返回状态副本，避免可视化/日志意外修改计数器内部数据。"""
        return EntryState(
            counts=dict(self._state.counts),
            class_counts=dict(self._state.class_counts),
            frame_index=self._state.frame_index,
        )

    def reset(self) -> None:
        self._state = EntryState()
        self._objects.clear()
        self._class_votes.clear()
        self._next_object_id = 1

    # ------------------------------------------------------------------ 单条轨迹
    def _update_one(self, track: Track, frame_index: int) -> Optional[EntryEvent]:
        tid = getattr(track, "track_id", None)
        if not isinstance(tid, int) or tid < 0:
            return None

        center = track.center
        if not is_finite_point(center):
            return None

        obj = self._objects.get(tid)
        if obj is not None:
            # 已计数（或已判定为某个已计数对象的别名）：只刷新位置，绝不重复累计
            obj.update(track, frame_index)
            return None

        # 未计数：先累计类别投票，等轨迹稳定后再决定它属于行人还是车辆
        votes = self._class_votes.setdefault(tid, _ClassVotes())
        votes[int(track.cls_id)] += 1

        if track.age < self.min_hits:
            return None
        if not point_in_rect(center, self.roi):
            return None

        best_cls = votes.most_common(1)[0][0]
        best_category = category_of(best_cls)
        if best_category not in self.categories:
            return None

        # 断轨换 ID 去重：与最近计过的同类别目标比对
        matched = self._find_match(track, best_category, frame_index)
        if matched is not None:
            matched.update(track, frame_index)
            matched.track_ids.add(tid)
            self._objects[tid] = matched
            return None

        obj = _CountedObject(
            object_id=self._next_object_id,
            category=best_category,
            cls_id=int(best_cls),
            center=center,
            bbox=tuple(float(v) for v in track.xyxy),
            height=track.height,
            first_frame=frame_index,
            last_frame=frame_index,
            track_ids={tid},
        )
        self._next_object_id += 1
        self._objects[tid] = obj

        self._state.counts[best_category] = self._state.counts.get(best_category, 0) + 1
        name = class_name(best_cls)
        self._state.class_counts[name] = self._state.class_counts.get(name, 0) + 1

        return EntryEvent(
            track_id=tid,
            cls_id=int(best_cls),
            category=best_category,
            frame_index=frame_index,
            point=(float(center[0]), float(center[1])),
            timestamp_ms=int(round(frame_index / self.fps * 1000)),
            person_total=self._state.person_count,
            vehicle_total=self._state.vehicle_count,
            total=self._state.total,
        )

    def _find_match(
        self, track: Track, category: str, frame_index: int
    ) -> Optional[_CountedObject]:
        """在最近计过的同类别目标中找"同一个物理目标"（断轨场景）。"""
        if self.dedupe_window_frames <= 0:
            return None

        best: Optional[_CountedObject] = None
        best_score = -1.0
        track_h = max(track.height, 1.0)
        for obj in self._objects.values():
            if obj.category != category:
                continue
            gap = frame_index - obj.last_frame
            if gap < 0 or gap > self.dedupe_window_frames:
                continue

            iou = iou_xyxy(track.xyxy, obj.bbox)
            dx = track.center[0] - obj.center[0]
            dy = track.center[1] - obj.center[1]
            dist = math.hypot(dx, dy)
            ref_h = max(track_h, obj.height, 1.0)
            distance_ok = dist <= self.dedupe_distance_ratio * ref_h

            if gap == 0:
                # 两个目标在本帧同时出现：只有检测框高度重叠才可能是重复框，
                # 不能仅凭"离得近"合并，否则并排走/并排开的两类目标会被漏计。
                if iou < 0.5:
                    continue
            elif iou < self.dedupe_iou and not distance_ok:
                continue

            # 重叠越多、距离越近，越可能是同一个目标
            score = max(iou, 0.0) + (1.0 - min(1.0, dist / (self.dedupe_distance_ratio * ref_h + 1e-9))) * 0.5
            if score > best_score:
                best = obj
                best_score = score
        return best

    # ------------------------------------------------------------------ 诊断
    @property
    def counted_ids(self) -> List[int]:
        """所有已计数轨迹 ID（含被合并的断轨别名）。"""
        return sorted(self._objects.keys())

    @property
    def unique_object_count(self) -> int:
        """去重后的物理目标数量（按对象记录计，不受别名影响）。"""
        return len({id(o) for o in self._objects.values()})
