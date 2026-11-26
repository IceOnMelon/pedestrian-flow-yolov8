"""计数模块：判定轨迹是否穿越计数线，累计进/出人数。

核心算法（每帧对每条轨迹执行）：
1. 取行人框底边中点 P_t（脚点），比检测框中心更接近"踩线"的真实位置；
2. 用向量叉积判断 P_{t-1} 与 P_t 位于计数线 AB 的哪一侧：
       cross(A, B, P) = (B.x-A.x)*(P.y-A.y) - (B.y-A.y)*(P.x-A.x)
   同号同侧，异号则说明两点跨越了直线；
3. 符号发生变化即判定为一次穿越，方向由符号变化的方向决定（对应 in / out）；
4. 用 min_displacement（位移下限）与 cooldown（重复计数保护帧数）
   抑制抖动、ID 跳变导致的重复计数。

方向约定（务必与 README 第 7.4 节一致）：
    沿 A->B 方向看，脚点从「左侧」穿到「右侧」= in；反之为 out。
    对水平线 A(0,360) B(1280,360)：画面下方(y>360)为侧正，从上方走到下方 = in。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .tracker import Track
from .utils import Line, Point, is_finite_point, segment_intersection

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
