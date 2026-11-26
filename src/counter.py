"""计数模块：判定轨迹是否穿越计数线，累计进/出人数。

核心算法（每帧对每条轨迹执行）：
1. 取行人框底边中点 P_t（脚点），比检测框中心更接近"踩线"的真实位置；
2. 用向量叉积判断 P_{t-1} 与 P_t 位于计数线 AB 的哪一侧：
       cross(A, B, P) = (B.x-A.x)*(P.y-A.y) - (B.y-A.y)*(P.x-A.x)
   同号同侧，异号则说明两点跨越了直线；
3. 符号发生变化即判定为一次穿越，方向由符号变化的方向决定（对应 in / out）；
4. 用 min_displacement（位移下限）与 cooldown（重复计数保护帧数）
   抑制抖动、ID 跳变导致的重复计数。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .tracker import Track

Point = Tuple[float, float]


@dataclass
class CounterState:
    """计数器的对外状态快照，供可视化与日志模块读取。"""

    total_in: int = 0
    total_out: int = 0
    frame_index: int = 0

    @property
    def occupancy(self) -> int:
        """当前在场人数（进 - 出，不会小于 0）。"""
        raise NotImplementedError

    @property
    def total(self) -> int:
        """累计通过人次。"""
        raise NotImplementedError


@dataclass
class CrossEvent:
    """一次越线事件。"""

    track_id: int
    direction: str        # "in" / "out"
    frame_index: int
    point: Point
    timestamp_ms: int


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
    ):
        """line: (x1, y1, x2, y2)；count_mode: both / in / out。"""
        raise NotImplementedError

    def update(self, tracks: List[Track], frame_index: int) -> List[CrossEvent]:
        """更新所有轨迹的越线状态，返回本帧新产生的越线事件。"""
        raise NotImplementedError

    def state(self) -> CounterState:
        raise NotImplementedError

    def reset(self) -> None:
        """重置计数与轨迹侧别缓存。"""
        raise NotImplementedError

    # ---------- 内部工具方法（便于单元测试单独覆盖） ----------
    @staticmethod
    def _side(point: Point, line: Tuple[float, float, float, float]) -> float:
        """返回点在计数线哪一侧（叉积符号）。"""
        raise NotImplementedError

    def _judge_direction(self, prev_side: float, curr_side: float) -> Optional[str]:
        """根据侧别变化方向给出 in/out；未跨越返回 None。"""
        raise NotImplementedError
