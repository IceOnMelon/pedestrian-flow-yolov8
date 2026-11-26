"""工具模块：几何计算、参数解析、FPS 统计等与业务无关的纯函数。

本模块不依赖项目内其它模块，可被任意模块安全导入。
所有函数遵守 docs/数据契约.md 的坐标约定：原点左上、x 向右、y 向下、单位像素。
"""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

Point = Tuple[float, float]
Line = Tuple[float, float, float, float]

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v")


def ensure_dir(path: str | Path) -> str:
    """确保目录存在（递归创建），返回路径字符串。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def parse_line(text: str) -> Line:
    """解析 "x1,y1,x2,y2" 形式的计数线参数。

    Raises:
        ValueError: 字段数不是 4、无法转 float、或两端点重合（无法确定直线）。
    """
    parts = [s.strip() for s in str(text).split(",")]
    if len(parts) != 4:
        raise ValueError(f"计数线需要 4 个数字 x1,y1,x2,y2，实际收到 {len(parts)} 个：{text!r}")
    try:
        x1, y1, x2, y2 = (float(v) for v in parts)
    except ValueError as exc:
        raise ValueError(f"计数线坐标必须是数字：{text!r}") from exc
    if (x1, y1) == (x2, y2):
        raise ValueError(f"计数线两端点重合，无法确定直线：{text!r}")
    return x1, y1, x2, y2


def point_side(point: Point, line: Line) -> float:
    """点相对直线的叉积值：正负表示两侧，0 表示在线上。

    约定（与 LineCounter 一致）：
        cross = (B.x-A.x)*(P.y-A.y) - (B.y-A.y)*(P.x-A.x)
    """
    ax, ay, bx, by = line
    px, py = point
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def segment_intersection(p1: Point, p2: Point, q1: Point, q2: Point) -> Optional[Point]:
    """线段 p1p2 与线段 q1q2 的交点，无交点返回 None。

    用于计算行人脚点前后连线与计数线的交点，作为越线的精确位置；
    平行或不相交时返回 None，由调用方退化为使用当前脚点。
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if not (-0.01 <= t <= 1.01 and -0.01 <= u <= 1.01):
        return None

    return x1 + t * (x2 - x1), y1 + t * (y2 - y1)


def is_video_file(path: str | Path) -> bool:
    """按扩展名判断是否为支持的视频文件（不检查文件是否存在）。"""
    return Path(str(path)).suffix.lower() in VIDEO_EXTS


def is_finite_point(point: Point) -> bool:
    """坐标是否合法（非 NaN / inf）。"""
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError, IndexError):
        return False
    return math.isfinite(x) and math.isfinite(y)


class FPSCounter:
    """滑动窗口 FPS 统计，避免单帧抖动造成读数跳变。"""

    def __init__(self, window: int = 30):
        if window < 1:
            raise ValueError("window 必须为正整数")
        self._window = window
        self._stamps: deque[float] = deque(maxlen=window)

    def update(self) -> float:
        """每处理一帧调用一次，返回当前平均 FPS（样本不足 2 个时返回 0）。"""
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        self._stamps.clear()

    @property
    def window(self) -> int:
        return self._window
