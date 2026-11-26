"""可视化模块：把检测/追踪/统计结果绘制到帧上。

所有绘制只依赖传入的数据，不修改业务状态，保证「可视化」与「算法」解耦：
即使关闭显示或换用其它渲染方式（如 Web 前端），系统逻辑也不受影响。
"""

from typing import List, Optional

import numpy as np

from .counter import CounterState
from .tracker import Track


class Visualizer:
    """检测框、轨迹尾迹、计数线与人流量 HUD 的绘制器。"""

    def __init__(
        self,
        line: Optional[tuple] = None,
        draw_track_id: bool = True,
        draw_trail: bool = True,
        line_color=(0, 255, 255),
        color_in=(0, 200, 0),
        color_out=(0, 0, 255),
        font_scale: float = 0.5,
    ):
        raise NotImplementedError

    def draw_tracks(self, frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """画检测框、track_id、置信度与历史轨迹线。"""
        raise NotImplementedError

    def draw_line(self, frame: np.ndarray) -> np.ndarray:
        """画计数线及其 in/out 方向标注。"""
        raise NotImplementedError

    def draw_hud(self, frame: np.ndarray, state: CounterState, fps: float) -> np.ndarray:
        """画左上角信息面板：进/出/在场人数、FPS、帧号。"""
        raise NotImplementedError

    def render(self, frame: np.ndarray, tracks: List[Track], state: CounterState, fps: float) -> np.ndarray:
        """组合绘制入口，Pipeline 只需调用这一个方法。"""
        raise NotImplementedError

    @staticmethod
    def put_text_cn(frame: np.ndarray, text: str, org: tuple, color=(255, 255, 255), size: int = 18) -> np.ndarray:
        """支持中文的文本绘制（OpenCV putText 不支持中文，需借助 PIL）。"""
        raise NotImplementedError
