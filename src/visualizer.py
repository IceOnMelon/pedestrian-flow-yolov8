"""可视化模块：把检测/追踪/统计结果绘制到帧上。

所有绘制只依赖传入的数据，不修改业务状态，保证「可视化」与「算法」解耦：
即使关闭显示或换用其它渲染方式（如 Web 前端），系统逻辑也不受影响。

中文绘制说明：OpenCV 的 putText 不支持中文，这里用 PIL 渲染；
找不到中文字体时自动退化为英文标签，不会因为字体缺失而崩溃。
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .counter import CounterState
from .tracker import Track

# 常见中文字体候选（Windows / Linux）
_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)
_FONT_PATH: Optional[str] = None
_FONT_CHECKED = False
# 文字位图缓存：同一串文字只渲染一次，避免每帧做 PIL<->ndarray 全图转换
_TEXT_CACHE: dict = {}
_TEXT_CACHE_LIMIT = 256


def _get_font_path() -> Optional[str]:
    global _FONT_PATH, _FONT_CHECKED
    if not _FONT_CHECKED:
        _FONT_CHECKED = True
        for path in _FONT_CANDIDATES:
            if os.path.isfile(path):
                _FONT_PATH = path
                break
    return _FONT_PATH


class Visualizer:
    """检测框、轨迹尾迹、计数线与人流量 HUD 的绘制器。"""

    def __init__(
        self,
        line: Optional[Tuple[float, float, float, float]] = None,
        draw_track_id: bool = True,
        draw_trail: bool = True,
        line_color=(0, 255, 255),
        color_in=(0, 200, 0),
        color_out=(0, 0, 255),
        font_scale: float = 0.5,
        labels: Tuple[str, str] = ("进", "出"),
    ):
        self.line = tuple(line) if line else None
        self.draw_track_id = bool(draw_track_id)
        self.draw_trail = bool(draw_trail)
        self.line_color = tuple(int(c) for c in line_color)
        self.color_in = tuple(int(c) for c in color_in)
        self.color_out = tuple(int(c) for c in color_out)
        self.font_scale = float(font_scale)
        self.labels = labels

    # ------------------------------------------------------------------ 绘制
    def draw_tracks(self, frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """画检测框、track_id、置信度与历史轨迹线。"""
        for t in tracks:
            x1, y1, x2, y2 = (int(round(v)) for v in t.xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.color_in, 2)

            if self.draw_trail and len(t.history) >= 2:
                pts = np.array([[int(round(x)), int(round(y))] for x, y in t.history], dtype=np.int32)
                cv2.polylines(frame, [pts], isClosed=False, color=self.line_color, thickness=1)

            cx, cy = t.center
            cv2.circle(frame, (int(round(cx)), int(round(cy))), 3, self.color_out, -1)

            if self.draw_track_id:
                label = f"ID {t.track_id} {t.conf:.2f}"
                ty = max(14, y1 - 6)
                cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            self.font_scale, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            self.font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def draw_line(self, frame: np.ndarray) -> np.ndarray:
        """画计数线及其 in/out 方向标注。"""
        if not self.line:
            return frame
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in self.line)
        cv2.line(frame, (x1, y1), (x2, y2), self.line_color, 2)

        # 在线的两端各画一个小圆，方便确认方向（A -> B）
        cv2.circle(frame, (x1, y1), 5, self.line_color, -1)
        cv2.circle(frame, (x2, y2), 5, self.line_color, -1)

        in_label, out_label = self.labels
        self.put_text_cn(frame, f"A={in_label}", (max(2, x1 + 4), max(16, y1 - 8)), self.line_color)
        self.put_text_cn(frame, f"B={out_label}", (max(2, min(w - 60, x2 - 60)), min(h - 6, y2 + 20)),
                         self.line_color)
        return frame

    def draw_hud(self, frame: np.ndarray, state: CounterState, fps: float) -> np.ndarray:
        """画左上角信息面板：进/出/在场人数、FPS、帧号。"""
        in_label, out_label = self.labels
        lines = [
            f"{in_label}: {state.total_in}",
            f"{out_label}: {state.total_out}",
            f"在场: {state.occupancy}",
            f"FPS: {fps:.1f}",
            f"帧: {state.frame_index}",
        ]
        w = 150
        h = 22 * len(lines) + 18
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + w, 8 + h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        y = 38
        for i, text in enumerate(lines):
            color = self.color_in if i == 0 else (self.color_out if i == 1 else (255, 255, 255))
            self.put_text_cn(frame, text, (16, y), color, 18)
            y += 22
        return frame

    def render(self, frame: np.ndarray, tracks: List[Track], state: CounterState, fps: float) -> np.ndarray:
        """组合绘制入口，Pipeline 只需调用这一个方法。"""
        self.draw_line(frame)
        self.draw_tracks(frame, tracks)
        self.draw_hud(frame, state, fps)
        return frame

    # ------------------------------------------------------------------ 文本
    @staticmethod
    def put_text_cn(frame: np.ndarray, text: str, org: tuple, color=(255, 255, 255), size: int = 18) -> np.ndarray:
        """支持中文的文本绘制（OpenCV putText 不支持中文，需借助 PIL）。

        性能要点：把文字先渲染成带 alpha 的小图并缓存，再贴到帧上。
        直接对整帧做 PIL<->ndarray 转换会让每帧多花几十毫秒（实测 117fps -> 40fps）。
        """
        font_path = _get_font_path()
        if font_path is None:
            cv2.putText(frame, text, (org[0], org[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1, cv2.LINE_AA)
            return frame

        key = (text, size, tuple(int(c) for c in color))
        tile = _TEXT_CACHE.get(key)
        if tile is None:
            try:
                from PIL import Image, ImageDraw, ImageFont
            except ImportError:  # pragma: no cover
                cv2.putText(frame, text, (org[0], org[1]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1, cv2.LINE_AA)
                return frame

            font = ImageFont.truetype(font_path, size)
            bbox = font.getbbox(text)
            w = max(1, bbox[2] - bbox[0])
            h = max(1, bbox[3] - bbox[1])
            img = Image.new("RGBA", (w + 2, h + 4), (0, 0, 0, 0))
            ImageDraw.Draw(img).text(
                (1 - bbox[0], 2 - bbox[1]), text, font=font,
                fill=(int(color[2]), int(color[1]), int(color[0]), 255),
            )
            tile = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
            if len(_TEXT_CACHE) > _TEXT_CACHE_LIMIT:
                _TEXT_CACHE.clear()
            _TEXT_CACHE[key] = tile

        th, tw = tile.shape[:2]
        x, y = int(org[0]), int(org[1]) - th + 4      # org.y 按 OpenCV 基线理解
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(frame.shape[1], x + tw), min(frame.shape[0], y + th)
        if x1 <= x0 or y1 <= y0:
            return frame

        patch = tile[y0 - y:y1 - y, x0 - x:x1 - x]
        roi = frame[y0:y1, x0:x1]
        alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
        blended = patch[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        frame[y0:y1, x0:x1] = blended.astype(np.uint8)
        return frame
