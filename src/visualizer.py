"""可视化模块：把检测/追踪/统计结果绘制到帧上。

所有绘制只依赖传入的数据，不修改业务状态，保证「可视化」与「算法」解耦：
即使关闭显示或换用其它渲染方式（如 Web 前端），系统逻辑也不受影响。

绘制内容：
- 目标框（按类别着色）与 ID、中文类别名、置信度；
- 历史轨迹尾迹；
- 统计区域（ROI）边框与标题；
- 左上角 HUD：累计行人、累计车辆、合计、FPS、帧号；
- 新目标进入时的 "+1" 提示（保留约 0.6 秒）。

中文绘制说明：OpenCV 的 putText 不支持中文，这里用 PIL 渲染；
找不到中文字体时自动退化为英文标签，不会因为字体缺失而崩溃。
"""

from __future__ import annotations

import os
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .counter import EntryEvent, EntryState
from .tracker import Track
from .utils import Rect

# 常见中文字体候选（Windows / Linux / macOS）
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
_TEXT_CACHE_LIMIT = 512

# 类别配色（BGR）。行人用绿色，车辆用蓝/橙色系，便于一眼区分。
_CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 210, 0),        # person      绿
    1: (230, 200, 0),      # bicycle     青
    2: (255, 130, 0),      # car         蓝
    3: (0, 165, 255),      # motorcycle  橙
    5: (210, 0, 200),      # bus         紫
    7: (0, 90, 255),       # truck       深橙
}
_DEFAULT_COLOR = (200, 200, 200)


def _get_font_path() -> Optional[str]:
    global _FONT_PATH, _FONT_CHECKED
    if not _FONT_CHECKED:
        _FONT_CHECKED = True
        for path in _FONT_CANDIDATES:
            if os.path.isfile(path):
                _FONT_PATH = path
                break
    return _FONT_PATH


def class_color(cls_id: int) -> Tuple[int, int, int]:
    """类别 ID -> 框线颜色。"""
    return _CLASS_COLORS.get(int(cls_id), _DEFAULT_COLOR)


class Visualizer:
    """检测框、轨迹尾迹、统计区域与人车计数 HUD 的绘制器。"""

    def __init__(
        self,
        roi: Optional[Rect] = None,
        draw_track_id: bool = True,
        draw_trail: bool = True,
        draw_roi: bool = True,
        roi_color=(0, 255, 255),
        font_scale: float = 0.55,
        flash_frames: int = 35,
    ):
        self.roi = tuple(float(v) for v in roi) if roi else None
        self.draw_track_id = bool(draw_track_id)
        self.draw_trail = bool(draw_trail)
        self.show_roi = bool(draw_roi) and self.roi is not None
        self.roi_color = tuple(int(c) for c in roi_color)
        self.font_scale = float(font_scale)
        self.flash_frames = max(1, int(flash_frames))
        self._recent_events: Deque[Tuple[int, EntryEvent]] = deque()

    # ------------------------------------------------------------------ 绘制
    def draw_tracks(self, frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """画检测框、类别 + track_id + 置信度与历史轨迹线。"""
        for t in tracks:
            color = class_color(t.cls_id)
            x1, y1, x2, y2 = (int(round(v)) for v in t.xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            if self.draw_trail and len(t.history) >= 2:
                pts = np.array(
                    [[int(round(x)), int(round(y))] for x, y in t.history], dtype=np.int32
                )
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=1)

            cx, cy = t.center
            cv2.circle(frame, (int(round(cx)), int(round(cy))), 3, color, -1)

            if self.draw_track_id:
                label = f"ID{t.track_id} {t.class_name_cn} {t.conf:.2f}"
                ty = max(22, y1 - 8)
                tx = max(2, x1)
                self._text_shadow(frame, label, (tx, ty), color, 20)

        return frame

    def draw_roi(self, frame: np.ndarray) -> np.ndarray:
        """画统计区域：四角加粗 + 细边框 + 顶部标签。"""
        if not self.show_roi or self.roi is None:
            return frame

        x1, y1, x2, y2 = (int(round(v)) for v in self.roi)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), self.roi_color, 1)
        length = max(24, min(w, h) // 40)
        thickness = 4
        # 四个角画粗线，既能看清边界又不遮挡画面
        for (px, py, dx, dy) in (
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ):
            cv2.line(frame, (px, py), (px + dx * length, py), self.roi_color, thickness)
            cv2.line(frame, (px, py), (px, py + dy * length), self.roi_color, thickness)

        label = "统计区域"
        label_x = x1 + max(8, (x2 - x1) // 2 - 50)
        ty = max(26, y1 - 10)
        self._text_shadow(frame, label, (label_x, ty), self.roi_color, 22)
        return frame

    def draw_hud(self, frame: np.ndarray, state: EntryState, fps: float) -> np.ndarray:
        """画左上角信息面板：累计行人 / 累计车辆 / 合计 / FPS / 帧号。"""
        person = state.person_count
        vehicle = state.vehicle_count
        total = state.total

        lines = [
            (f"行人: {person}", (0, 210, 0), 26),
            (f"车辆: {vehicle}", (255, 130, 0), 26),
            (f"合计: {total}", (255, 255, 255), 24),
            (f"FPS: {fps:.1f}", (220, 220, 220), 18),
            (f"帧: {state.frame_index}", (220, 220, 220), 18),
        ]

        panel_w = 250
        panel_h = 24 + len(lines) * 34
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (110, 110, 110), 1)

        y = 42
        for text, color, size in lines:
            self._text_shadow(frame, text, (24, y), color, size)
            y += 34 if size >= 24 else 26

        # 类别细分（右下角小面板），便于课程报告截图展示
        breakdown = [
            f"小汽车 {state.class_counts.get('car', 0)}   摩托车 {state.class_counts.get('motorcycle', 0)}",
            f"公交车 {state.class_counts.get('bus', 0)}   卡车 {state.class_counts.get('truck', 0)}",
            f"自行车 {state.class_counts.get('bicycle', 0)}",
        ]
        bw = 310
        bh = 18 + len(breakdown) * 26
        bx = max(10, frame.shape[1] - bw - 12)
        by = max(10, frame.shape[0] - bh - 12)
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        yy = by + 24
        for line in breakdown:
            self._text_shadow(frame, line, (bx + 10, yy), (235, 235, 235), 18)
            yy += 26
        return frame

    def draw_events(
        self, frame: np.ndarray, events: Optional[List[EntryEvent]], frame_index: int
    ) -> np.ndarray:
        """画 "+1" 进入提示，并在屏幕上保留 flash_frames 帧。"""
        if events:
            for ev in events:
                self._recent_events.append((frame_index + self.flash_frames, ev))
        while self._recent_events and self._recent_events[0][0] < frame_index:
            self._recent_events.popleft()

        for idx, (until, ev) in enumerate(self._recent_events):
            color = class_color(ev.cls_id)
            text = f"+1 {ev.class_name_cn}"
            x = int(round(ev.point[0])) + 8
            # 同一帧有多个目标进入时纵向错开，避免 "+1" 叠在一起
            y = int(round(ev.point[1])) - 12 + (idx % 4) * 22
            # 越靠近消失时间越淡：用更暗的颜色模拟淡出
            remain = max(0, until - frame_index)
            if remain < self.flash_frames // 2:
                color = tuple(int(c * 0.6) for c in color)
            self._text_shadow(frame, text, (x, y), color, 24)
        return frame

    def render(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        state: EntryState,
        fps: float,
        events: Optional[List[EntryEvent]] = None,
    ) -> np.ndarray:
        """组合绘制入口，Pipeline 只需调用这一个方法。"""
        self.draw_roi(frame)
        self.draw_tracks(frame, tracks)
        self.draw_hud(frame, state, fps)
        self.draw_events(frame, events, state.frame_index)
        return frame

    # ------------------------------------------------------------------ 文本
    def _text_shadow(
        self, frame: np.ndarray, text: str, org: tuple, color, size: int = 20
    ) -> None:
        """先画一层深色阴影，再画彩色文字，保证在复杂路面上可读。"""
        x, y = int(org[0]), int(org[1])
        self.put_text_cn(frame, text, (x + 1, y + 1), (0, 0, 0), size)
        self.put_text_cn(frame, text, (x, y), color, size)

    @staticmethod
    def put_text_cn(
        frame: np.ndarray, text: str, org: tuple, color=(255, 255, 255), size: int = 18
    ) -> np.ndarray:
        """支持中文的文本绘制（OpenCV putText 不支持中文，需借助 PIL）。

        性能要点：把文字先渲染成带 alpha 的小图并缓存，再贴到帧上。
        直接对整帧做 PIL<->ndarray 转换会让每帧多花几十毫秒。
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
