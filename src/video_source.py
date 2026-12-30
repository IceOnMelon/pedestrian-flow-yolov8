"""视频采集模块：读取本地视频文件，向上层提供「稳定尺寸 + 可控帧率」的帧迭代接口。

本系统只处理离线视频文件（不做摄像头/网络流），因此可以做几件实时流做不到的事：
- 预读总帧数与源帧率，向 UI/日志提供精确进度；
- 支持抽帧（skip_frames）与最大帧数限制，方便控制实验时长；
- 支持循环播放，便于长时间演示与压力测试。

设计要点：
- 用上下文管理器管理资源，避免 VideoCapture 句柄泄漏；
- 统一在此处做 resize，保证下游检测/计数使用的坐标系一致
  （计数线坐标基于「缩放后的尺寸」，这一点务必与配置保持一致）。
"""

from __future__ import annotations

import math
import os
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from .utils import VIDEO_EXTS


class VideoSource:
    """本地视频文件读取器：read() 返回 (是否成功, BGR 帧)。"""

    SUPPORTED_EXTS = VIDEO_EXTS

    def __init__(
        self,
        path: str,
        loop: bool = False,
        max_frames: int = 0,
        resize: Optional[Tuple[int, int]] = None,
        skip_frames: int = 0,
    ):
        """path: 视频文件路径；resize: (width, height)；max_frames: 0 表示全部。"""
        self._path = str(path)
        self._loop = bool(loop)
        self._max_frames = max(0, int(max_frames or 0))
        self._resize = (int(resize[0]), int(resize[1])) if resize else None
        self._skip = max(0, int(skip_frames or 0))
        if self._skip == 1:          # skip=1 与 skip=0 等价，归一化避免混淆
            self._skip = 0

        self._cap: Optional[cv2.VideoCapture] = None
        self._fps = 25.0
        self._size: Tuple[int, int] = (0, 0)
        self._native_size: Tuple[int, int] = (0, 0)
        self._frame_count = 0

        self._next_raw = 0        # 下一个待读取的原始帧序号
        self._emitted = 0         # 已向上层输出的帧数
        self._frame_index = -1    # 最近一次输出的源帧号

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> bool:
        """打开视频文件并校验可解码，失败抛出 FileNotFoundError / ValueError。"""
        if not os.path.isfile(self._path):
            raise FileNotFoundError(f"视频文件不存在：{self._path}")
        if os.path.splitext(self._path)[1].lower() not in self.SUPPORTED_EXTS:
            raise ValueError(f"不支持的视频格式：{self._path}（支持 {', '.join(self.SUPPORTED_EXTS)}）")

        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"OpenCV 无法打开视频（可能编码不支持，建议转为 H.264/MP4）：{self._path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if 0 < fps <= 240 else 25.0

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            cap.release()
            raise ValueError(f"无法读取视频分辨率：{self._path}")
        self._native_size = (w, h)
        self._size = self._resize if self._resize else (w, h)

        self._frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self._cap = cap
        self._next_raw = 0
        self._emitted = 0
        self._frame_index = -1
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取下一帧；到达末尾时按 loop 决定回到首帧还是返回 (False, None)。"""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        if self._max_frames and self._emitted >= self._max_frames:
            return False, None

        while True:
            ok, frame = self._cap.read()
            if not ok:
                if self._loop and self._frame_count > 0:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._next_raw = 0
                    ok, frame = self._cap.read()
                    if not ok:
                        return False, None
                else:
                    return False, None

            idx = self._next_raw
            self._next_raw += 1

            # 抽帧：只保留序号能被 (skip+1) 整除的帧，其余丢弃
            if self._skip and idx % (self._skip + 1) != 0:
                continue

            if self._resize:
                frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_LINEAR)

            self._frame_index = idx
            self._emitted += 1
            return True, frame

    def release(self) -> None:
        """释放底层资源，可重复调用。"""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[np.ndarray]:
        """支持 `for frame in source:`，内部按 skip_frames 抽帧。"""
        while True:
            ok, frame = self.read()
            if not ok or frame is None:
                break
            yield frame

    def __len__(self) -> int:
        """计划处理的帧数（已考虑 max_frames 与抽帧），用于进度条。"""
        if self._frame_count <= 0:
            return self._max_frames or 0
        planned = math.ceil(self._frame_count / (self._skip + 1))
        return min(planned, self._max_frames) if self._max_frames else planned

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    # ------------------------------------------------------------------ 视频元信息
    @property
    def path(self) -> str:
        return self._path

    @property
    def fps(self) -> float:
        """源帧率，用于时间戳换算与输出视频写回；异常值回退为 25。"""
        return self._fps

    @property
    def size(self) -> Tuple[int, int]:
        """(width, height)，已应用 resize。"""
        return self._size

    @property
    def native_size(self) -> Tuple[int, int]:
        """视频文件的原始 (width, height)，未应用 resize。

        配置里的统计区域按原始分辨率填写，Pipeline 再用 native_size -> size
        的比例换算到实际处理帧，避免改 resize 后 ROI 错位。
        """
        return self._native_size

    @property
    def frame_count(self) -> int:
        """文件总帧数，读不到时返回 0。"""
        return self._frame_count

    @property
    def frame_index(self) -> int:
        """最近一次输出的源帧号（抽帧时仍为原始序号）。"""
        return self._frame_index

    @property
    def progress(self) -> float:
        """处理进度 0.0 ~ 1.0，用于日志与 HUD。"""
        if self._frame_count <= 0:
            return 0.0
        return min(1.0, max(0.0, self._next_raw / self._frame_count))
