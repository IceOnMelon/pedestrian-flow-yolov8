"""检测模块：封装 YOLOv8 多类别检测（行人 + 车辆），输出 Detection 结构。

只负责「一帧 -> 若干目标框」，不做帧间关联，也不做绘制，
便于单独做精度评测，以及替换为其它检测器。

字段与坐标约定见 docs/数据契约.md 第 3.1 节：
    Detection.center 固定为「框底边中点」(脚点)，不得改为几何中心。

历史说明：本模块原名为 PersonDetector，只检测 person；为了支持车辆，
主类改名为 YoloDetector，并保留 PersonDetector 别名，旧代码仍可导入。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .classes import category_of, class_name, class_name_cn


@dataclass
class Detection:
    """单帧检测结果。"""

    xyxy: tuple          # (x1, y1, x2, y2) 像素坐标
    conf: float          # 置信度
    cls_id: int          # 类别 ID（COCO）

    def __post_init__(self) -> None:
        self.xyxy = tuple(float(v) for v in self.xyxy)
        self.conf = float(self.conf)
        self.cls_id = int(self.cls_id)

    @property
    def center(self) -> tuple:
        """框底边中点（脚点），作为"人踩线的位置"参与越线判定。"""
        x1, _, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, y2

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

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

    def is_valid(self) -> bool:
        """坐标有限、面积为正、置信度在 [0,1] 内才算有效检测。"""
        return (
            all(math.isfinite(v) for v in self.xyxy)
            and self.width > 0
            and self.height > 0
            and 0.0 <= self.conf <= 1.0
        )

    def to_dict(self) -> dict:
        return {"xyxy": list(self.xyxy), "conf": self.conf, "cls_id": self.cls_id}


class YoloDetector:
    """YOLOv8 检测器：模型只加载一次，供检测与追踪共用。"""

    def __init__(
        self,
        model_path: str = "data/models/yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 1280,
        device: str = "cpu",
        classes: Optional[Sequence[int]] = (0, 1, 2, 3, 5, 7),
    ):
        """classes 默认同时保留行人（0）与常见车辆（1/2/3/5/7）。"""
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"conf 必须在 [0,1] 内，当前 {conf}")
        if not 0.0 < iou <= 1.0:
            raise ValueError(f"iou 必须在 (0,1] 内，当前 {iou}")
        if imgsz <= 0 or imgsz % 32 != 0:
            raise ValueError(f"imgsz 必须是 32 的正整数倍，当前 {imgsz}")

        self.model_path = str(model_path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = self._normalize_device(device)
        self.classes = list(classes) if classes is not None else None

        # 只在传入了具体文件但文件不存在时报错；传模型名（如 yolov8n.pt）时交给 ultralytics 自动下载
        if (os.sep in self.model_path or "/" in self.model_path) and not os.path.isfile(self.model_path):
            raise RuntimeError(
                f"模型权重不存在：{self.model_path}\n"
                f"请放到 data/models/ 下，或用 -m 指定正确路径。"
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - 依赖缺失时的友好提示
            raise RuntimeError("未安装 ultralytics，请先执行 pip install -r requirements.txt") from exc

        try:
            self._model = YOLO(self.model_path)
        except Exception as exc:
            raise RuntimeError(f"加载 YOLO 模型失败：{self.model_path}（{exc}）") from exc

    # ------------------------------------------------------------------ 推理
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """对单帧做检测，返回过滤后的 Detection 列表（无目标时返回空列表）。"""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        results = self._model.predict(
            source=frame,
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
        if boxes is None or len(boxes) == 0:
            return []

        detections: List[Detection] = []
        for xyxy, conf, cls_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        ):
            det = Detection(xyxy=tuple(xyxy), conf=float(conf), cls_id=int(cls_id))
            if det.is_valid():
                detections.append(det)
        return detections

    def warmup(self) -> None:
        """空跑一次推理，避免首帧耗时（CUDA 初始化约 10 s）影响 FPS 统计。"""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.detect(dummy)

    # ------------------------------------------------------------------ 属性
    @property
    def model(self):
        """暴露底层 ultralytics.YOLO 对象，供追踪模块复用权重。"""
        return self._model

    @property
    def names(self) -> dict:
        """类别 ID -> 名称 映射。"""
        return getattr(self._model, "names", {}) or {}

    @staticmethod
    def _normalize_device(device: str):
        """把配置里的 "0" / "0,1" 转成 ultralytics 接受的 0 / "0,1"。"""
        d = str(device).strip()
        if d.isdigit():
            return int(d)
        return d


# 向后兼容：旧代码/文档里仍可能使用 PersonDetector
PersonDetector = YoloDetector
