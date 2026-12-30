"""配置模块：加载 YAML 配置，并允许命令行参数覆盖。

优先级：命令行显式参数 > configs/default.yaml > 代码内置默认值。
命令行里未指定的参数（值为 None）不会覆盖配置文件，否则默认值会把 YAML 改回去。

本版本的统计方式是「首次进入统计区域」计数，因此配置项集中在：
- detector.classes：参与检测的 COCO 类别（默认行人 + 车辆）
- counter.roi：统计区域，按原始视频分辨率填写
- counter.min_hits / dedupe_*：进入确认与断轨去重参数
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml

from .classes import DEFAULT_CLASSES

# 内置默认值：YAML 缺字段时用它补齐，保证下游拿到的键一定存在
DEFAULTS: Dict[str, Dict[str, Any]] = {
    "source": {
        "path": "demo5.mp4", "loop": False, "max_frames": 0,
        "skip_frames": 0, "resize": None,
    },
    "detector": {
        "model": "data/models/yolov8n.pt", "conf": 0.25, "iou": 0.5,
        "imgsz": 1280, "device": "cpu", "classes": list(DEFAULT_CLASSES),
    },
    "tracker": {"config": "configs/bytetrack.yaml", "persist": True},
    "counter": {
        "roi": [0, 140, 2550, 1450],
        "min_hits": 3,
        "dedupe_window_sec": 0.8,
        "dedupe_iou": 0.2,
        "dedupe_distance_ratio": 0.3,
    },
    "visualizer": {
        "show": False, "draw_track_id": True, "draw_trail": True,
        "trail_length": 30, "draw_roi": True, "font_scale": 0.55,
        "roi_color": [0, 255, 255],
        "display_width": 1280, "display_height": 0,
    },
    "output": {
        "dir": "output", "save_video": True, "video_codec": "mp4v",
        "save_csv": True, "log_interval": 30,
    },
    "logging": {"level": "INFO", "console": True, "file": True},
}

# 命令行参数名 -> 配置里的 (section, key)
CLI_MAPPING: Dict[str, tuple] = {
    "source": ("source", "path"),
    "loop": ("source", "loop"),
    "max_frames": ("source", "max_frames"),
    "skip_frames": ("source", "skip_frames"),
    "model": ("detector", "model"),
    "conf": ("detector", "conf"),
    "iou": ("detector", "iou"),
    "imgsz": ("detector", "imgsz"),
    "device": ("detector", "device"),
    "classes": ("detector", "classes"),
    "tracker": ("tracker", "config"),
    "roi": ("counter", "roi"),
    "min_hits": ("counter", "min_hits"),
    "dedupe_window": ("counter", "dedupe_window_sec"),
    "dedupe_iou": ("counter", "dedupe_iou"),
    "dedupe_distance": ("counter", "dedupe_distance_ratio"),
    "output_dir": ("output", "dir"),
    "save_video": ("output", "save_video"),
    "show": ("visualizer", "show"),
    "display_width": ("visualizer", "display_width"),
    "log_interval": ("output", "log_interval"),
    "log_level": ("logging", "level"),
}


@dataclass
class Config:
    """系统配置的单一数据源（对应 configs/default.yaml）。"""

    source: Dict[str, Any] = field(default_factory=dict)
    detector: Dict[str, Any] = field(default_factory=dict)
    tracker: Dict[str, Any] = field(default_factory=dict)
    counter: Dict[str, Any] = field(default_factory=dict)
    visualizer: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)
    logging: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ 构造
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """读取 YAML 配置，缺省字段用内置默认值补齐。"""
        cfg = cls(**copy.deepcopy(DEFAULTS))
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
        except FileNotFoundError:
            # 配置文件不存在时退回默认值，由上层日志提示，不直接崩
            return cfg
        except yaml.YAMLError as exc:
            raise ValueError(f"配置文件格式错误：{path}（{exc}）") from exc

        if not isinstance(loaded, dict):
            raise ValueError(f"配置文件根节点必须是映射结构：{path}")

        for section, values in loaded.items():
            if isinstance(values, dict) and hasattr(cfg, section):
                getattr(cfg, section).update(values)
            elif hasattr(cfg, section):
                setattr(cfg, section, values)
        cfg._validate()
        return cfg

    def merge_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """用命令行中显式给出的参数覆盖配置项（None 表示未指定）。"""
        for name, value in overrides.items():
            if value is None or name not in CLI_MAPPING:
                continue
            section, key = CLI_MAPPING[name]
            getattr(self, section)[key] = value
        self._validate()
        return self

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典，用于写日志与结果复现。"""
        return {
            "source": dict(self.source),
            "detector": dict(self.detector),
            "tracker": dict(self.tracker),
            "counter": dict(self.counter),
            "visualizer": dict(self.visualizer),
            "output": dict(self.output),
            "logging": dict(self.logging),
        }

    # ------------------------------------------------------------------ 便捷访问
    def get(self, section: str, key: str, default: Any = None) -> Any:
        return getattr(self, section, {}).get(key, default)

    def _validate(self) -> None:
        """把最容易写错的配置在启动时挡住，避免跑到一半才报错。"""
        det = self.detector
        if not 0.0 <= float(det.get("conf", 0.25)) <= 1.0:
            raise ValueError(f"detector.conf 必须在 [0,1] 内：{det.get('conf')}")
        if int(det.get("imgsz", 1280)) <= 0 or int(det.get("imgsz", 1280)) % 32 != 0:
            raise ValueError(f"detector.imgsz 必须是 32 的倍数：{det.get('imgsz')}")
        if not det.get("classes"):
            raise ValueError("detector.classes 不能为空，至少保留 person(0)")

        cnt = self.counter
        roi = cnt.get("roi")
        if roi is not None:
            if len(tuple(roi)) != 4:
                raise ValueError(f"counter.roi 必须有 4 个坐标：{roi!r}")
            x1, y1, x2, y2 = (float(v) for v in roi)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"counter.roi 必须满足 x2>x1 且 y2>y1：{roi!r}")
        if int(cnt.get("min_hits", 3)) < 1:
            raise ValueError(f"counter.min_hits 必须 >= 1：{cnt.get('min_hits')}")
        if float(cnt.get("dedupe_window_sec", 0.8)) < 0:
            raise ValueError(f"counter.dedupe_window_sec 不能为负：{cnt.get('dedupe_window_sec')}")
        if not 0.0 <= float(cnt.get("dedupe_iou", 0.2)) <= 1.0:
            raise ValueError(f"counter.dedupe_iou 必须在 [0,1] 内：{cnt.get('dedupe_iou')}")
        if float(cnt.get("dedupe_distance_ratio", 0.3)) < 0:
            raise ValueError(
                f"counter.dedupe_distance_ratio 不能为负：{cnt.get('dedupe_distance_ratio')}"
            )
