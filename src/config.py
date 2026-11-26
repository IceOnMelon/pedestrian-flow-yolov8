"""配置模块：加载 YAML 配置，并允许命令行参数覆盖。

优先级：命令行显式参数 > configs/default.yaml > 代码内置默认值。
命令行里未指定的参数（值为 None）不会覆盖配置文件，否则默认值会把 YAML 改回去。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml

# 内置默认值：YAML 缺字段时用它补齐，保证下游拿到的键一定存在
DEFAULTS: Dict[str, Dict[str, Any]] = {
    "source": {"path": "data/videos/demo.mp4", "loop": False, "max_frames": 0,
               "skip_frames": 0, "resize": None},
    "detector": {"model": "data/models/yolov8n.pt", "conf": 0.35, "iou": 0.5,
                 "imgsz": 640, "device": "cpu", "classes": [0]},
    "tracker": {"config": "configs/bytetrack.yaml", "persist": True},
    "counter": {"line": [40, 300, 680, 300], "count_mode": "both",
                "positive_label": "进", "negative_label": "出",
                "min_displacement": 4.0, "cooldown_sec": 1.5},
    "visualizer": {"show": False, "draw_track_id": True, "draw_trail": True,
                   "trail_length": 30, "line_color": [0, 255, 255],
                   "color_in": [0, 200, 0], "color_out": [0, 0, 255]},
    "output": {"dir": "output", "save_video": True, "video_codec": "mp4v",
               "save_csv": True, "log_interval": 30},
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
    "line": ("counter", "line"),
    "count_mode": ("counter", "count_mode"),
    "output_dir": ("output", "dir"),
    "save_video": ("output", "save_video"),
    "show": ("visualizer", "show"),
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
        if not 0.0 <= float(det.get("conf", 0.35)) <= 1.0:
            raise ValueError(f"detector.conf 必须在 [0,1] 内：{det.get('conf')}")
        if int(det.get("imgsz", 640)) <= 0 or int(det.get("imgsz", 640)) % 32 != 0:
            raise ValueError(f"detector.imgsz 必须是 32 的倍数：{det.get('imgsz')}")
        if self.counter.get("count_mode") not in ("both", "in", "out"):
            raise ValueError(f"counter.count_mode 只能是 both/in/out：{self.counter.get('count_mode')}")
        if len(self.counter.get("line") or []) != 4:
            raise ValueError(f"counter.line 必须有 4 个坐标：{self.counter.get('line')}")
