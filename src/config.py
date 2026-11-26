"""配置模块：加载 YAML 配置，并允许命令行参数覆盖。"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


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

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """读取 YAML 配置，缺省字段用内置默认值补齐。"""
        raise NotImplementedError

    def merge_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """用命令行中显式给出的参数覆盖配置项（None 表示未指定）。"""
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典，用于写日志与结果复现。"""
        raise NotImplementedError
