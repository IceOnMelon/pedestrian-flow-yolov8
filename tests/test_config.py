"""配置与工具函数测试：YAML 读取、命令行覆盖、计数线参数解析。"""

import pytest

from src.config import Config
from src.utils import parse_line, point_side


def test_parse_line():
    assert parse_line("0,360,1280,360") == (0.0, 360.0, 1280.0, 360.0)
    with pytest.raises(ValueError):
        parse_line("0,360,1280")


def test_point_side():
    line = (0, 0, 100, 0)
    assert point_side((50, 10), line) > 0
    assert point_side((50, -10), line) < 0


def test_config_from_yaml():
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.detector["model"].endswith(".pt")
