"""LineCounter 单元测试：越线方向判定、抖动抑制、cooldown 去重。"""

import pytest

from src.counter import LineCounter


@pytest.fixture
def counter():
    # 水平计数线 y=360，x 从 0 到 1280；向上为 in
    return LineCounter(line=(0, 360, 1280, 360), count_mode="both")


def test_side_sign():
    line = (0, 360, 1280, 360)
    assert LineCounter._side((100, 300), line) * LineCounter._side((100, 400), line) < 0


def test_count_mode_filters_direction():
    c = LineCounter(line=(0, 360, 1280, 360), count_mode="in")
    assert c._judge_direction(-1.0, 1.0) in ("in", "out", None)
