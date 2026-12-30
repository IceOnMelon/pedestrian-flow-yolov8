"""LineCounter 单元测试：越线方向、防抖、冷却、边界输入。

LineCounter 是保留的可选实现（经典越线计数），EntryCounter 才是主流程。
全部用例使用纯模拟坐标，不读取视频、不加载模型，可在 1 秒内跑完。
既可用 pytest，也可直接运行：python -m tests.test_counter
"""

from src.counter import LineCounter
from src.tracker import Track

# 水平计数线 y=360：脚点 y<360 为负侧，y>360 为正侧；负->正 = in
LINE = (0, 360, 1280, 360)


def mk(track_id: int, y: float, x: float = 600.0) -> Track:
    """构造一个人站在 (x, y) 的轨迹（y 即框底边，也就是脚点）。"""
    return Track(track_id=track_id, xyxy=(x - 30, y - 100, x + 30, y), conf=0.9)


def new_counter(**kwargs) -> LineCounter:
    return LineCounter(line=LINE, count_mode="both", **kwargs)


# ---------------------------------------------------------------- 几何判定
def test_side_sign():
    """线上方为负、下方为正，且两侧异号。"""
    above = LineCounter._side((100, 300), LINE)
    below = LineCounter._side((100, 400), LINE)
    assert above < 0 < below
    assert above * below < 0


def test_direction_mapping():
    c = LineCounter(line=LINE)
    assert c._judge_direction(-1.0, 1.0) == "in"
    assert c._judge_direction(1.0, -1.0) == "out"
    assert c._judge_direction(-1.0, -2.0) is None   # 同侧不算穿越
    assert c._judge_direction(0.0, 1.0) is None     # 起点在线上，方向不明


# ---------------------------------------------------------------- 正常穿越
def test_forward_crossing_counts_in():
    """正向跨线（上 -> 下）：进 1，出 0。"""
    c = new_counter()
    c.update([mk(1, 300)], 0)
    events = c.update([mk(1, 400)], 1)

    assert len(events) == 1
    assert events[0].direction == "in"
    assert events[0].track_id == 1
    assert c.state().total_in == 1
    assert c.state().total_out == 0
    assert c.state().occupancy == 1


def test_backward_crossing_counts_out():
    """反向跨线（下 -> 上）：出 1，进 0。"""
    c = new_counter()
    c.update([mk(1, 400)], 0)
    events = c.update([mk(1, 300)], 1)

    assert len(events) == 1
    assert events[0].direction == "out"
    assert c.state().total_out == 1
    assert c.state().total_in == 0
    assert c.state().occupancy == 0       # 出多于进时截断为 0


def test_event_point_lies_on_line():
    """事件里的穿越点应落在计数线上。"""
    c = new_counter()
    c.update([mk(1, 300)], 0)
    events = c.update([mk(1, 400)], 1)
    _, py = events[0].point
    assert abs(py - 360) < 1e-6


def test_timestamp_uses_fps():
    """时间戳 = 帧号 / fps * 1000。"""
    c = new_counter(fps=25.0)
    c.update([mk(1, 300)], 0)
    ev = c.update([mk(1, 400)], 50)[0]
    assert ev.timestamp_ms == 2000


# ---------------------------------------------------------------- 防抖
def test_jitter_near_line_ignored():
    """贴线抖动（每帧位移 2px，阈值 5px）：不得计数。"""
    c = new_counter(min_displacement=5.0, cooldown=15)
    ys = [359, 361, 359, 361, 359, 361]
    total = 0
    for i, y in enumerate(ys):
        total += len(c.update([mk(1, y)], i))

    assert total == 0
    assert c.state().total == 0


def test_slow_walker_still_counted():
    """慢速行人（每帧 2px，低于位移阈值）应累计位移后计一次，不能被误伤。"""
    c = new_counter(min_displacement=5.0, cooldown=15)
    ys = list(range(350, 372, 2))      # 350 -> 370，逐帧 2px
    events = []
    for i, y in enumerate(ys):
        events += c.update([mk(1, y)], i)

    assert len(events) == 1
    assert c.state().total_in == 1


def test_cooldown_blocks_repeat_crossing():
    """同一 ID 在冷却期内反复穿越：只计第一次。"""
    c = new_counter(cooldown=15)
    assert len(c.update([mk(1, 300)], 0)) == 0      # 首帧只记状态
    assert len(c.update([mk(1, 400)], 1)) == 1      # in
    assert len(c.update([mk(1, 300)], 2)) == 0      # out，被冷却拦下
    assert c.state().total_in == 1
    assert c.state().total_out == 0


def test_after_cooldown_counts_again():
    """冷却期结束后再次穿越应正常计数。"""
    c = new_counter(cooldown=5)
    c.update([mk(1, 300)], 0)
    assert len(c.update([mk(1, 400)], 1)) == 1
    assert len(c.update([mk(1, 300)], 20)) == 1     # 超过 cooldown
    assert c.state().total_in == 1
    assert c.state().total_out == 1


# ---------------------------------------------------------------- 边界输入
def test_empty_tracks():
    """空轨迹列表是正常输入，返回空列表且计数不变。"""
    c = new_counter()
    c.update([mk(1, 300)], 0)
    events = c.update([], 1)

    assert events == []
    assert c.state().total == 0
    assert c.state().frame_index == 1


def test_single_point_track():
    """首帧只有当前点、没有历史：不计数也不抛异常。"""
    c = new_counter()
    events = c.update([mk(1, 400)], 0)
    assert events == []
    assert c.state().total == 0


def test_invalid_coordinates_skipped():
    """坐标 NaN 的轨迹被跳过，不影响其它轨迹计数。"""
    c = new_counter()
    bad = Track(track_id=2, xyxy=(float("nan"), 0, 0, 0), conf=0.9)
    c.update([mk(1, 300)], 0)
    events = c.update([mk(1, 400), bad], 1)

    assert len(events) == 1
    assert c.state().total_in == 1


def test_invalid_track_id_ignored():
    """track_id 为负的轨迹不参与计数。"""
    c = new_counter()
    neg = Track(track_id=-1, xyxy=(0, 300, 60, 400), conf=0.9)
    c.update([neg], 0)
    assert c.update([neg], 1) == []


def test_mode_in_only():
    """count_mode='in' 时反向穿越不计。"""
    c = LineCounter(line=LINE, count_mode="in")
    c.update([mk(1, 400)], 0)
    assert c.update([mk(1, 300)], 1) == []
    assert c.state().total == 0


def test_mode_out_only():
    """count_mode='out' 时正向穿越不计。"""
    c = LineCounter(line=LINE, count_mode="out")
    c.update([mk(1, 300)], 0)
    assert c.update([mk(1, 400)], 1) == []
    assert c.state().total == 0


# ---------------------------------------------------------------- 状态管理
def test_reset():
    c = new_counter()
    c.update([mk(1, 300)], 0)
    c.update([mk(1, 400)], 1)
    c.reset()
    assert c.state().total == 0
    assert c.state().frame_index == 0


def test_stale_tracks_cleaned_up():
    """长期不出现的 ID 会被清理，字典不会无限增长。"""
    c = new_counter(cooldown=15)
    c.update([mk(1, 300)], 0)
    c.update([mk(1, 400)], 1)
    c.update([mk(2, 300)], 2)
    before = len(c._sides)

    c.update([mk(2, 305)], 1000)        # 远超清理阈值
    assert len(c._sides) <= before
    assert 1 not in c._sides


def test_invalid_params():
    cases = [
        dict(line=(0, 0, 0, 0)),
        dict(line=LINE, count_mode="updown"),
        dict(line=LINE, min_displacement=-1),
        dict(line=(0, float("nan"), 10, 10)),
    ]
    for kwargs in cases:
        try:
            LineCounter(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"非法参数应抛 ValueError：{kwargs}")


# ---------------------------------------------------------------- 无 pytest 运行器
if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
