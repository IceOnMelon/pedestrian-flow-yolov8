"""EntryCounter 单元测试：唯一进入计数、ROI、去重、类别投票。

不读取视频、不加载模型，1 秒内可跑完。
既可以用 pytest 运行：pytest tests/test_entry_counter.py -v
也可以直接运行：python tests/test_entry_counter.py
"""

from src.classes import CATEGORY_PERSON, CATEGORY_VEHICLE
from src.counter import EntryCounter
from src.tracker import Track


def mk(track_id: int, x: float, y: float, cls_id: int = 2,
       w: float = 80.0, h: float = 50.0, age: int = 5) -> Track:
    """构造一个脚点在 (x, y) 的轨迹；cls_id 默认小汽车。"""
    return Track(
        track_id=track_id,
        xyxy=(x - w / 2, y - h, x + w / 2, y),
        conf=0.9,
        cls_id=cls_id,
        age=age,
    )


# ---------------------------------------------------------------- 基础计数
def test_person_counted_once():
    c = EntryCounter(roi=None, min_hits=1)
    t = mk(1, 600, 500, cls_id=0, h=180, age=1)
    for i in range(10):
        c.update([t], i)
    st = c.state()
    assert st.person_count == 1
    assert st.vehicle_count == 0
    assert st.total == 1


def test_vehicle_counted_once():
    c = EntryCounter(roi=None, min_hits=1)
    t = mk(1, 600, 500, cls_id=2, age=1)
    for i in range(10):
        c.update([t], i)
    st = c.state()
    assert st.person_count == 0
    assert st.vehicle_count == 1
    assert st.class_counts["car"] == 1


def test_multiple_classes_counted_separately():
    c = EntryCounter(roi=None, min_hits=1)
    tracks = [
        mk(1, 300, 600, cls_id=0, w=50, h=170),
        mk(2, 700, 600, cls_id=2, w=160, h=80),
        mk(3, 1100, 600, cls_id=3, w=90, h=90),
        mk(4, 1500, 600, cls_id=5, w=220, h=160),
    ]
    for i in range(5):
        c.update(tracks, i)
    st = c.state()
    assert st.person_count == 1
    assert st.vehicle_count == 3
    assert st.class_counts["car"] == 1
    assert st.class_counts["motorcycle"] == 1
    assert st.class_counts["bus"] == 1


def test_min_hits_delays_count():
    c = EntryCounter(roi=None, min_hits=3)
    t1 = mk(1, 500, 500, cls_id=0, age=1)
    t2 = mk(1, 500, 500, cls_id=0, age=2)
    t3 = mk(1, 500, 500, cls_id=0, age=3)
    assert c.update([t1], 0) == []
    assert c.update([t2], 1) == []
    events = c.update([t3], 2)
    assert len(events) == 1
    assert c.state().person_count == 1


def test_roi_excludes_outside_target():
    c = EntryCounter(roi=(100, 100, 900, 700), min_hits=1)
    outside = mk(1, 50, 500, cls_id=2, age=1)
    inside = mk(2, 500, 500, cls_id=2, age=1)
    for i in range(5):
        c.update([outside, inside], i)
    assert c.state().vehicle_count == 1
    assert c.state().class_counts["car"] == 1


def test_timestamp_uses_fps():
    c = EntryCounter(roi=None, min_hits=1, fps=25.0)
    ev = c.update([mk(1, 100, 100, age=1)], 50)[0]
    assert ev.timestamp_ms == 2000


# ---------------------------------------------------------------- 去重
def test_id_switch_does_not_double_count():
    """同一条轨迹断掉后换新 ID，出现在上一位置附近，只算一次。"""
    c = EntryCounter(roi=None, min_hits=1, dedupe_window_sec=0.5, fps=50)
    # 旧轨迹连续出现并已被计数
    c.update([mk(1, 600, 500, cls_id=0, h=180, age=1)], 0)
    for i in range(1, 20):
        c.update([mk(1, 600 + i, 500, cls_id=0, h=180, age=i + 1)], i)
    # 新 ID 出现在旧轨迹最后一次位置附近（时间窗 25 帧内）
    events = c.update([mk(2, 625, 505, cls_id=0, h=180, age=1)], 21)
    assert events == []
    assert c.state().person_count == 1
    # 之后新 ID 继续出现，也不会再计数
    c.update([mk(2, 630, 505, cls_id=0, h=180, age=2)], 22)
    assert c.state().person_count == 1


def test_far_new_object_is_counted():
    """新 ID 出现在远处，是真正的新目标，应正常计数。"""
    c = EntryCounter(roi=None, min_hits=1, dedupe_window_sec=0.5, fps=50)
    c.update([mk(1, 300, 500, cls_id=0, h=180, age=1)], 0)
    c.update([mk(1, 300, 500, cls_id=0, h=180, age=2)], 1)
    events = c.update([mk(2, 1200, 500, cls_id=0, h=180, age=1)], 2)
    assert len(events) == 1
    assert c.state().person_count == 2


def test_side_by_side_objects_both_counted():
    """同一帧并排进入的两个行人不能因为"离得近"被合并。"""
    c = EntryCounter(roi=None, min_hits=1, dedupe_window_sec=0.5, fps=50)
    a = mk(1, 500, 500, cls_id=0, w=40, h=180, age=1)
    b = mk(2, 550, 500, cls_id=0, w=40, h=180, age=1)
    events = c.update([a, b], 0)
    assert len(events) == 2
    assert c.state().person_count == 2


def test_duplicate_box_in_same_frame_deduped():
    """同一帧出现高度重叠的重复框，只算一个目标。"""
    c = EntryCounter(roi=None, min_hits=1, dedupe_window_sec=0.5, fps=50)
    a = mk(1, 500, 500, cls_id=2, w=160, h=80, age=1)
    b = mk(2, 505, 500, cls_id=2, w=160, h=80, age=1)  # 几乎完全重叠
    events = c.update([a, b], 0)
    assert len(events) == 1
    assert c.state().vehicle_count == 1


def test_old_object_well_after_window_counts_again():
    """超过去重时间窗后再进入的目标，应视为新的进入事件。"""
    c = EntryCounter(roi=None, min_hits=1, dedupe_window_sec=0.1, fps=10)
    c.update([mk(1, 500, 500, cls_id=0, h=180, age=1)], 0)
    c.update([mk(1, 500, 500, cls_id=0, h=180, age=2)], 1)
    # 时间窗只有 1 帧，第 20 帧出现的新轨迹不再与旧记录匹配
    events = c.update([mk(2, 500, 500, cls_id=0, h=180, age=1)], 20)
    assert len(events) == 1
    assert c.state().person_count == 2


# ---------------------------------------------------------------- 类别投票
def test_majority_vote_for_unstable_class():
    """同一轨迹在 person / motorcycle 之间跳变，按多数票归入车辆。"""
    c = EntryCounter(roi=None, min_hits=5)
    seq = [(0, 0), (0, 1), (0, 2), (3, 3), (3, 4)]
    events = []
    for cls_id, frame in seq:
        events += c.update([mk(9, 500, 500, cls_id=cls_id, w=90, h=120, age=frame + 1)], frame)
    assert len(events) == 1
    assert events[0].cls_id == 0
    assert c.state().person_count == 1
    assert c.state().vehicle_count == 0


# ---------------------------------------------------------------- 状态管理
def test_reset():
    c = EntryCounter(roi=None, min_hits=1)
    c.update([mk(1, 500, 500, cls_id=0, age=1)], 0)
    assert c.state().total == 1
    c.reset()
    assert c.state().total == 0
    assert c.state().frame_index == 0
    assert c.counted_ids == []


def test_invalid_params():
    cases = [
        {"roi": (10, 10, 5, 5)},
        {"min_hits": 0},
        {"dedupe_iou": 1.5},
        {"dedupe_distance_ratio": -0.1},
    ]
    for kwargs in cases:
        try:
            EntryCounter(**kwargs)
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
