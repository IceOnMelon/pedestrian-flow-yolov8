"""配置与工具函数测试：YAML 读取、命令行覆盖、区域解析、几何工具。"""

from src.config import Config
from src.utils import clamp_rect, iou_xyxy, parse_line, parse_rect, point_in_rect, point_side


def test_parse_line():
    assert parse_line("0,360,1280,360") == (0.0, 360.0, 1280.0, 360.0)
    try:
        parse_line("0,360,1280")
    except ValueError:
        pass
    else:
        raise AssertionError("缺参数应抛 ValueError")


def test_parse_rect():
    assert parse_rect("60,240,2280,1400") == (60.0, 240.0, 2280.0, 1400.0)
    for bad in ("1,2,3", "5,5,1,10", "a,b,c,d"):
        try:
            parse_rect(bad)
        except ValueError:
            continue
        raise AssertionError(f"非法区域应抛 ValueError：{bad}")


def test_point_side():
    line = (0, 0, 100, 0)
    assert point_side((50, 10), line) > 0
    assert point_side((50, -10), line) < 0


def test_point_in_rect():
    rect = (10, 20, 100, 200)
    assert point_in_rect((50, 100), rect)
    assert point_in_rect((10, 20), rect)          # 边界算在内
    assert not point_in_rect((5, 100), rect)
    assert point_in_rect((999, 999), None)        # None = 整帧


def test_iou_xyxy():
    a = (0, 0, 100, 100)
    assert iou_xyxy(a, a) == 1.0
    assert iou_xyxy(a, (100, 0, 200, 100)) == 0.0
    assert 0.0 < iou_xyxy(a, (50, 0, 150, 100)) < 1.0


def test_clamp_rect():
    assert clamp_rect((-10, -20, 200, 300), 1280, 720) == (0.0, 0.0, 200.0, 300.0)
    # 完全落在画面外：回退整帧，避免统计区域为空
    assert clamp_rect((2000, 2000, 3000, 3000), 1280, 720) == (0.0, 0.0, 1280.0, 720.0)


def test_config_from_yaml():
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.detector["model"].endswith(".pt")
    assert cfg.counter["roi"] is not None
    assert cfg.counter["min_hits"] >= 1
    assert 0 in cfg.detector["classes"]
    assert 2 in cfg.detector["classes"]


def test_cli_override():
    cfg = Config.from_yaml("configs/default.yaml")
    cfg.merge_overrides({"conf": 0.4, "min_hits": 5, "roi": [0, 0, 100, 100]})
    assert cfg.detector["conf"] == 0.4
    assert cfg.counter["min_hits"] == 5
    assert cfg.counter["roi"] == [0, 0, 100, 100]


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
