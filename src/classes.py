"""类别定义：把 COCO 类别映射为业务上的「行人 / 车辆」两大类。

检测、追踪、计数、可视化和日志都从这里取类别名称，避免同一个
映射在多处各写一份、改一处漏一处。

COCO 与本项目相关的类别：
    0 person      行人
    1 bicycle     自行车   ┐
    2 car         小汽车   │
    3 motorcycle  摩托车   ├─ 统一归为「车辆」
    5 bus         公交车   │
    7 truck       卡车     ┘

注意：``person`` 只统计 COCO 的 person 类。骑车人可能同时被检测为
person 与 motorcycle，属于两个不同目标框，本系统按「行人类」和
「车辆类」分别统计，这是目标检测的固有语义，不是重复计数。
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List

# ---------------------------------------------------------------- 类别 ID
PERSON_ID = 0

VEHICLE_IDS: FrozenSet[int] = frozenset({1, 2, 3, 5, 7})

# 默认参与检测的类别：行人 + 常见道路车辆
DEFAULT_CLASSES: List[int] = [0, 1, 2, 3, 5, 7]

# ---------------------------------------------------------------- 名称映射
CLASS_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CLASS_NAMES_CN: Dict[int, str] = {
    0: "行人",
    1: "自行车",
    2: "小汽车",
    3: "摩托车",
    5: "公交车",
    7: "卡车",
}

CATEGORY_PERSON = "person"
CATEGORY_VEHICLE = "vehicle"

CATEGORY_NAMES_CN: Dict[str, str] = {
    CATEGORY_PERSON: "行人",
    CATEGORY_VEHICLE: "车辆",
}

CATEGORIES = (CATEGORY_PERSON, CATEGORY_VEHICLE)


# ---------------------------------------------------------------- 查询函数
def class_name(cls_id: int) -> str:
    """类别 ID -> 英文名（未知类别返回 class_<id>，保证日志可读）。"""
    return CLASS_NAMES.get(int(cls_id), f"class_{int(cls_id)}")


def class_name_cn(cls_id: int) -> str:
    """类别 ID -> 中文名（用于画面与报表）。"""
    return CLASS_NAMES_CN.get(int(cls_id), class_name(cls_id))


def category_of(cls_id: int) -> str:
    """类别 ID -> 业务大类；不在统计范围内的类别返回 "other"。"""
    cid = int(cls_id)
    if cid == PERSON_ID:
        return CATEGORY_PERSON
    if cid in VEHICLE_IDS:
        return CATEGORY_VEHICLE
    return "other"


def category_name_cn(category: str) -> str:
    """业务大类 -> 中文名。"""
    return CATEGORY_NAMES_CN.get(category, category)


def class_ids_for(categories: Iterable[str]) -> List[int]:
    """按业务大类反查类别 ID 列表（用于日志说明与测试）。"""
    wanted = set(categories)
    return [cid for cid in DEFAULT_CLASSES if category_of(cid) in wanted]


def display_classes(classes: Iterable[int]) -> str:
    """把类别 ID 列表格式化成「person(行人)、car(小汽车)…」便于日志打印。"""
    return "、".join(f"{class_name(c)}({class_name_cn(c)})" for c in classes)
