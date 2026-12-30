"""基于 YOLOv8 + ByteTrack 的行人/车辆检测与进入统计系统。

模块划分（每个模块一个主类，职责单一，可独立测试）：
    classes      类别映射        COCO 类别 -> 行人 / 车辆
    config       Config          配置加载与命令行覆盖
    video_source VideoSource     本地视频读取、抽帧与帧迭代
    detector     YoloDetector    YOLOv8 多类别检测（行人 + 车辆）
    tracker      ByteTracker     ByteTrack 多目标追踪（轨迹 ID 分配）
    counter      EntryCounter    唯一进入计数 + 断轨去重
    visualizer   Visualizer      检测框、轨迹、统计区域、HUD 绘制
    record_logger FlowLogger     进入事件、逐帧 CSV、汇总报表
    pipeline     Pipeline        模块编排与主循环
"""

__version__ = "2.0.0"
__all__ = [
    "Config",
    "VideoSource",
    "YoloDetector",
    "ByteTracker",
    "EntryCounter",
    "Visualizer",
    "FlowLogger",
    "Pipeline",
]
