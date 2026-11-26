"""基于 YOLOv8 + ByteTrack 的行人检测与客流统计系统。

模块划分（每个模块一个类，职责单一，可独立测试）：
    config       Config          配置加载与命令行覆盖
    video_source VideoSource     本地视频读取、抽帧与帧迭代
    detector     PersonDetector  YOLOv8 行人检测
    tracker      ByteTracker     ByteTrack 多目标追踪（轨迹 ID 分配）
    counter      LineCounter     越线判定与进出客流统计
    visualizer   Visualizer      检测框、轨迹、计数线、HUD 绘制
    record_logger FlowLogger     事件日志、逐帧 CSV、汇总报表
    pipeline     Pipeline        模块编排与主循环
"""

__version__ = "1.0.0"
__all__ = [
    "Config",
    "VideoSource",
    "PersonDetector",
    "ByteTracker",
    "LineCounter",
    "Visualizer",
    "FlowLogger",
    "Pipeline",
]
