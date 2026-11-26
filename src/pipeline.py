"""流程编排模块：把采集、检测、追踪、计数、可视化、日志串成一条主循环。

Pipeline 只负责「顺序 + 异常处理 + 资源生命周期」，不实现任何算法细节，
因此各模块可单独替换（例如把 YOLOv8 换成 RT-DETR，只需重写 detector）。
"""

from typing import Optional

import numpy as np

from .config import Config


class Pipeline:
    """一次完整运行（一个视频源）的编排器。"""

    def __init__(self, config: Config):
        raise NotImplementedError

    def build(self) -> "Pipeline":
        """按配置实例化各模块（工厂式装配），返回自身便于链式调用。"""
        raise NotImplementedError

    def run(self) -> dict:
        """执行主循环，返回统计结果字典（total_in/total_out/帧数/耗时等）。"""
        raise NotImplementedError

    def process_frame(self, frame: np.ndarray, frame_index: int):
        """单帧处理：追踪 -> 计数 -> 可视化 -> 记录，返回 (标注帧, 事件列表)。"""
        raise NotImplementedError

    def stop(self) -> None:
        """外部中断（Ctrl+C / 关闭窗口）时安全停止并收尾。"""
        raise NotImplementedError

    def release(self) -> None:
        """释放视频源、写盘句柄等全部资源。"""
        raise NotImplementedError
