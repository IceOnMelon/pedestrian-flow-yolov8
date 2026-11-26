# 基于 YOLOv8 + ByteTrack 的行人检测与客流统计系统

> 软件工程课程设计项目 · Python 3.10 · 面向对象模块化实现

一个可离线运行的视频客流统计系统：读取**本地视频文件**，用 **YOLOv8** 检测画面中的行人，用 **ByteTrack** 为每个人分配稳定的轨迹 ID，通过**越线判定**统计"进入 / 离开 / 当前在场"人数，绘制检测框、轨迹尾迹与统计面板，并把每一次穿越事件写入 CSV 与日志，供后续统计分析。

```
输入视频 ──► 视频采集 ──► YOLO 检测 ──► ByteTrack 追踪 ──► 越线计数 ──► 可视化绘制 ──► 日志存储
             VideoSource   PersonDetector   ByteTracker    LineCounter   Visualizer    FlowLogger
                                                    │
                                                    └──────────► Pipeline 统一编排 ◄── Config
```

---

## 1. 功能特性

| 能力 | 说明 |
| --- | --- |
| 视频输入 | 只读取本地视频文件（mp4/avi/mov/mkv/flv/wmv），支持抽帧、限帧、循环播放与统一缩放 |
| 行人检测 | YOLOv8n/s/m/l/x 可切换，默认只保留 COCO 类别 `person`，支持自训练权重 `best.pt` |
| 多目标追踪 | ByteTrack 二次匹配（高分框 + 低分框），遮挡、短暂消失后仍能保持同一 `track_id` |
| 双向计数 | 任意角度计数线，按叉积符号变化判定穿越方向，区分"进 / 出 / 双向"三种统计模式 |
| 抗抖动 | 脚点位移下限 + 单 ID 计数冷却帧数，抑制检测框抖动和 ID 跳变造成的重复计数 |
| 可视化 | 检测框、ID、置信度、历史轨迹线、计数线、实时 HUD（进/出/在场/FPS） |
| 结果留存 | 标注视频（mp4）、越线事件 CSV、逐帧明细 CSV、运行汇总 JSON、文本运行日志 |
| 可配置 | 所有参数集中在 `configs/default.yaml`，命令行可临时覆盖，便于做对比实验 |
| 可测试 | 计数几何、配置解析、参数校验均有独立单元测试，模块之间不依赖全局状态 |

---

## 2. 系统架构与模块划分

系统严格按"采集 → 检测 → 追踪 → 计数 → 展示 → 存储"分层，每个模块只暴露一个主类，模块之间通过数据类（`Detection` / `Track` / `CrossEvent` / `CounterState`）通信，**不做跨层调用，不使用全局变量**。

| 模块 | 文件 | 主类 | 职责 |
| --- | --- | --- | --- |
| 配置 | `src/config.py` | `Config` | 读取 YAML、合并命令行覆盖项、导出运行参数快照 |
| 视频采集 | `src/video_source.py` | `VideoSource` | 打开本地视频、预读帧数与帧率、按抽帧策略逐帧读取、结束循环或停止、资源释放 |
| YOLO 检测 | `src/detector.py` | `PersonDetector` | 加载权重，单帧推理 + NMS，输出 `Detection` 列表 |
| 追踪 | `src/tracker.py` | `ByteTracker` | 复用同一模型做检测+关联，输出带 `track_id` 的 `Track` 列表与历史轨迹 |
| 计数 | `src/counter.py` | `LineCounter` | 越线判定、方向识别、进出累计、事件生成 |
| 可视化 | `src/visualizer.py` | `Visualizer` | 绘制检测框、轨迹、计数线、HUD，支持中文文本 |
| 日志存储 | `src/record_logger.py` | `FlowLogger` | 事件 CSV、逐帧 CSV、汇总 JSON、运行日志 |
| 流程编排 | `src/pipeline.py` | `Pipeline` | 模块装配、主循环、异常与资源生命周期管理 |
| 通用工具 | `src/utils.py` | `parse_line` / `FPSCounter` 等 | 几何计算、参数解析、FPS 统计等纯函数 |

**关键设计说明**

- **检测与追踪分离**：`PersonDetector` 可单独用于精度评测（只跑检测不做关联）；`ByteTracker` 内部复用同一个 `YOLO` 模型实例，避免重复加载权重、重复推理。
- **计数与追踪解耦**：`LineCounter.update()` 只接收 `Track` 列表，不感知检测器与追踪器实现，因此可对任意追踪算法复用。
- **可视化只读**：`Visualizer` 不修改任何业务状态，便于关闭显示、替换为 Web 渲染或在无 GUI 服务器上运行。
- **日志即数据源**：所有统计都从同一份事件流派生，CSV 可直接用 pandas 做时段客流曲线。

---

## 3. 目录结构

```
pedestrian_flow/
├── main.py                     # 命令行入口：参数解析 → 组装 → 运行
├── requirements.txt            # 依赖清单
├── README.md
├── .gitignore
├── configs/
│   └── default.yaml            # 全部可调参数（输入、模型、追踪、计数、输出）
├── src/
│   ├── __init__.py
│   ├── config.py               # Config：配置加载与覆盖
│   ├── video_source.py         # VideoSource：视频采集
│   ├── detector.py             # PersonDetector / Detection：YOLOv8 检测
│   ├── tracker.py              # ByteTracker / Track：ByteTrack 追踪
│   ├── counter.py              # LineCounter / CrossEvent / CounterState：越线计数
│   ├── visualizer.py           # Visualizer：绘制
│   ├── record_logger.py        # FlowLogger：日志与 CSV/JSON 存储
│   ├── pipeline.py             # Pipeline：主流程编排
│   └── utils.py                # 几何、解析、FPS 等工具函数
├── data/
│   ├── models/                 # 模型权重（yolov8n.pt / best.pt，不入库）
│   └── videos/                 # 测试视频（不入库）
├── output/                     # 运行产物，按时间戳分子目录
│   ├── videos/                 # 标注后视频
│   ├── logs/                   # 事件 CSV、逐帧 CSV、运行日志
│   └── reports/                # 汇总 JSON、统计图表
├── docs/
│   └── images/                 # 报告用截图、类图、流程图
└── tests/
    ├── test_counter.py         # 计数几何与方向判定
    └── test_config.py          # 配置解析与参数校验
```

---

## 4. 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows 10/11、Ubuntu 18.04+、macOS 12+ |
| Python | 3.9 ~ 3.11（**推荐 3.10**，3.12 部分依赖轮子尚不稳定） |
| 内存 | ≥ 8 GB（1080p 视频建议 16 GB） |
| 显卡 | 可选。NVIDIA 显卡 + CUDA 11.8/12.1 可实时；纯 CPU 用 `yolov8n` 约 5~15 FPS |
| 磁盘 | 项目 + 权重约 2 GB；输出视频按 1 分钟 1080p ≈ 20~60 MB 估算 |

---

## 5. 安装步骤

### 5.1 创建虚拟环境

```bash
# 进入项目根目录
cd pedestrian_flow

# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 5.2 安装 PyTorch（先装，避免版本冲突）

纯 CPU（没有独显也能跑）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

NVIDIA 显卡（CUDA 12.1，驱动需 ≥ 525）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

> 国内网络慢可加清华镜像：`-i https://pypi.tuna.tsinghua.edu.cn/simple`
> 验证是否装好：`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

### 5.3 安装其余依赖

```bash
pip install -r requirements.txt
```

### 5.4 准备模型权重

首次运行会自动下载 `yolov8n.pt`（约 6 MB）到当前目录。若网络不通，可手动下载后放到 `data/models/`：

```bash
# 可选：手动下载
# https://github.com/ultralytics/assets/releases  →  yolov8n.pt
```

使用自训练权重时，把 `best.pt` 放到 `data/models/`，启动时用 `-m data/models/best.pt` 指定即可。

### 5.5 准备测试视频

把视频放入 `data/videos/`，例如 `data/videos/demo.mp4`。没有素材时，可从公开行人数据集（MOT17、CUHK Avenue、TownCentre）截取片段，或自行用手机拍摄一段行人走过的视频。

> 视频编码建议为 **H.264 / MP4**。H.265 或带特殊封装的视频 OpenCV 可能解不出来，先用 ffmpeg 转换：
> `ffmpeg -i in.mp4 -c:v libx264 -c:a copy out.mp4`

---

## 6. 运行方式

### 6.1 最简运行（视频文件）

```bash
python main.py -s data/videos/demo.mp4
```

标注后的视频与 CSV 会写入 `output/run_YYYYmmdd_HHMMSS/`。

> **工作目录说明**：程序以**项目根目录**（`main.py` 所在目录）为基准解析 `configs/`、`data/`、`output/` 等相对路径，因此在任意目录下执行都可以：
> ```bash
> python D:/SE_CourseDesign/pedestrian_flow/main.py --max-frames 300
> ```
> 但**必须用项目虚拟环境里的解释器**（`venv\Scripts\python.exe`），否则会提示找不到 `torch` / `cv2`。
> IDE 里同理：VS Code 按 `Ctrl+Shift+P` → `Python: Select Interpreter` → 选 `.\venv\Scripts\python.exe`；
> PyCharm 在 `Settings → Python Interpreter` 里指向同一个文件。

### 6.2 实时显示 + 指定计数线

```bash
python main.py -s data/videos/demo.mp4 --line 0,400,1280,400 --show
```

窗口中按 `q` 或 `Esc` 退出，退出前会自动保存结果。

### 6.3 只统计"进入"方向，并调高检出率

```bash
python main.py -s data/videos/demo.mp4 --count-mode in --conf 0.25 --imgsz 960
```

### 6.4 快速验证流程（只跑 200 帧，不保存视频）

```bash
python main.py -s data/videos/demo.mp4 --max-frames 200 --no-save-video --log-level DEBUG
```

处理长视频时可用抽帧换速度（每 2 帧取 1 帧，速度约翻倍，快速行人可能漏计）：

```bash
python main.py -s data/videos/demo.mp4 --skip-frames 2
```

### 6.5 循环播放（演示 / 压测）

```bash
python main.py -s data/videos/demo.mp4 --loop --show
```

### 6.6 作为模块调用（二次开发）

```python
from src.config import Config
from src.pipeline import Pipeline

cfg = Config.from_yaml("configs/default.yaml")
result = Pipeline(cfg).build().run()
print(result["total_in"], result["total_out"])
```

---

## 7. 参数说明

命令行参数优先级高于配置文件：**命令行 > configs/default.yaml > 代码默认值**。

### 7.1 输入参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `-s, --source` | str | `data/videos/demo.mp4` | **本地视频文件路径**（mp4/avi/mov/mkv/flv/wmv/m4v），启动前会校验文件是否存在 |
| `--loop` | flag | `false` | 播放结束后回到首帧循环，适合演示与压测 |
| `--max-frames` | int | `0` | 最多处理帧数，`0` 为处理整段；调试时建议设为 100~300 |
| `--skip-frames` | int | `0` | 抽帧间隔：`0/1` 逐帧；`2` 表示每 2 帧取 1 帧（提速约一倍，快速行人可能漏计） |
| `-c, --config` | str | `configs/default.yaml` | 配置文件路径 |

> 统一缩放（`resize: [宽, 高]`）只在配置文件中设置，因为它会改变坐标系，必须与 `--line` 的坐标一起调整，不宜作为临时参数随意改动。

### 7.2 检测参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `-m, --model` | str | `yolov8n.pt` | 权重文件；`n/s/m/l/x` 越大越准越慢 |
| `--conf` | float | `0.35` | 置信度阈值。漏检多则调低（0.25），误检多则调高（0.45~0.6） |
| `--iou` | float | `0.50` | NMS 的 IoU 阈值。人群密集时适当提高到 0.6~0.7，减少相邻行人的框被抑制 |
| `--imgsz` | int | `640` | 推理输入尺寸，必须为 32 的倍数。远距离小目标建议 960/1280 |
| `--device` | str | `cpu` | `cpu`、`0`（第一块 GPU）、`0,1`（多卡） |
| `--classes` | int... | `0` | 保留的类别 ID，`0` 为 COCO 的 person；多个类别用空格分隔 |

### 7.3 追踪参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--tracker` | str | `configs/bytetrack.yaml` | 追踪参数文件。项目自带一份调优版；换 `botsort.yaml` 可启用带 ReID 的追踪（更稳但更慢） |

> `track_buffer`（轨迹丢失后保留帧数）等追踪细节直接在 `configs/bytetrack.yaml` 里改，**不再提供命令行参数**——因为这些值必须和帧率匹配，写在配置里更不容易出错。样例视频 60fps，取 90 帧 ≈ 1.5 秒；若换成 30fps 视频，应改为 45。

### 7.4 计数参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--line` | str | `0,360,1280,360` | 计数线两端点 `x1,y1,x2,y2`（像素）。**必须按实际分辨率设置**，见下方说明 |
| `--count-mode` | str | `both` | `both` 双向计数；`in` 只计正向；`out` 只计反向 |

**如何填计数线**：先用 `--show` 看一眼视频，记下想划线的两个端点坐标。例如 1280×720 视频，在画面中部横着划一条线：`--line 0,360,1280,360`（左端 y=360，右端 y=360）。斜线也可以，例如门口场景 `--line 200,720,900,300`。

方向定义：沿 `P1 → P2` 方向看，**从线的左侧穿到右侧为 `in`，反之为 `out`**（配置文件中 `positive_label` / `negative_label` 可改名，如"进店/离店"）。

### 7.5 输出与日志参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--output-dir` | str | `output` | 输出根目录，运行时自动创建 `run_时间戳` 子目录 |
| `--save-video` | flag | 开启 | 保存标注视频；用 `--no-save-video` 关闭（提速约 10~20%） |
| `--show` | flag | 关闭 | 实时窗口显示；服务器/无显示器环境请勿开启 |
| `--log-interval` | int | `30` | 每 N 帧写一条逐帧明细，`0` 表示只记录越线事件（文件更小） |
| `--log-level` | str | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## 8. 输出说明

每次运行生成独立目录，互不覆盖：

```
output/run_20261126_143000/
├── videos/annotated_demo.mp4      # 标注视频（含框、ID、轨迹、计数线、HUD）
├── logs/events_20261126_143000.csv    # 越线事件明细
├── logs/frames_20261126_143000.csv    # 逐帧统计（按 log_interval 抽样）
├── logs/run_20261126_143000.log       # 运行日志
└── reports/summary_20261126_143000.json  # 汇总结果 + 参数快照
```

### 8.1 越线事件表 `events_*.csv`

| 字段 | 含义 |
| --- | --- |
| `frame_index` | 发生穿越的源帧号 |
| `timestamp_ms` | 相对视频开头的毫秒时间戳 |
| `track_id` | 该行人的轨迹 ID（ByteTrack 分配） |
| `direction` | `in`（进入）或 `out`（离开） |
| `px, py` | 穿越点坐标（脚点连线与计数线的交点） |
| `total_in / total_out / occupancy` | 事件发生后的累计进、累计出、当前在场人数 |

### 8.2 逐帧统计表 `frames_*.csv`

| 字段 | 含义 |
| --- | --- |
| `frame_index` | 帧号 |
| `timestamp_ms` | 毫秒时间戳 |
| `person_count` | 当帧画面内检测到的行人数（不含历史轨迹） |
| `total_in / total_out / occupancy` | 累计统计 |
| `fps` | 处理帧率（含推理+绘制+写盘） |

### 8.3 汇总文件 `summary_*.json`

包含 `config`（本次全部参数）、`total_in`、`total_out`、`total_frames`、`elapsed_sec`、`avg_fps`、`start_time`、`end_time`，用于实验复现与报告数据引用。

### 8.4 利用 CSV 做报告图表

```python
import pandas as pd

df = pd.read_csv("output/run_xxx/logs/events_xxx.csv", parse_dates=False)
df["minute"] = df["timestamp_ms"] // 60000
hourly = df.groupby(["minute", "direction"]).size().unstack(fill_value=0)
hourly.plot(kind="bar", title="分时段进出客流")
```

---

## 9. 计数原理

1. **取脚点**：用检测框**底边中点** `((x1+x2)/2, y2)` 作为人的位置。相比框中心，脚点更贴近"踩线"的真实位置，可显著减少因身高差异造成的误判。
2. **侧别判定**：设计数线为 `A(x1,y1) → B(x2,y2)`，点 `P` 的侧别用叉积表示
   `cross = (B.x-A.x)·(P.y-A.y) − (B.y-A.y)·(P.x-A.x)`
   同一侧 `cross` 同号，符号改变即说明轨迹跨越了直线。
3. **方向识别**：`prev_cross` 与 `curr_cross` 异号时判定为一次穿越，由符号变化方向映射为 `in` 或 `out`。
4. **抑制误计**：
   - `min_displacement`：单帧脚点位移小于 4 px 不参与判定，过滤检测框抖动；
   - `cooldown`：同一 `track_id` 在 15 帧内只计一次，防止在线上反复抖动造成"一进一出"；
   - `track_buffer`：ByteTrack 在短暂遮挡后恢复同一 ID，避免一个人被计成两次。
5. **在场人数**：`occupancy = total_in − total_out`，下限截断为 0。

---

## 10. 性能调优建议

| 现象 | 调优手段 |
| --- | --- |
| CPU 上太慢（< 5 FPS） | 用 `yolov8n` + `--imgsz 480/640`、`--no-save-video`；关闭 `--show` 后单独录视频 |
| 远处小目标漏检 | 提高 `--imgsz`（960/1280）、降低 `--conf`（0.25）、换 `yolov8s/m` |
| 密集人群漏检/框合并 | 提高 `--iou` 到 0.6~0.7；必要时用自训练模型 |
| 同一人被计多次 | 提高 `--track-buffer`、增大 `cooldown`、改用 `botsort.yaml` |
| 有人徘徊在线上被反复计数 | 增大 `min_displacement` 与 `cooldown`；或在业务上约定"只在单向通行时段统计" |
| 显卡利用率低 | 确认 `--device 0`、`torch.cuda.is_available()` 为 True；`--imgsz` 用 640 的整数倍 |

---

## 11. 测试

```bash
# 运行全部单元测试
pytest -q

# 只测计数几何
pytest tests/test_counter.py -v
```

测试覆盖点：叉积侧别符号、方向判定与 `count_mode` 过滤、计数线参数解析（非法输入抛 `ValueError`）、YAML 配置读取。

---

## 12. 常见问题（FAQ）

**Q1：`cv2.error: ... not found` 或视频打不开？**
检查路径是否含中文/空格（建议放纯英文路径），以及 OpenCV 是否支持该编码（H.265 视频常读不了，先转 H.264：`ffmpeg -i in.mp4 -c:v libx264 out.mp4`）。

**Q2：`OMP: Error #15: Initializing libiomp5md.dll`？**
PyTorch 与 MKL 的 OpenMP 冲突，在 `main.py` 最上方加：
```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
```

**Q3：`ModuleNotFoundError: No module named 'lap'`？**
`pip install lap`（ByteTrack 的匈牙利匹配依赖）。Windows 编译失败时用 `pip install lapx`。

**Q4：窗口不显示 / 服务器上报 `cv2.imshow` 错误？**
去掉 `--show`。无 GUI 环境只输出视频文件，这是设计上支持的运行方式。

**Q5：中文显示成 `???`？**
OpenCV 的 `putText` 不支持中文，`Visualizer.put_text_cn` 已用 PIL 处理，需保证系统有中文字体（Windows 用 `msyh.ttc`，Linux 装 `fonts-wqy-zenhei`）。

**Q6：`--line` 写多少？**
取决于视频分辨率，先 `--show` 看画面，或用下面代码打印首帧尺寸：

```bash
python -c "import cv2; c=cv2.VideoCapture('data/videos/demo.mp4'); print(c.get(3), c.get(4))"
```

**Q7：权重下载失败（卡在 `Downloading https://github.com/.../yolov8n.pt`）？**
国内网络访问 GitHub Release 常被重置，ultralytics 的自动下载会一直挂着。直接从镜像拿：

```bash
curl -L -o data/models/yolov8n.pt \
  "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt"
```

然后确认配置里 `detector.model` 指向 `data/models/yolov8n.pt`。

**Q9：报 `[WARN] 配置文件不存在` + `[ERROR] 找不到视频文件`？**
先确认两件事：
1. 用的是不是 **venv 里的解释器**（`venv\Scripts\python.exe`）。用系统 Python 会出现"能读到配置但 import 失败"的混合症状；
2. 是否在**别的目录**下运行。本版本已把相对路径解析改为以项目根目录为基准，若仍报错，说明 `-s` 指定的文件本身不存在，用绝对路径试试：

```bash
python main.py -s "D:/SE_CourseDesign/pedestrian_flow/data/videos/demo.mp4"
```

**Q10：跑 100 帧显示 FPS 只有 10 左右，是不是显卡没用上？**
不是。CUDA 首次调用有约 10 秒初始化开销，`Pipeline.build()` 里已调用 `warmup()` 把它挡在计时之外。若你在自己的脚本里直接调 `model.track()`，记得先跑一次空推理，否则短片段测出来的 FPS 没有参考价值。

**Q11：同一批人算出的人数是画面人数的好几倍，怎么办？**
先看 ID 是否在跳。诊断指标：统计"存活时间 < 0.5 秒的轨迹 ID 数量"，如果占比高，说明跟踪断轨，一个人被拆成多个 ID。按顺序排查：

1. `configs/bytetrack.yaml` 的 `track_buffer` 是否与视频帧率匹配（经验值 `1.5 × fps`）。60fps 用 30 帧只有半秒，必然断轨；
2. 降低 `--conf` 到 0.25，减少远处行人的漏检断档；
3. 若画面里人挤人、互相遮挡严重，换 `--tracker botsort.yaml`（带 ReID，更稳但更慢）。

---

## 13. 扩展方向

- **多区域统计**：把单条 `LineCounter` 扩展为 `RegionCounter` 列表，支持商场多个出入口分别计数；
- **热力图**：累积脚点坐标生成客流热力图（`cv2.applyColorMap`）；
- **告警**：当 `occupancy` 超过阈值时触发提示（可用于限流场景）；
- **Web 看板**：用 Flask/FastAPI 读取 `events_*.csv`，前端按分钟刷新客流曲线；
- **精度评估**：接入 MOT17 标注，计算 MOTA / IDF1，量化追踪效果（可写入测试报告）。

---

## 14. 与课程设计文档的对应关系

| 报告章节 | 对应内容 |
| --- | --- |
| 需求分析 | 第 1 节功能特性、参数说明中的功能性/非功能性需求 |
| 总体设计 | 第 2 节模块划分表、第 3 节目录结构（可据此画模块结构图） |
| 详细设计 | 第 9 节计数算法、各模块类与方法签名（可据此画类图、活动图） |
| 软件实现 | 第 6 节运行方式、`src/` 源码、输出样例截图 |
| 综合测试 | 第 11 节单元测试 + 不同 `conf/imgsz` 的对比实验数据 |
| 软件维护 | 第 12 节 FAQ、第 10 节性能调优、第 13 节扩展方向 |

---

## 15. 参考资料

1. Jocher G., et al. *Ultralytics YOLOv8* (2023). https://github.com/ultralytics/ultralytics
2. Zhang Y., et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
3. Redmon J., et al. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
4. OpenCV Documentation. https://docs.opencv.org/4.x/

---

*本项目为课程设计教学用途，代码结构按软件工程规范组织，可在此基础上继续扩展。*
