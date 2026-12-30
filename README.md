# 基于 YOLO 的行人/车辆检测与客流统计系统

> 软件工程课程设计 · Python 3.13 · YOLOv8 + ByteTrack + OpenCV
>
> **统计口径**：行人、车辆**首次进入统计区域**各计 1 个；同一目标全程只计一次，
> 断轨换 ID 时用「空间位置 + 时间窗」二次去重，不会重复累计。

一个可离线运行的视频检测与统计系统：读取本地视频，用 YOLOv8 检测**行人**与
**道路车辆**（小汽车、摩托车、公交车、卡车、自行车），用 ByteTrack 给每个目标
分配稳定 ID，用 `EntryCounter` 统计进入画面/统计区域的行人与车辆数量，并输出
带检测框、轨迹、实时计数面板的标注视频与 CSV/JSON 统计文件。

![运行效果](docs/images/demo_result.jpg)

---

## 1. 功能特性

| 能力 | 说明 |
| --- | --- |
| 视频输入 | 本地视频文件（mp4/avi/mov/mkv/flv/wmv），支持抽帧、限帧、循环、缩放 |
| 多类别检测 | 默认检测 COCO `person / bicycle / car / motorcycle / bus / truck` 六类 |
| 多目标追踪 | ByteTrack 二次匹配；遮挡、短时漏检后仍尽量保持同一 `track_id` |
| 唯一进入计数 | 每条轨迹只计一次；`min_hits` 过滤误检；ROI 限定统计区域 |
| 断轨去重 | 新 ID 若在时间窗内出现在已计目标的原位置附近，判为同一目标，不重复计数 |
| 分类统计 | 行人、车辆分别累计，并给出小汽车/摩托车/公交车/卡车/自行车细分 |
| 可视化 | 按类别着色检测框、中文类别名、ID、置信度、轨迹尾迹、统计区域、实时 HUD |
| 结果留存 | 标注视频、进入事件 CSV、逐帧 CSV、汇总 JSON、运行日志 |
| 可配置/可测试 | 参数集中在 YAML；命令行临时覆盖；41 个纯逻辑单元测试 |
| 兼容性 | 保留经典越线计数 `LineCounter`，可作为对比实验或二次开发基础 |

### 识别类别

| 大类 | COCO 类别 ID | 中文名 |
| --- | --- | --- |
| 行人 | 0 | 行人 |
| 车辆 | 1 | 自行车 |
| 车辆 | 2 | 小汽车 |
| 车辆 | 3 | 摩托车 |
| 车辆 | 5 | 公交车 |
| 车辆 | 7 | 卡车 |

> 骑车人可能同时被检测为 `person` 和 `motorcycle` 两个框，系统按两个大类分别统计，
> 这是目标检测的类别语义，不属于重复计数。

---

## 2. 系统架构

```
输入视频 ──► 视频采集 ──► YOLO 检测 ──► ByteTrack 追踪 ──► 唯一进入计数 ──► 可视化 ──► 日志/视频
             VideoSource   YoloDetector    ByteTracker      EntryCounter    Visualizer   FlowLogger
                                                   │
                                                   └──────────► Pipeline 统一编排 ◄── Config
```

| 模块 | 文件 | 主类 | 职责 |
| --- | --- | --- | --- |
| 类别映射 | `src/classes.py` | 函数集合 | COCO 类别 -> 行人/车辆 |
| 配置 | `src/config.py` | `Config` | YAML 读取、命令行覆盖、参数校验 |
| 视频采集 | `src/video_source.py` | `VideoSource` | 打开视频、帧率/分辨率、抽帧、迭代 |
| YOLO 检测 | `src/detector.py` | `YoloDetector` | 加载权重，单帧多类别检测 |
| 追踪 | `src/tracker.py` | `ByteTracker` | 检测 + 关联，输出带 `track_id` 的 `Track` |
| 计数 | `src/counter.py` | `EntryCounter` | 首次进入计数、ROI、断轨去重；另保留 `LineCounter` |
| 可视化 | `src/visualizer.py` | `Visualizer` | 框、类别、ID、轨迹、ROI、HUD、"+1" |
| 日志存储 | `src/record_logger.py` | `FlowLogger` | 事件 CSV、逐帧 CSV、汇总 JSON、运行日志 |
| 流程编排 | `src/pipeline.py` | `Pipeline` | 模块装配、主循环、资源生命周期 |
| 工具 | `src/utils.py` | 纯函数 | 几何计算、IOU、区域裁剪、FPS 统计 |

**设计要点**

- **检测与追踪分离**：`YoloDetector` 可单独用于精度评测；`ByteTracker` 复用同一个模型实例，避免重复加载。
- **计数与追踪解耦**：`EntryCounter.update()` 只依赖 `Track` 列表，可替换为任意追踪器。
- **只读可视化**：`Visualizer` 不修改业务状态；无显示器时可关闭 `--show`。
- **数据可追溯**：所有数字都来自 `events_*.csv`，可用 Excel/pandas 复核。

---

## 3. 目录结构

```
pedestrian-flow-yolov8-main/
├── main.py                     # 命令行入口
├── requirements.txt
├── README.md
├── demo5.mp4                   # 示例视频（2550×1592，59.3fps，478 帧）
├── configs/
│   ├── default.yaml            # 全部可调参数
│   └── bytetrack.yaml          # ByteTrack 调优参数
├── src/
│   ├── classes.py              # 类别映射
│   ├── config.py
│   ├── video_source.py
│   ├── detector.py
│   ├── tracker.py
│   ├── counter.py              # EntryCounter + LineCounter
│   ├── visualizer.py
│   ├── record_logger.py
│   ├── pipeline.py
│   └── utils.py
├── data/
│   └── models/yolov8n.pt       # YOLOv8n 权重
├── output/                     # 运行结果（按时间戳分子目录）
├── docs/
│   ├── 数据契约.md
│   ├── 开发计划.md
│   └── images/
├── tools/
│   └── plot_counts.py          # 从事件 CSV 生成累计客流曲线（可选）
└── tests/
    ├── test_counter.py         # LineCounter 几何/冷却
    ├── test_entry_counter.py   # 唯一进入/ROI/去重
    └── test_config.py          # 配置与几何工具
```

---

## 4. 环境与安装

### 4.1 已验证环境

本机已验证可用的解释器（依赖已装好）：

```powershell
E:\python\作业\.venv64\Scripts\python.exe -c "import torch, cv2, ultralytics; print(torch.__version__, cv2.__version__, ultralytics.__version__)"
# 2.15.0+cpu / 5.1.0 / 8.4.223
```

> 用系统自带的 `python` 可能缺少 numpy/torch。**请使用装好依赖的解释器**，
> 或在项目里新建虚拟环境后按下面步骤安装。

### 4.2 新建虚拟环境

```powershell
python -m venv .venv
.venv\Scripts\activate

# 先装 PyTorch（CPU 版即可运行）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 再装其余依赖
pip install -r requirements.txt
```

### 4.3 模型权重

仓库已包含 `data/models/yolov8n.pt`（约 6 MB）。若缺失，首次运行 Ultralytics 会自动下载；
国内网络可手动下载：

```powershell
curl -L -o data/models/yolov8n.pt "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt"
```

### 4.4 测试视频

`demo5.mp4` 已放在项目根目录。换成自己的视频时，用 `-s` 指定，并按实际分辨率调整
`counter.roi`（设为 `null` / `--no-roi` 表示整帧统计）。

---

## 5. 运行方式

### 5.1 最简运行

双击项目根目录的 `run.bat` 即可（会自动选择可用的 Python 解释器），
或在终端执行：

```powershell
E:\python\作业\.venv64\Scripts\python.exe main.py
```

等价于：

```powershell
python main.py -s demo5.mp4 -c configs/default.yaml
```

结果写入 `output/run_YYYYmmdd_HHMMSS/`。

### 5.2 实时窗口查看

```powershell
python main.py --show
```

按 `q` 或 `Esc` 退出；退出前会自动保存已有结果。无 GUI 环境请去掉 `--show`。

### 5.3 快速验证（只跑 100 帧、不保存视频）

```powershell
python main.py --max-frames 100 --no-save-video --log-level DEBUG
```

### 5.4 调整统计区域

`--roi x1,y1,x2,y2` 按**原始视频分辨率**填写；`--no-roi` 表示整帧：

```powershell
python main.py --roi 0,140,2550,1450
python main.py --no-roi
```

> 配置里的 ROI 会按 `source.resize` 自动缩放，不需要手动换算。

### 5.5 调高检出率 / 减少误检

```powershell
# 远处小车多：提高分辨率、降低阈值
python main.py --imgsz 1536 --conf 0.2

# 误检多：提高阈值
python main.py --conf 0.4
```

### 5.6 作为模块调用

```python
from src.config import Config
from src.pipeline import Pipeline

cfg = Config.from_yaml("configs/default.yaml")
result = Pipeline(cfg).build().run()
print(result["person_count"], result["vehicle_count"])
```

### 5.7 在 PyCharm 中运行并实时查看识别过程

**第 1 步：打开项目**

PyCharm → `File` → `Open`，选择包含 `main.py` 的项目根目录：

```text
...\pedestrian-flow-yolov8-main\pedestrian-flow-yolov8-main
```

**第 2 步：设置解释器**

`File` → `Settings`（`Ctrl+Alt+S`）→ `Project` → `Python Interpreter` →
`Add Interpreter` → `Add Local Interpreter` → `System Interpreter`，选择：

```text
E:\python\作业\.venv64\Scripts\python.exe
```

如果已有虚拟环境，也可以选 `Existing environment` 指向同一个 `python.exe`。

**第 3 步：新建运行配置**

`Run` → `Edit Configurations` → `+` → `Python`，按下表填写：

| 项 | 填写内容 |
| --- | --- |
| Name | `行人车辆检测-实时显示` |
| Script path | 项目根目录下的 `main.py` |
| Parameters | `--show` |
| Working directory | 项目根目录（`main.py` 所在目录） |
| Python interpreter | 第 2 步的解释器 |

点击 `Apply` → `OK`，然后点击绿色三角 `Run`（`Shift+F10`）。

**第 4 步：看识别过程**

运行后会弹出一个名为 `pedestrian_flow` 的 OpenCV 窗口，逐帧显示：

- 行人/车辆检测框、中文类别、ID、置信度；
- 轨迹尾迹；
- 统计区域；
- 左上角“行人 / 车辆 / 合计 / FPS / 帧号”；
- 新目标进入时的 “+1”。

窗口按 `q` 或 `Esc` 退出。窗口默认按最大宽度 1280 等比缩放（2550×1592 → 约 1280×799），可在
`configs/default.yaml` 的 `visualizer.display_width` 调整，
或命令行加 `--display-width 1600`。

**第 5 步：看保存下来的视频**

即使关掉实时窗口，标注视频仍会保存到：

```text
output/run_YYYYmmdd_HHMMSS/videos/annotated_demo5.mp4
```

在 PyCharm 左侧 `Project` 面板找到该文件，右键 → `Open In` → `Explorer`，
用系统播放器打开即可。PyCharm 本身不内置视频播放器。

**常见问题**

- **Run 之后没有窗口**：确认 `Parameters` 里写了 `--show`，而不是只写了 `main.py`；
  确认使用的是装了 opencv 的解释器；不要勾选 `Run with Python Console` 以外的特殊模式。
- **窗口太大/太小**：加 `--display-width 1280`，或改 `configs/default.yaml`。
- **窗口一闪而过**：视频只有 8 秒，处理完就会关闭；可加 `--loop` 循环播放，
  或先 `--max-frames 100 --show` 快速预览。
- **只想快速看效果**：`Parameters` 填 `--show --max-frames 100 --no-save-video`，
  几秒就能看完前 100 帧。
- **报 `ModuleNotFoundError`**：PyCharm 解释器选错了，重新选
  `E:\python\作业\.venv64\Scripts\python.exe`。

---

## 6. 参数说明

命令行优先级：**命令行 > configs/default.yaml > 代码默认值**。

### 6.1 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-s, --source` | `demo5.mp4` | 本地视频路径 |
| `--loop` | 关 | 播放结束后循环 |
| `--max-frames` | `0` | 最多处理帧数，0 = 全部 |
| `--skip-frames` | `0` | 抽帧间隔，2 = 每 2 帧取 1 帧 |
| `-c, --config` | `configs/default.yaml` | 配置文件 |

### 6.2 检测与追踪

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-m, --model` | `data/models/yolov8n.pt` | 权重；`yolov8s/m` 更准但更慢 |
| `--conf` | `0.25` | 置信度阈值 |
| `--iou` | `0.50` | NMS 的 IoU 阈值 |
| `--imgsz` | `1280` | 推理尺寸（32 的倍数）；远处小目标建议 1280/1536 |
| `--device` | `cpu` | `cpu` / `0` / `0,1` |
| `--classes` | `0 1 2 3 5 7` | 参与检测的 COCO 类别 |
| `--tracker` | `configs/bytetrack.yaml` | 追踪配置文件 |

### 6.3 统计

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--roi` | `0,140,2550,1450` | 统计区域（原始分辨率），只统计脚点落入区域的目标 |
| `--no-roi` | — | 整帧统计 |
| `--min-hits` | `3` | 轨迹连续出现 N 帧后才允许计数，过滤偶发误检 |
| `--dedupe-window` | `0.8` | 断轨换 ID 去重时间窗（秒） |
| `--dedupe-iou` | `0.2` | 与已计目标框的 IoU 阈值 |
| `--dedupe-distance` | `0.3` | 中心距 / 目标高度 的阈值 |

### 6.4 输出

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--output-dir` | `output` | 输出根目录 |
| `--save-video` / `--no-save-video` | 保存 | 是否写标注视频 |
| `--show` | 关 | 实时窗口（按 q/Esc 退出） |
| `--display-width` | `1280` | 实时窗口最大宽度；0 表示原分辨率 |
| `--log-interval` | `30` | 每 N 帧写一条逐帧 CSV；0 = 只写进入事件 |
| `--log-level` | `INFO` | DEBUG/INFO/WARNING/ERROR |

---

## 7. 输出说明

每次运行生成独立目录：

```
output/run_20261201_234500/
├── videos/annotated_demo5.mp4          # 标注视频（框、ID、轨迹、ROI、HUD）
├── logs/events_20261201_234500.csv     # 每个新目标一行
├── logs/frames_20261201_234500.csv     # 逐帧抽样统计
├── logs/run_20261201_234500.log        # 运行日志
└── reports/summary_20261201_234500.json# 汇总 + 参数快照
```

### 7.1 进入事件表 `events_*.csv`

| 字段 | 含义 |
| --- | --- |
| `frame_index` | 事件发生的源帧号 |
| `timestamp_ms` | 相对视频开头的毫秒时间戳 |
| `track_id` | 该目标的追踪 ID |
| `cls_id` | COCO 类别 ID |
| `class_name` | 英文类别名（person/car/...） |
| `category` | `person` / `vehicle` |
| `px, py` | 计数时脚点坐标 |
| `person_total / vehicle_total / total` | 事件发生后的累计值 |

同一 `track_id` 在事件表中最多出现一次，这是"不重复计数"的直接证据。

### 7.2 逐帧表 `frames_*.csv`

`person_in_frame / vehicle_in_frame` 是当帧画面内检测到的数量；
`person_total / vehicle_total` 是累计进入数量。

### 7.3 汇总 `summary_*.json`

包含 `person_count`、`vehicle_count`、`total_count`、`class_counts`、帧数、耗时、
平均 FPS、ROI、去重后目标数、完整参数快照。

---

## 8. 计数原理

### 8.1 为什么用"进入统计区域"而不是"每帧计数"

每帧都数会把同一个人重复计几十次；按 `track_id` 去重后，一个目标只会在
第一次满足条件时产生一条事件。`min_hits` 用来排除只出现 1~2 帧的误检框。

### 8.2 判定流程

对每一帧的每条轨迹：

1. **类别归属**：`cls_id -> person / vehicle`；轨迹前几帧的类别投票取多数，
   防止骑车人在 person / motorcycle 之间跳变导致归类抖动。
2. **进入区域**：脚点（框底边中点）落在 `roi` 内。
3. **稳定确认**：`track.age >= min_hits`。
4. **唯一性**：该 `track_id` 尚未计数，且没有匹配到最近计过的同一物理目标。
5. **计数**：`person_total` 或 `vehicle_total` 加 1，写 CSV，画面弹 "+1"。

### 8.3 断轨换 ID 去重

ByteTrack 在遮挡、漏检后会分配新 ID。`EntryCounter` 为每个已计目标保存
"最后位置 + 最后出现帧号"；新 ID 若同时满足：

- 与某个已计目标同大类；
- 距其最后出现不超过 `dedupe_window_sec`；
- 检测框 IoU ≥ `dedupe_iou`，或中心距 ≤ `dedupe_distance_ratio × 目标高度`；

则判为同一目标，只把新 ID 映射过去，**不增加计数**。

> 并排出现的两个目标不会因为"离得近"被合并：同一帧内只认高度重叠（IoU ≥ 0.5）的重复框。

### 8.4 当前实现的边界

- 目标真正离开画面很久后再次进入，会被视为一次新的进入（符合"进入事件"语义）。
- 极端遮挡下若新旧框既无重叠、距离又超过阈值，仍可能多计 1 次；可通过增大
  `dedupe_window` / `dedupe_distance` 缓解，但会提高误合并风险。
- 行人类别统计所有 COCO `person`，包括骑车人；需要"纯步行行人"时可叠加姿态/比例过滤。

---

## 9. 示例视频实测

![检测结果](docs/images/demo_result.jpg)

| 指标 | 结果 |
| --- | --- |
| 视频 | `demo5.mp4`，2550×1592，59.3 fps，478 帧 |
| 模型 | YOLOv8n，`imgsz=1280`，`conf=0.25`，CPU |
| 行人 | **51 人** |
| 车辆 | **46 辆**（小汽车 35、摩托车 6、公交车 3、卡车 2、自行车 0） |
| 合计 | **97** |
| 处理速度 | 478 帧 / 70.7 s，约 **6.8 fps**（含绘制与 2550×1592 视频写盘） |
| 去重 | 110 个 ByteTrack 轨迹 ID，经 `EntryCounter` 合并/过滤后为 97 个目标 |

> 数字来自 `output/run_20261201_234736/reports/summary_20261201_234736.json`。
> 换视频/换参数后请以新的 `summary_*.json` 为准。

![累计客流曲线](docs/images/counts_curve.png)

生成累计客流曲线（可选）：

```powershell
python tools/plot_counts.py output/run_20261201_234736
# 输出 output/run_.../reports/counts_curve.png
```

---

## 10. 测试

```powershell
# 项目内无 pytest 时可直接运行（每个测试文件都带 __main__ 运行器）
python -m tests.test_entry_counter
python -m tests.test_config
python -m tests.test_counter
```

或安装 pytest 后统一运行：

```powershell
pip install pytest
pytest -q
```

覆盖点：

- 行人/车辆各只计一次；多类别分别统计；
- `min_hits` 延迟计数；ROI 内外过滤；
- 断轨换 ID 不重复计数；远处新目标正常计数；
- 并排目标不被误合并；同帧重复框被去重；
- 超过去重时间窗后允许再次计数；
- 类别投票、时间戳、重置、非法参数；
- `LineCounter` 的越线方向、抖动、冷却与边界输入。

---

## 11. 性能调优

| 现象 | 调优 |
| --- | --- |
| CPU 太慢 | `--imgsz 960`、`--no-save-video`；或改用 GPU `--device 0` |
| 远处小车漏检 | `--imgsz 1536`、`--conf 0.2`，换 `yolov8s` |
| 同一目标被计多次 | 增大 `--dedupe-window`、`--dedupe-distance`；检查 `track_buffer` 是否匹配帧率 |
| 并排目标少计 | 降低 `--dedupe-distance`；同一帧重复框判定阈值在 `EntryCounter._find_match` |
| 统计区域不对 | 先用 `--show` 看画面，按原始分辨率改 `--roi` 或 `--no-roi` |
| 视频读不出 | 转 H.264：`ffmpeg -i in.mp4 -c:v libx264 -c:a copy out.mp4` |

---

## 12. 常见问题

**Q1：`ModuleNotFoundError: No module named 'torch'` / `numpy` 报错？**
用错解释器了。使用已装依赖的 `E:\python\作业\.venv64\Scripts\python.exe`，或在项目里
按第 4 节新建虚拟环境。

**Q2：`ModuleNotFoundError: No module named 'lap'`？**
```powershell
pip install lapx
```
ByteTrack 的匈牙利匹配依赖它，不能跳过。

**Q3：中文显示成方框？**
系统缺少中文字体。Windows 使用 `C:/Windows/Fonts/msyh.ttc`；Linux 安装
`fonts-wqy-zenhei`。代码找不到字体时会退化为英文，不会崩溃。

**Q4：输出视频很大？**
2550×1592、59fps 的 mp4v 视频体积较大。可降低输出分辨率（`source.resize`）、
抽帧（`--skip-frames 2`）或改用 H.264 编码器。

**Q5：`--roi` 写多少？**
```powershell
python -c "import cv2; c=cv2.VideoCapture('demo5.mp4'); print(c.get(3), c.get(4))"
```
按打印的宽高填写；或者直接 `--no-roi`。

**Q6：为什么第 0 帧就有计数？**
统计开始时已经在画面内的目标，在连续出现 `min_hits` 帧后同样计为一次"在画面中
出现"。如果只想统计后来进入的目标，可把 ROI 设为画面中央区域，或后续扩展
"首次检测必须靠近画面边界"的规则。

---

## 13. 与课程设计章节的对应

| 报告章节 | 对应内容 |
| --- | --- |
| 需求分析 | 第 1 节功能特性、第 6 节参数 |
| 总体设计 | 第 2 节架构与模块表、第 3 节目录 |
| 详细设计 | 第 8 节计数原理、`counter.py` 去重逻辑、类图/时序图 |
| 软件实现 | 第 5 节运行方式、`src/` 源码、标注视频截图 |
| 综合测试 | 第 10 节单元测试、第 9 节实测、参数对比实验 |
| 软件维护 | 第 11 节调优、第 12 节 FAQ、第 14 节扩展 |

---

## 14. 扩展方向

- 多区域统计：多个 `EntryCounter` 分别统计不同出入口；
- 越线 + 区域双模式：复用 `LineCounter`，按方向统计进出；
- 热力图：累积脚点生成客流热力图；
- Web 看板：Flask/FastAPI 读取 `events_*.csv` 做实时曲线；
- 纯行人过滤：对 `person` 框与车辆框做重叠判定，剔除骑车人；
- 精度评估：接入 MOT17 标注计算 MOTA / IDF1。

---

## 15. 参考资料

1. Jocher G., et al. *Ultralytics YOLOv8* (2023). https://github.com/ultralytics/ultralytics
2. Zhang Y., et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
3. Redmon J., et al. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
4. OpenCV Documentation. https://docs.opencv.org/4.x/

---

*本项目为课程设计教学用途，代码按软件工程规范模块化组织，可在此基础上继续扩展。*
