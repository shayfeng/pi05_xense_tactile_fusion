# Xense SDK 文档

完整的双进程无损采集、FFV1检查和离线HDF5处理步骤见
[`../XENSE_DATA_COLLECTION_GUIDE.md`](../XENSE_DATA_COLLECTION_GUIDE.md)。

**如有使用问题，请添加微信 qjrobot9966 来交流**

SDK开发文档和软件操作手册更新至： https://xensesdk-cn.readthedocs.io/zh-cn/latest/

## 概述

**Xense SDK** 是一款为触觉-视觉传感器和可视化工具设计的开发工具包，旨在帮助高效且无缝地将其集成到应用程序中。

---

## 安装指南

### 步骤 1: 准备 Python 开发环境

推荐使用 **Anaconda**，并使用 Python 版本 **3.9** 或 **3.10**。

```bash
# 进入 Xense SDK 目录
cd xensesdk

# 创建并激活虚拟环境
conda create -n xenseenv python=3.9
# or conda create -n xenseenv python=3.10
conda activate xenseenv
```

---

### 步骤 2: 安装 CUDA 工具包和 cuDNN

SDK 需要 **onnxruntime_gpu**，以及配套的**cudnn、 cudatoolkit**。根据您的环境，选择以下安装方式：

#### 选项 1: onnxruntime_gpu>1.18.0

1. 安装所需版本：
   ```bash
   # 这个例子使用cuda12.9
   conda install nvidia/label/cuda-12.9.0::cuda-toolkit nvidia::cudnn
   ```
2. 将cuda的路径加入环境变量 ‘LD_LIBRARY_PATH‘：
   ```bash
   # linux里可以运行如下命令
   export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64 #（临时）
   mkdir -p $CONDA_PREFIX/etc/conda/activate.d && echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$LD_LIBRARY_PATH' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh #（永久）
   ```

#### 选项 2: onnxruntime_gpu==1.18.0 (50系列显卡不可用)

1. 搜索所需版本：
   ```bash
   conda search cudnn
   conda search cudatoolkit
   ```
2. 安装所需版本：
   ```bash
   conda install cudnn==8.9.2.26 cudatoolkit==11.8.0
   ```

---

### 步骤 3: 安装 Xense SDK 包

将 SDK 包安装到您的环境中：

XenseSDK在2.0.0版本以后提供多种安装选项，可通过 pip extras 安装额外功能：

- 核心包： ``pip install xensesdk``
- 可视化： ``pip install xensesdk[viz]``
- ONNX 推理： ``pip install xensesdk[onnx]``
- 完整安装： ``pip install xensesdk[full]``

```bash
# 从 PyPI 安装
pip install xensesdk[full] -i https://repo.huaweicloud.com/repository/pypi/simple/
```
或:
```bash
# 从本地目录安装
pip install xensesdk-x.x.x-cp39-cp39-win_amd64.whl[full] # (对于定制软件包)
```

---

### 步骤 4: ubuntu环境注意事项

在ubuntu环境下初次安装 `>=1.6.7` 的xensesdk时，先执行下方脚本才能正常使用。
```
#!/bin/bash

# 1) 创建组（若已存在不会报错）
sudo groupadd -f xense

# 如果规则文件已存在，先删除（可选）
if [ -f '/etc/udev/rules.d/99-xense.rules' ]; then
    echo "Udev rule already exists, removing old one..."
    sudo rm /etc/udev/rules.d/99-xense.rules
fi

# 2) 写 udev 规则（匹配 vendor id 3938，适用于所有当前和将来 Xense 设备）
sudo tee /etc/udev/rules.d/99-xense.rules > /dev/null <<EOF
# 99-xense.rules - allow users in 'xense' group to access Xense Robotics USB devices
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="3938", MODE="0660", GROUP="${USER}"
EOF

# 3) 重新加载 udev 规则并触发（使规则生效）
sudo udevadm control --reload-rules
sudo udevadm trigger


echo "Xense udev rule installed. Please reboot"
```
执行完上述操作后重启电脑

## 示例程序

### 实时视触觉图像（本机 OG000692 / OG000691）

`Sensor.OutputType.Rectify` 是 SDK 标定、裁切后的实时视触觉 BGR 图像，官方文档给出的形状为 `(700, 400, 3)`。查看器默认在每个传感器一行显示 `Rectify / Depth / Force`，并叠加六维 `ForceResultant`：

```bash
cd /path/to/xensesdk
./.venv/bin/python Examples/view_tactile_sdk.py
```

默认同时显示 `OG000692` 和 `OG000691`。只看一个传感器：

```bash
./.venv/bin/python Examples/view_tactile_sdk.py OG000692
```

按 `q` 或 `Esc` 退出；按 `s` 保存校正图 PNG，以及包含 `depth`、`force`、`force_resultant`、`timestamp` 的 NPZ。无显示器采集验证可使用：

```bash
./.venv/bin/python Examples/view_tactile_sdk.py --headless --max-frames 100
```

核心读取方式是：

```python
sensor = Sensor.create("OG000692")
try:
    image, depth, force, resultant, timestamp = sensor.selectSensorInfo(
        Sensor.OutputType.Rectify,
        Sensor.OutputType.Depth,
        Sensor.OutputType.Force,
        Sensor.OutputType.ForceResultant,
        Sensor.OutputType.TimeStamp,
    )
finally:
    sensor.release()
```

如只需校正彩色图、不需 ONNX 推理：

```bash
./.venv/bin/python Examples/view_tactile_sdk.py --rectify-only
```

### Xense 版 TactileReflex

[`tactile_reflex_xsense.py`](tactile_reflex_xsense.py) 模仿仓库根目录的 `tactile_reflex_v3.py`，保留 `IDLE -> CLOSING -> HOLDING`、防滑收紧、CoP 减压、法向力保护、Piper 控制、GUI 和 CSV。感知量改为 XenseSDK 原生输出：

当前隔离环境已安装 `xensesdk 2.1.2`、`onnxruntime-gpu 1.23.2`、
`piper-sdk 0.6.1` 和 `python-can 4.6.1`。在新环境中可安装：

```bash
python -m pip install 'xensesdk[onnx]==2.1.2' 'piper-sdk==0.6.1'
```

RTX 50 系列需在上一步之后覆盖 XenseSDK 拉取的旧版 ONNX Runtime。本机
RTX 5090 已验证 `onnxruntime-gpu 1.23.2`、CUDA 12.8 和 cuDNN 9.1：

```bash
python -m pip install 'nvidia-cudnn-cu12==9.1.1.17'
python -m pip install --no-deps --upgrade 'onnxruntime-gpu==1.23.2'
```

脚本会在 Xense 创建推理会话前预载 pip 安装的 NVIDIA 动态库，并强制使用
`CUDA_MODULE_LOADING=LAZY`。默认 `--infer-device auto` 优先 GPU、失败时明确告警；
需要禁止静默回退 CPU 时使用 `--infer-device cuda`。两只传感器均会通过 SDK 的
`infer_engine_using_gpu` 状态进行最终校验。

坐标与指标定义如下。这里必须区分 SDK 图像坐标与本机的物理坐标：

- XenseSDK `Marker2D[..., 0]` 是 `u = image x`，对应图像左右方向，向右为正；
  `Marker2D[..., 1]` 是 `v = image y`，对应图像上下方向，向下为正。
- 对于当前安装，物理 `Y` （竖直）对应图像 `u`，物理 `X`
  （水平）对应图像 `v`。因此，真实竖直运动在画面中表现为
  左右运动，真实水平运动在画面中表现为上下运动。
- `Sx`/`Sy` 是 `Marker2D - Marker2DInit` 映射到物理 `X/Y` 后的
  **静态剪切位移**，单位为 rectified pixel；它们不是逐帧滑动速度。
- `SlipX`/`SlipY` 是相邻已消费帧的 `Marker2D` 差分映射到物理
  `X/Y` 后的逐帧运动幅值，并除以 `sequence_gap`，单位为
  `px/source-frame`。它们是非负阈值量；有符号方向另记为
  `SlipX_signed`/`SlipY_signed`。防滑收紧使用物理竖直分量 `SlipY`，
  而不再使用静态 `Sy`。
- `CoP_vertical` 是物理竖直方向的压力中心，因此在固定的
  `Marker2DInit` 网格上使用 `u = image x`，而不是 `v = image y`。
  当前 marker 的切向位移不会被误算成压力中心移动。
- `Fn` 是无接触基线扣除后的 `ForceResultant[2]` 压缩分量。

`Sx`/`Sy`、`SlipX`/`SlipY` 和 CoP 均在 marker 网格上使用基线扣除后的
正法向 `Force[..., 2]` 做加权平均。这样只有真正承载的区域主导结果，
也避免大量未动 marker 使全区中位数长期为零。卸载标定还会为每个 marker
的两个分量分别建立速度噪声死区，再进行压力加权，避免单点抖动在加载后
因权重集中而误触发防滑。主循环如果跳过了
SDK source frame，会使用 `sequence_gap` 归一化逐帧差分，因此
`SlipX`/`SlipY` 不会随主循环取帧间隔而改变量纲。CSV 另外保存两侧
六维合力、SDK/主机时间戳、帧龄、左右帧偏差和最大深度。

与这些物理量相关的命令行参数为：

- `--slip-y-th`：`SlipY` 触发防滑收紧的阈值；
- `--slip-y-quiet`：允许 `CoP_vertical` 减压动作的 `SlipY` 安静阈值；
- `--cop-vertical-dec-th`：触发减压的有符号 `CoP_vertical` 变化阈值；
- `--left-sx-sign`/`--left-sy-sign` 和
  `--right-sx-sign`/`--right-sy-sign`：左右传感器物理 `X/Y` 的有符号方向，
  每项只能取 `-1` 或 `+1`。本机实测默认值为左侧 `(X,Y)=(+1,-1)`、
  右侧 `(X,Y)=(+1,+1)`，使真实向下滑移在两侧的 `Sy`、`SlipY_signed`
  和 `CoP_vertical` 都是正方向。`SlipY` 本身是无符号幅值，始终非负。

官方文档没有声明 `Force`/`ForceResultant` 的物理单位，因此程序和日志使用 **SDK force units**，不可直接照搬原版基于图像灰度的 `fn_stop=1.3` 和 `fn_protect=40`。

夹爪闭合时的两个力阈值采用不同信号和优先级：

- `--fn-stop` 使用 EMA 平滑后的 `Fn`。左侧或右侧任意一侧同时满足有效接触
  （合力超过接触阈值且至少 3 个有效 Force 单元）和 `Fn >= fn-stop`，就停止继续
  闭合并由 `CLOSING` 进入 `HOLDING`；不要求另一侧也达到阈值。
- `--fn-protect` 使用未平滑的瞬时 `Fn_raw`。只要任意一侧
  `Fn_raw >= fn-protect`，无论正在 `CLOSING` 还是 `HOLDING`，都会优先执行
  `PROTECT`：降低 effort 并向张开方向退一步。它不依赖双侧接触判定。

因此必须保持 `0 < fn-stop < fn-protect`。CSV 中的 `stopL`、`stopR`、
`stop_any` 可以确认是哪一侧触发正常停止；`Fn_raw_max` 用于检查保护触发。

先确保两侧表面完全无接触，运行只读验证（默认不会连接或控制 Piper）：

```bash
cd /path/to/xensesdk
./.venv/bin/python tactile_reflex_xsense.py \
  --infer-device cuda --headless --max-frames 300 \
  --out-csv logs/xsense_threshold_calibration.csv
```

GUI 只读模式：

```bash
./.venv/bin/python tactile_reflex_xsense.py --infer-device cuda
```

此命令不会连接 Piper，界面底部显示 `SIM/SENSE-ONLY`；按 `s` 只运行
CLOSING 策略仿真和虚拟位置更新，不会让实体夹爪运动。实体控制必须使用下文的
`--enable-piper --confirm-force-thresholds --confirm-axis-mapping`，并先完成力阈值标定与坐标符号确认。

首次在新 GPU 上加载 `normal` 模型可能需要几十秒；传感器启动超时默认已放宽为
60 秒，可按需使用 `--sensor-open-timeout 120`。正常启动时应同时看到两次
`Infer session using GPU` 和一行
`Xense inference device: GPU (verified for both sensors)`。

根据只读日志和已知载荷实验确定 `Fn` 阈值后，才显式启用 Piper：

```bash
./.venv/bin/python tactile_reflex_xsense.py \
  --enable-piper --confirm-force-thresholds --confirm-axis-mapping \
  --fn-stop 0.05 --fn-protect 0.5
```

GUI 按键与原版一致：`s` 开始、`r` 张开并在无接触条件下重新标定、`q/Esc` 退出并张开。无 GUI 自动开始需要同时明确指定运动开关：

```bash
./.venv/bin/python tactile_reflex_xsense.py \
  --headless --auto-start --enable-piper \
  --confirm-force-thresholds --confirm-axis-mapping \
  --fn-stop 0.10 --fn-protect 5.0
```

安全差异：Piper 默认禁用，并且必须同时显式确认力阈值和物理坐标映射；
标定后丢弃两侧标定期间发布的缓存帧，只消费左右递增 sequence 的新帧，
并按跳过的 source frame 数归一化 `SlipX`/`SlipY`；自适应基线只在 IDLE 更新；每只
Sensor 的创建、标定、读取和释放固定在同一 worker 线程；过期、超时、左右帧偏差
过大、NaN 或 SDK 异常都会停止控制循环；`Fn PROTECT` 使用未平滑的瞬时力，并在
CLOSING/HOLDING 均为真正互斥的最高优先级。GUI 仅在整体接触判定成立时叠加
Force 热图，并平滑显示色标，避免无接触 Force 噪声被放大成闪烁色块。

### 手动实时控制与实时触觉画面

[`tactile_manual_xsense.py`](tactile_manual_xsense.py) 提供与 Xense 版
TactileReflex 相同的双传感器实时画面、触觉指标和 CSV 记录，但夹爪只响应人工按键。
`Sy`、`SlipY`、CoP 等触觉量只用于显示和记录，不会自动闭合夹爪或增加 effort；
唯一允许的自动动作是触觉保护触发后的张开和降低 effort。

先确保两侧传感器表面完全无接触。推荐使用 GPU 运行只读 GUI：

```bash
cd /path/to/xensesdk
./.venv/bin/python tactile_manual_xsense.py --infer-device cuda
```

这条命令是 `SENSE ONLY`，不会连接 Piper，也不会让实体夹爪运动。无显示器时可用
以下命令检查双传感器采集；`--infer-device cuda` 要求两只传感器都使用 GPU，
如允许 GPU 不可用时回退 CPU，可改为默认的 `--infer-device auto`：

```bash
./.venv/bin/python tactile_manual_xsense.py \
  --infer-device cuda --headless --max-frames 300
```

确认 70 mm 初始目标的运动路径无障碍、力阈值已经标定且物理轴方向已经核对后，
才启用 Piper 手动控制：

```bash
./.venv/bin/python tactile_manual_xsense.py \
  --infer-device cuda \
  --enable-piper \
  --confirm-manual-control \
  --confirm-force-thresholds \
  --confirm-axis-mapping \
  --fn-stop 0.05 \
  --fn-protect 0.5
```

启用 Piper 必须使用 GUI，并且必须同时给出以上三个确认开关。程序先完成双 Xense
无载标定，再连接 Piper、清错并把初始目标发送为 **70 mm**；这不是自动抓取，
此后只有按键才会向闭合方向改变目标。默认运动范围为 20--100 mm、位置步长为
1 mm、effort 为 1200。启动位固定为 70 mm，故障安全全开位固定为 Piper 的
100 mm 物理位置；命令行不会允许覆盖这两个安全不变量。

GUI 按键如下：

- `O`：相对新鲜的实际反馈位置张开一步；反馈不可信时直接命令 100 mm 全开；
- `C` 或 `P`：闭合一步；
- `I`：回到 70 mm 初始目标；
- `Space`：紧急完全张开；
- `-` / `+`：减小 / 增大位置步长；
- `[` / `]`：降低 / 增加 effort；降低 effort 时也会把位置目标修正为不小于
  实际位置，避免重发一个仍在闭合的旧目标；若反馈不可信则会同时命令
  100 mm 全开；
- `R` 或 `B`：在两侧均无接触时重新标定触觉，检测到接触时会拒绝；
- `Q` 或 `Esc`：退出。

手动模式仍保留两级独立安全限制：

- `STOP` 使用基线扣除并经 EMA 平滑的 `Fn`。左侧或右侧任意一侧同时满足有效
  接触且 `Fn >= --fn-stop`，就阻止继续闭合和增加 effort；如果之前的闭合目标仍在
  执行，则用新鲜的 Piper 实际位置停止追赶，反馈陈旧时改为完全张开。
- `PROTECT` 使用未平滑的瞬时 `Fn_raw`。任意一侧
  `Fn_raw >= --fn-protect` 就锁存保护，只允许张开和降低 effort，并以新鲜的实际
  位置为基准向外退；反馈缺失或陈旧时直接完全张开。默认在力低于
  `0.8 * --fn-protect` 连续 3 帧后解除锁存。

夹爪目标发送后会随正常 15 Hz 控制循环重发（传感器等待期间的安全轮询上限约
20 Hz），直到实际反馈收敛或超时。反馈缺失、陈旧、
故障、驱动未使能或目标超时时，硬件保护会锁存并禁止 `C/P`、`I` 和增加 effort；
尚未完成的闭合目标会用新鲜实际位置停住，实际位置不可信时则改发固定的
100 mm 全开。双 Xense 等待期间也会轮询 Piper；触觉输入超时、stale 或处理异常
时，不会继续遗留或重发一个未完成的闭合目标。

`R/B` 只在 Piper 无 pending 目标、反馈新鲜且已收敛、两侧持续无接触时执行。
运行期使用实时无载帧更新应用层 Force/ForceResultant 与滑动噪声 baseline，
不会再次调用 SDK 零点标定，也不会改变夹爪目标；采样中一旦出现接触就保留旧
baseline 并拒绝本次重标定。静态 `Sx/Sy` 仍相对 SDK 的 `Marker2DInit`，所以
`R/B` 不会强制把静态剪切漂移重新归零；需要更新 SDK marker 零点时应卸载传感器
并重启程序执行启动标定。

阈值单位仍是 **SDK force units**，应满足
`--contact-force < --fn-stop < --fn-protect`，不可未经实测照搬其他传感器的数值。
Piper 故障、未使能或反馈陈旧时，程序也会阻止闭合和增加 effort。

退出时默认保留已经收敛的最后目标，以免正在夹持的物体掉落；但若退出瞬间仍有
未完成的闭合目标，会先用新鲜实际位置停止，反馈不可信时使用 100 mm 故障安全
全开，再断开 Piper。若明确需要退出前重复发送 100 mm 全开目标，请增加
`--open-on-exit`；运行中可随时按 `Space` 紧急张开。

运行硬件无关测试：

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

### 示例源代码

可以在以下目录中查找示例源代码：

```
site-packages/xensesdk/examples/*
```

一个简单的例程如下:

```python
from xensesdk import Sensor
from time import sleep

def main():
    # 1. 创建传感器

    sensor = Sensor.create('OP000064')

    # 2. 读取传感器数据
    #   sensor.selectSensorInfo 可以通过传入 `Sensor.OutputType` 枚举量获取相应的传感器数据, 顺序或者数量无限制
    #   可选的输出类型参考API说明
    while True:
        rectify_img, depth= sensor.selectSensorInfo(Sensor.OutputType.Rectify, Sensor.OutputType.Depth)

        # 数据处理
        # ...
        sleep(0.02)

if __name__ == '__main__':
    main()
```

---

# API 文档

本文件提供了用于处理传感器图像的各类方法，包含深度图生成、差异图计算、标记检测以及传感器数据的综合聚合。

---

## 1. `create` 方法

### 描述

创建一个传感器实例，在结束时请调用`release`。

### 输入参数

* **cam\_id** (`int | str`, 可选): 传感器 ID、序列号或视频路径。默认为 0。
* **use\_gpu** (`bool`, 可选): 是否使用 GPU 推理，默认为 True。
* **config\_path** (`str | Path`, 可选): 配置文件路径或目录。如果是目录，需包含与传感器序列号同名的标定文件。
* **api** (`Enum`, 可选): 相机 API 类型（如 OpenCV 后端），用于指定相机访问方式。
* **check\_serial** (`bool`, 可选): 是否检查传感器序列号，默认 True。
* **rectify\_size** (`tuple[int, int]`, 可选): 校正图像尺寸（宽, 高）。
* **mac\_address** (`str`, 可选): 远程连接使用的相机 MAC 地址。
* **video\_path** (`str`, 可选): 离线模拟的视频路径。

### 返回

* 传感器实例，用于后续数据采集和处理。

### 返回类型

* `Sensor` 对象

### 备注

* 使用完毕后务必调用 `release()` 释放系统资源。


### 示例

```python

# Example 1：  使用传感器序列号（SN）创建实例
from xensesdk import Sensor
sensor = Sensor.create('OP000064') 

# Example 2：  使用相机编号（如 0、1）创建实例
sensor = Sensor.create(0) 

# Example 3： 通过 video_path 加载本地数据（cam_id 设为 None）
sensor = Sensor.create(None, video_path=r"data.h5")

# Example 4： 指定 IP 地址连接远程传感器
sensor =  Sensor.create('OP000064', ip_address="192.168.66.66")
```
#### tips

示例4中的 mac_address 参数兼容设备 IP 地址，如何获取设备 MAC 可参考 EzROS。


---

## 2. `selectSensorInfo` 方法

### 描述

获取指定类型的传感器数据，返回数量和顺序与输入参数一致。

### 输入参数

* **args**: 任意数量的 `Sensor.OutputType` 枚举，用于指定需要获取的数据类型。支持的枚举值及对应数据如下：

    * Rectify: Optional[np.ndarray]          # 校正图像, shape=(700, 400, 3), BGR格式
    * Difference: Optional[np.ndarray]       # 差分图像, shape=(700, 400, 3), BGR格式
    * Depth: Optional[np.ndarray]            # 深度图像, shape=(700, 400), 单位mm

    * Marker2D: Optional[np.ndarray]         # 切向位移, shape=(26, 14, 2)
    * Force: Optional[np.ndarray]            # 三维力分布, shape=(35, 20, 3)
    * ForceNorm: Optional[np.ndarray]        # 法向力分量, shape=(35, 20, 3)
    * ForceResultant: Optional[np.ndarray]   # 六维合力, shape=(6,)

    * Mesh3D: Optional[np.ndarray]           # 当前帧3D网格, shape=(35, 20, 3)
    * Mesh3DInit: Optional[np.ndarray]       # 初始3D网格, shape=(35, 20, 3)
    * Mesh3DFlow: Optional[np.ndarray]       # 网格形变向量, shape=(35, 20, 3)

    * TimeStamp: Optional[float]        # 传感器时间戳，单位s

### 返回

* 所请求的传感器数据（返回数量和顺序与参数一致）

### 备注

* 如果需要同时获取多种类型的数据，请按照例程中的形式用同一次函数调用获取，这样可以保证所有数据来自于同一帧，并且计算速度是最优化的

### 示例

```python
from xensesdk import Sensor
sensor = Sensor.create('OP000064') 
rectify, marker3d, marker3dInit, marker3dFlow, depth = sensor.selectSensorInfo(
    Sensor.OutputType.Rectify, 
    Sensor.OutputType.Marker3D, 
    Sensor.OutputType.Marker3DInit,
    Sensor.OutputType.Marker3DFlow,
    Sensor.OutputType.Depth
)
...
# 释放资源
sensor.release()
```

---

## 3. `calibrateSensor` 方法

### 描述

重新校准传感器，(需在无物理接触时调用)。

---

## 4. `scanSerialNumber` 方法

### 描述

扫描并返回当前设备上所有已连接的传感器信息。

该方法会检测系统中已连接的传感器设备，返回其序列号与对应的相机 ID 映射关系，方便后续通过序列号创建传感器实例。

### 返回

* 包含所有已连接传感器的字典，键为传感器序列号( serial_number )，值为对应的相机 ID( camera_id )
* 返回类型：dict

---


## 5. `getCameraID` 方法

### 描述

获取当前传感器的相机编号。
* 返回:当前传感器的相机编号

---

## 6. `createSolver` 方法

### 描述

工厂方法（类方法），用于从给定的 runtime 配置路径创建一个 SensorSolver 实例。

### 输入参数

* **runtime\_path** (`Union[str, Path]`): 指向 runtime 配置文件的路径。


### 返回

* 成功时返回 SensorSolver 实例，失败时返回 False。
* 类型：SensorSolver | bool
* 抛出：
  * AssertionError -- 解密后的数据格式不正确或缺少必要的 "ConfigManager" 键时触发。
  * Exception -- 读取文件、解密过程中发生错误时触发（具体错误信息会被捕获并打印）。

### 示例

```python
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = Path(SCRIPT_DIR / "test_dir")  # 存放目录
SAVE_DIR.mkdir(parents=True, exist_ok=True)
import cv2
import time
import numpy as np

from xensesdk import Sensor

sensor_id = 'OG000232'

def save_data():
    fps = 30
    duration = 3   # 秒
    frame_interval = 1.0 / fps
    total_frames = fps * duration

    sensor_0 = Sensor.create(sensor_id)
    for i in range(total_frames):
        start_time = time.time()

        # 采集一帧
        rec = sensor_0.selectSensorInfo(Sensor.OutputType.Rectify)

        # 生成文件名
        filename = SAVE_DIR / f"{sensor_id}_{i:03d}.png"

        # 保存图片
        cv2.imwrite(str(filename), rec)
        print(f"Saved {filename}")

        # 控制帧率（30Hz）
        elapsed = time.time() - start_time
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # 导出配置
    sensor_0.exportRuntimeConfig(SAVE_DIR)

    sensor_0.release()

def replay_data():
    sensor_solver = Sensor.createSolver(SAVE_DIR / f"runtime_{sensor_id}")
    for png_file in sorted(SAVE_DIR.glob("*.png")):
        if not png_file.name.endswith("_depth.png"):
            img = cv2.imread(str(png_file), cv2.IMREAD_UNCHANGED)
            depth, force, diff = sensor_solver.selectSensorInfo(
                Sensor.OutputType.Depth,
                Sensor.OutputType.Force,
                Sensor.OutputType.Difference,
                rectify_image=img
            )
            depth_vis = np.clip(depth*200, 0, 255)
            cv2.imwrite(SAVE_DIR / f"{png_file.stem}_depth.png", depth_vis)

    sensor_solver.release()

if __name__ == '__main__':
    save_data()
    replay_data()
    print("Data saved and replayed successfully.")
```

---

## 7. `exportRuntimeConfig` 方法

### 描述

将当前传感器的运行时配置导出到指定目录。

### 输入参数

* **save\_dir** (`Union[str, Path]`，可选): 配置文件保存目录，默认为当前目录。
* **binary** (`bool`，可选): 是否返回二进制加密数据而非保存到文件，默认为 False。


### 返回

* 无
* 抛出：RuntimeError -- 远程连接模式下导出配置失败时抛出。

### Note
* 保存的文件名格式为 "runtime_<序列号>"。

### 示例

```python
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = Path(SCRIPT_DIR / "test_dir")  # 存放目录
SAVE_DIR.mkdir(parents=True, exist_ok=True)
import cv2
import time
import numpy as np

from xensesdk import Sensor

sensor_id = 'OG000232'

def save_data():
    fps = 30
    duration = 3   # 秒
    frame_interval = 1.0 / fps
    total_frames = fps * duration

    sensor_0 = Sensor.create(sensor_id)
    for i in range(total_frames):
        start_time = time.time()

        # 采集一帧
        rec = sensor_0.selectSensorInfo(Sensor.OutputType.Rectify)

        # 生成文件名
        filename = SAVE_DIR / f"{sensor_id}_{i:03d}.png"

        # 保存图片
        cv2.imwrite(str(filename), rec)
        print(f"Saved {filename}")

        # 控制帧率（30Hz）
        elapsed = time.time() - start_time
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # 导出配置
    sensor_0.exportRuntimeConfig(SAVE_DIR)

    sensor_0.release()

def replay_data():
    sensor_solver = Sensor.createSolver(SAVE_DIR / f"runtime_{sensor_id}")
    for png_file in sorted(SAVE_DIR.glob("*.png")):
        img = cv2.imread(str(png_file), cv2.IMREAD_UNCHANGED)
        depth, force, diff = sensor_solver.selectSensorInfo(
            Sensor.OutputType.Depth,
            Sensor.OutputType.Force,
            Sensor.OutputType.Difference,
            rectify_image=img
        )
        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_norm)
        cv2.imwrite(SAVE_DIR / f"{png_file.stem}_depth.png", depth_vis)

    sensor_solver.release()

if __name__ == '__main__':
    save_data()
    replay_data()
    print("Data saved and replayed successfully.")
```

---

## 8. `call_service` 方法

### 描述

调用算力板上的服务。

### 输入参数

* **master\_ip** (`str`): 算力板 IP 地址，例如: 192.168.99.2。
* **service\_name** (`str`): 服务名称。
* **action\_name** (`str`): 服务支持的 action 名称。
* **args** : 传递给服务的可变参数。
* **kwargs** : 传递给服务的关键字参数。


### 返回

* 字典，结构为: {"success": True, "ret": ret}，其中： success: 布尔值，表示调用是否成功 ret: 服务返回的具体结果数据

---

## 9. `release` 方法

### 描述

释放资源，关闭传感器。

* 返回：None

---

## 常见问题解答 (FAQ)

**问：** 无法加载 Qt 平台插件 "xcb" 虽然它已被找到，错误信息为 "..."

**答：** 进入 `.../site-packages/.../Qt/plugins/platform` 目录并删除 `libqxcb.so` 文件。

**问：** from 6.5.0, xcb-cursor0 or libxcb-cursor0 is needed to load the Qt xcb platform plugin.
Could not load the Qt platform plugin "xcb" in "" even though it was found. This application failed to start because no Qt platform plugin could be initialized. Reinstalling the application may fix this problem.

**答：** 终端内执行：

```shell
sudo apt-get update
sudo apt-get install libxcb-cursor0
```
