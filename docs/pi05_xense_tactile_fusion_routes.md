# pi05\_xense\_tactile\_fusion\_routes

# π0\.5 \+ Xense：VLA 触觉融合路线对照与逐步验证表

> **固定实验基线**

- Backbone：`π0.5 / pi05_base`

- Tactile sensor：**Xense 视触觉传感器**

- 视觉输入：前视相机 \+ 腕部相机

- 语言：任务指令

- Robot state：保持 π0\.5 原有处理方式

- Action head：保持 π0\.5 Flow Matching Action Expert

- 原则：**一次只改一个 tactile component**，避免 encoder、fusion、controller 同时变化后无法判断收益来源。

---

## 1\. 最重要的总表

|ID|路线 / 参考工作|Xense 输入形式|Tactile Encoder|Tactile 在哪里进入 π0\.5|对原 π0\.5 需要改什么|原论文效果|实现难度|建议优先级|
|---|---|---|---|---|---|---|---|---|
|**B0**|**Vision\-only π0\.5**|不使用 tactile|无|无|不改模型，只用 RGB \+ language \+ state|作为所有实验统一 baseline|★||
|**B1**|**Raw tactile image as image**；Tabero\-Img 风格|Xense 左/右 tactile RGB|**直接复用 π0\.5 的 SigLIP/PaliGemma visual encoder**|tactile 当作额外 image stream，加入 prefix visual tokens|数据 pipeline 增加 tactile image；增加第 3/4 路 image；模型主体几乎不改|Tabero 中单独 Img 输入能产生基础 force modulation；配合 force supervision 后 gentle SR 为 **0\.48**，Field\+FS 为 0\.52。其整体方法在 gentle instruction 下平均 grip force 可下降 \>70%|★★|**1**|
|**B2**|**Tactile Annotation Prompting**；TAP\-VLA|Xense marker/shear field|**无额外 encoder**；先计算 shear，再画到 RGB|仍然走原 SigLIP image path|模型结构完全不改；只改 observation preprocessing，把 shear vector overlay 到前视/腕部 RGB|π0\.5 上四个 real\-world contact\-rich task 总成功率 **78%**，所有 vision\-only / learned tactile fusion baseline 均低于 50%|★★|**2，可做非常强的轻量 baseline**|
|**B3**|**Low\-dimensional physical token**；Tabero\-Force / AT\-VLA 风格|Xense 6D force，或你定义的 `Fn, Sy, CoP, ΔFn, ΔSy...`|**MLP**|建议进入 Action Expert 前的 tactile suffix / conditioning token|新增 `TactileMLPEncoder`；输出 1\~若干 tactile tokens；修改 Action Expert conditioning|Tabero 中 Force E \+ force supervision gentle SR **0\.49**；AT\-VLA 使用 Xense 6D resultant force，说明这种输入非常适合 Xense|★★|**3**|
|**B4**|**Temporal marker / shear encoder**；Tabero\-Field|连续 H 帧 marker motion / shear field|**TCN**|tactile prefix token，进入 Transformer prefix|保存 tactile history；增加 TCN；最后 hidden state → Linear → 1 tactile token|Tabero：Field\+FS gentle SR **0\.52**，是其表中 tactile representation \+ force supervision 的最好结果；官方 Tabero\-VTLA repo 已实现 `[B,9,396] → TCN → 1 token`|★★★|**4**|
|**B5**|**Contact\-aware gating**；TacVLA|B3 或 B4 的 tactile token|MLP/TCN \+ **contact gate**|只有 contact 后 tactile token 才参与 attention|增加 contact detector；attention mask / token gating；保持 token 数固定|TacVLA 基于 `pi05_base`：disassembly **63\.75% → 83\.75%**；in\-box picking **10% → 70%**。去掉 gate 后分别降至 **71\.25% / 40%**；说明 naive tactile fusion 可能干扰 VLA|★★★|**5，强烈推荐**|
|**B6**|**Adaptive tactile injection \+ slow/fast stream**；AT\-VLA|Xense 6D resultant force|MLP \+ learnable gate|非接触：原 VLA；接触：tactile token 作为 Action Expert 高频 query|增加 tactile gate、adaptive cross\-attention；缓存 slow VLM latent；Action Expert 高频重复 inference|AT\-VLA **直接 tactile 注入平均 SR 0\.13**，vanilla 0\.22；gate\+adaptive attention 0\.39；再加 dual\-stream 后 **0\.50**。fast/slow ratio 3:1，报告约 **0\.04 s** tactile closed\-loop reaction|★★★★|**6，非常适合后续实时闭环**|
|**B7**|**Temporal tactile\-force alignment**；TaF\-VLA|连续 Xense tactile images \+ 离线 force label|**ViT per frame \+ Causal Transformer**，再与 force code 对齐|force\-aligned tactile token interleave 到 π0\.5 language\-action stream|需要先训练 TaF\-Adapter；需要同步 tactile\-force 数据；VQ\-VAE force codebook \+ InfoNCE alignment|基于 **π0\.5**：平均成功率 **37\.1% → 64\.8%**；相比 vision\-tactile aligned baseline 提升约 **22 points**。无历史窗口时性能明显下降|★★★★★|**7，科研价值高**|
|**B8**|**Semantic\-aligned tactile encoder**；OmniVTLA|Xense tactile image/force map 转为 image\-like tensor|**pretrained ViT \+ semantic\-aligned SA\-ViT 双路 encoder**|tactile tokens 与 image/text tokens concat 后进 backbone|新增独立 tactile encoder；最好额外做 vision\-language\-tactile contrastive pretraining|原论文基于 π0：gripper pick\-place **75% → 96\.9%**；peg insertion **50% → 83\.3%**；说明 tactile\-specific / semantic\-aligned encoder 优于直接 vision encoder|★★★★★|**8，适合研究“tactile representation”**|
|**B9**|**Independent tactile expert**；FTP\-1|Xense image / array / state 均可|image→small ViT\+T3；array→CNN；state→Fourier\+MLP；再进 **Tactile Transformer Expert**|不把 tactile 强塞进 VLM，而是独立 tactile expert 与 Action Expert 协同|π0\.5 需要增加第三个 expert、tactile token interface；最好使用 tactile\-pretrained checkpoint|FTP\-1 **直接基于 π0\.5**；seen tactile setups 平均 \+17\.2 points；unseen sensor setup \+31 points。Flexiv\-Xense 上 tactile pretraining 对 transfer 尤其明显|★★★★★★|**9，最终型 / foundation 路线**|

---

# 2\. 推荐的实验顺序

不建议一开始就直接复现 OmniVTLA / FTP\-1。
如果目标是判断 **“Xense tactile 到底应该怎样接入 π0\.5”**，建议采用下面的渐进式实验。

## Stage A — 先回答：tactile 本身有没有用？

|实验|模型|唯一变化|要回答的问题|
|---|---|---|---|
|**E0**|π0\.5|无 tactile|Vision\-only performance 是多少？|
|**E1**|π0\.5 \+ Raw TacImg|tactile RGB 当额外相机，复用 SigLIP|最简单的 tactile\-as\-image 是否有效？|
|**E2**|π0\.5 \+ TAP|shear vectors 画到 RGB|不修改 architecture，仅提供明确物理 cue 是否更有效？|
|**E3**|π0\.5 \+ TacPhysical\-MLP|`Fn / Sy / CoP / ... → MLP → tactile token`|低维 physical representation 是否优于 raw tactile image？|
|**E4**|π0\.5 \+ TacTemporal\-TCN|tactile history → TCN → tactile token|temporal contact dynamics 是否比单帧状态更重要？|

### 这一阶段的核心 comparison

```Plaintext
Vision only
    vs
Raw tactile appearance
    vs
Explicit physical tactile feature
    vs
Temporal tactile dynamics
```

这是最值得优先完成的一组 encoder ablation。

---

# 3\. B0 — 基础 baseline：π0\.5

```Plaintext
Front RGB ─────┐
Wrist RGB ─────┼──> SigLIP / PaliGemma
               │
Language ──────┤
Robot State ───┘
                     ↓
              Vision-Language Backbone
                     ↓
                Action Expert
                     ↓
                 Flow Matching
                     ↓
                 Action Chunk
```

### 保持固定

整个 tactile encoder study 中，下列设置最好保持完全一致：

- dataset

- train/val split

- demonstration 数量

- language instruction

- camera views

- action representation

- action horizon

- optimizer

- train steps

- LoRA rank / full fine\-tuning方式

- random seed

- rollout initial condition

- success criteria

否则无法判断结果来自 tactile encoder 还是其他因素。

---

# 4\. B1 — Raw tactile image → 原 SigLIP

## 设计

最直接的方法：

```Plaintext
Front RGB ───────┐
Wrist RGB ───────┤
Xense Tac-L RGB ─┼──> Shared SigLIP
Xense Tac-R RGB ─┘
                        ↓
             image/tactile image tokens
                        ↓
               PaliGemma / Gemma
                        ↓
                  Action Expert
```

或者仿照 Tabero，把左右 tactile history 拼为 composite image：

```Plaintext
Tac-L(t-H:t) + Tac-R(t-H:t)
              ↓
       Composite Image
              ↓
        Shared SigLIP
```

## 对 π0\.5 的修改

主要修改 **data / observation pipeline**：

```Python
observation = {
    "base_rgb": ...,
    "wrist_rgb": ...,
    "tactile_rgb": ...,
}
```

然后复用已有 visual encoder。

模型结构修改最小。

## 优点

- 实现最简单。

- 不需要额外 tactile encoder。

- 可以直接测试 pretrained visual feature 是否能够理解 Xense deformation。

## 缺点

SigLIP 的 pretraining domain 是自然图像，而不是 elastomer deformation / marker dynamics。

因此模型很可能更容易学：

```Plaintext
“触觉图像长什么样”
```

而不是：

```Plaintext
“接触状态正在怎样变化”
```

## Tabero 的相关结果

Tabero 的 Tactile\-Image Adapter 将左右 tactile history 拼成一张 composite tactile image，并使用与普通 RGB 相同的 visual encoder。

在其极低力 Dataset\-B ablation 中：

|Input|Gentle SR|
|---|---|
|Img only|0\.01|
|Img \+ Force Supervision|**0\.48**|
|Field \+ Force Supervision|**0\.52**|

说明 raw tactile image 可以提供信息，但 **仅仅把 tactile image 输入 VLA 并不足以自动获得良好的 force\-aware control**。

---

# 5\. B2 — TAP\-VLA：把 tactile 画进 RGB

这是一个非常值得加入的 baseline，因为它几乎不需要改 π0\.5 architecture。

## 设计

```Plaintext
Xense tactile image
        ↓
marker optical flow / shear
        ↓
downsample shear vectors
        ↓
3D fingertip frame
        ↓
project to front/wrist camera
        ↓
draw vectors on RGB image
        ↓
      SigLIP
```

最终 π0\.5 看到的仍然只是：

```Plaintext
annotated RGB + language + state
```

没有新增 tactile token。

## 对 π0\.5 的修改

### 不改

- PaliGemma

- SigLIP

- Gemma

- Action Expert

- Flow Matching

### 只改

```Plaintext
Observation preprocessing
```

## 原论文结果

TAP\-VLA 直接使用 π0\.5：

- 4 个 real\-world contact\-rich tasks；

- 总成功率约 **78%**；

- vision\-only fine\-tuning 与其他 raw/learned tactile fusion baseline 均 **\<50%**。

## 对 Xense 的适配

如果 Xense 能输出 marker displacement / optical flow，你可以直接构造：

```Plaintext
Sx
Sy
magnitude
direction
```

并可进一步把你已有的 `Sy` proxy 可视化到 RGB 中。

这是一个很有价值的对照：

```Plaintext
Raw tactile → neural encoder
vs
Hand-designed physical cue → pretrained visual encoder
```

---

# 6\. B3 — Xense physical state → MLP tactile token

这是我建议最早实现的真正 tactile branch。

## 输入

第一版不要过度复杂：

```Plaintext
x_tac(t) =
[
    Fn_L,
    Fn_R,
    Sy_L,
    Sy_R,
    CoP_L_x,
    CoP_L_y,
    CoP_R_x,
    CoP_R_y
]
```

后续可以增加：

```Plaintext
ΔFn
ΔSy
contact area
slip score
```

## Encoder

```Plaintext
x_tac
 ↓
Linear
 ↓
GELU
 ↓
Linear
 ↓
z_tac
```

即：

\[
z\_\{\\mathrm\{tac\}\}=\\mathrm\{MLP\}\(x\_\{\\mathrm\{tac\}\}\)
\]

## Fusion

推荐先做 Tabero\-style suffix：

```Plaintext
Vision + Language
       ↓
    Prefix
       │
       ├──────────────┐
                      ↓
              Action Expert
                      ↑
              tactile token
```

而不是一开始就修改整个 PaliGemma。

## 为什么值得做

你的目标如果主要是：

- contact

- slip

- squeezing

- grasp stability

- force safety

那么 `Fn / Sy / CoP` 已经是高度 task\-relevant 的 contact\-state abstraction。

相比 raw tactile image，它：

- token 少；

- latency 低；

- data requirement 小；

- 可解释；

- 更适合高频反馈。

## 原工作依据

### Tabero

6D fingertip force：

```Plaintext
[F_left(3D), F_right(3D)]
        ↓
       MLP
        ↓
   tactile token
```

### AT\-VLA

AT\-VLA **真实硬件直接使用 Xense Robotics tactile gripper**：

```Plaintext
3D normal + 3D tangential resultant force
        ↓
lightweight MLP
        ↓
tactile token
```

所以从传感器匹配角度，这是与你当前硬件最直接相关的一条路线。

---

# 7\. B4 — Tactile history → TCN

如果 B3 有效果，下一步应当测试：

> tactile 的价值究竟来自当前 contact state，还是来自 contact dynamics？

## 输入

例如过去 8\~10 帧：

\[
X\_\{t\-H:t\}
\]

可以直接用 marker field：

```Plaintext
[B, H, N, 2]
```

也可以先压缩成：

```Plaintext
[B, H, D]

D =
Fn
Sy
CoP
contact area
...
```

## Encoder

```Plaintext
t-H ─┐
...   ├──> Temporal Conv1D
t     ┘
             ↓
       last hidden state
             ↓
           Linear
             ↓
        tactile token
```

即：

# \[
z\_\{\\mathrm\{tac\}\}

TCN\(X\_\{t\-H:t\}\)
\]

## Tabero 实现

Tabero\-VTLA 官方代码已经实现：

```Plaintext
marker motion:
[B, 9, 198, 2]

reshape:
[B, 9, 396]

TCN:
[B, 9, 396]
    ↓
1 tactile prefix token
```

所以这条路线的工程复现成本并不高。

## 关键意义

它可以区分：

```Plaintext
Case A:
Fn = 0.4
Sy = 0.08
且稳定

Case B:
Fn = 0.4
Sy = 0.08
但 Sy 正在快速上升
```

单帧 state 相同，但 Case B 可能正在发生 incipient slip。

---

# 8\. B5 — Contact\-aware tactile gating

这一实验非常重要。

因为近期工作反复发现：

> **“加入 tactile”不等于“性能一定提升”。**

尤其在 approach 阶段，tactile 本身通常没有有效信息。

## Naive fusion

```Plaintext
approach
   ↓
tactile = noise / zero / irrelevant
   ↓
仍然进入 Transformer
   ↓
与 visual tokens 竞争 attention
```

可能损害原本 π0\.5 的 visual grounding。

## Contact gating

```Plaintext
no contact
Fn / area ───────────────> tactile OFF
     │
     └── contact ────────> tactile ON
```

数学上：

# \[
\\tilde z\_\{\\mathrm\{tac\}\}

c\_t z\_\{\\mathrm\{tac\}\},
\\qquad c\_t\\in\{0,1\}
\]

## 对你的系统

你已经可以非常自然地定义：

```Plaintext
contact = Fn > Fn_contact
```

或者：

```Plaintext
contact_area > A_min
```

所以甚至不需要第一版就训练 learnable gate。

---

## TacVLA 原论文的重要结果

TacVLA 是非常干净的 `π0.5` 对照。

### Constraint\-locked disassembly

|Model|Success|
|---|---|
|Fine\-tuned π0\.5|63\.75%|
|π0\.5 \+ tactile, no gate|71\.25%|
|**TacVLA \+ contact gate**|**83\.75%**|

### In\-box picking

|Model|Success|
|---|---|
|π0\.5|10%|
|tactile, no gate|40%|
|**TacVLA**|**70%**|

而且论文报告在部分任务中：

```Plaintext
π0.5 + tactile without gating
<
π0.5 vision-only
```

说明 tactile token 在非 contact 阶段确实可能干扰 visual localization。

---

# 9\. B6 — AT\-VLA：slow VLA \+ fast tactile reaction

如果前面的实验说明 tactile 对接触状态确实有效，下一阶段就不应只研究 encoder，而要研究：

> VLA 的推理频率能否及时利用 tactile？

## 结构

```Plaintext
Slow Stream
RGB + Language ───────────────> VLM
                                │
                          cached latent
                                │
                                ▼
                         Action Expert
                                ▲
                                │
Xense tactile ──> MLP ─────────┘
        │
        └──────── Fast Stream
```

### 无接触

```Plaintext
普通 π0.5
```

### 接触

```Plaintext
VLM latent 不需要每次重新计算

tactile(t)
   ↓
Action Expert
   ↓
action(t)

tactile(t+1)
   ↓
Action Expert
   ↓
action(t+1)
```

这样 tactile 能以更高频率更新。

---

## AT\-VLA 为什么和你硬件高度相关

AT\-VLA 实验平台直接使用：

> **Xense Robotics tactile gripper**

输入：

```Plaintext
3D normal force
+
3D tangential force
=
6D resultant force
```

encoder 是轻量 MLP。

## 原论文 ablation

四个 contact\-rich tasks 平均 success：

|Variant|Avg SR|
|---|---|
|Vanilla VLA|0\.22|
|Direct tactile incorporation|**0\.13**|
|\+ gate \+ adaptive cross\-attention|0\.39|
|\+ tactile reaction dual\-stream|**0\.50**|

这是一个非常重要的结果：

```Plaintext
Direct Tactile
0.13
<
Vanilla VLA
0.22
```

说明不能简单认为：

```Plaintext
more modalities = better
```

而最终 slow\-fast design 达到 0\.50。

论文使用 3:1 fast/slow inference ratio，并报告 tactile reaction 约 0\.04 s。

---

# 10\. B7 — TaF\-VLA：不要学“触觉长什么样”，而是学“触觉对应什么力”

这是更偏科研创新的一条路线。

## Stage 1：先训练 tactile representation

### Force side

```Plaintext
6-axis F/T sequence ─────┐
                         ├──> VQ-VAE → discrete force code
pressure map sequence ───┘
```

### Tactile side

```Plaintext
Tac RGB(t-4)
Tac RGB(t-3)
Tac RGB(t-2)
Tac RGB(t-1)
Tac RGB(t)
      ↓
per-frame ViT
      ↓
Causal Transformer
      ↓
z_tactile
```

然后：

\[
z\_\{\\mathrm\{tactile\}\}
\\leftrightarrow
z\_\{\\mathrm\{force\}\}
\]

用 contrastive InfoNCE 对齐。

---

## Stage 2：接入 π0\.5

```Plaintext
RGB tokens
Language tokens
Force-aligned tactile tokens
         ↓
    π0.5 backbone
         ↓
    Action Expert
```

TaF\-Adapter 在 policy finetuning 时可以 frozen。

---

## 原论文结果

七个 force\-critical real robot tasks：

|Model|Average SR|
|---|---|
|π0\.5 vision\-only|**37\.1%**|
|**TaF\-VLA**|**64\.8%**|

论文总结其相对较强 vision\-tactile alignment baseline 约提升 **19–22 percentage points**。

更重要的是 temporal ablation：

```Plaintext
history N = 5
>
single frame N = 1
```

例如 Whiteboard Erasing：

```Plaintext
No History: 26.7%
Full:       60.0%
```

Jelly Slice：

```Plaintext
No History: 26.7%
Full:       53.3%
```

所以它直接支持一个重要假设：

> **force\-sensitive tactile representation 必须包含时间信息。**

---

# 11\. B8 — OmniVTLA：独立 tactile encoder \+ semantic alignment

OmniVTLA 研究的问题和你现在问的问题高度一致：

> tactile 到底应该用什么 encoder？

## Baseline 设计

### Route 1

```Plaintext
Tactile
 ↓
ViT from scratch
```

### Route 2

```Plaintext
Tactile
 ↓
pretrained visual ViT
```

### Route 3

```Plaintext
Tactile
 ↓
semantic-aligned tactile ViT
```

### OmniVTLA

```Plaintext
┌─ pretrained ViT
Tactile ─────────┤
                 └─ semantic-aligned SA-ViT
                         ↓
                      concat
                         ↓
                   tactile tokens
```

---

## Semantic alignment

预训练 tactile encoder，使它理解：

```Plaintext
material
roughness
hardness
```

即：

```Plaintext
Tactile ↔ Vision
Tactile ↔ Language
```

## 原论文效果

基于 π0：

### Gripper pick\-and\-place

```Plaintext
VLA:      75.0%
OmniVTLA: 96.9%
```

提升 **\+21\.9 points**。

### Peg insertion

```Plaintext
VLA:      50.0%
OmniVTLA: 83.3%
```

提升 **\+33\.3 points**。

论文还发现普通 CLIP / SigLIP 在 material / hardness tactile classification 上弱于专门的 tactile representation。

---

# 12\. B9 — FTP\-1：给 tactile 一个独立 Expert

这是结构变化最大，但也最完整的一类设计。

## π0\.5 原结构

```Plaintext
Vision-Language Expert
        ↓
   Action Expert
```

## FTP\-1

```Plaintext
Vision-Language Expert
        ↓
   Action Expert
        ↑
   Tactile Expert
        ↑
sensor-specific tactile encoder
```

即 tactile 不需要强行进入原 VLM。

---

## 不同 tactile 输入使用不同 encoder

### Image tactile

```Plaintext
Xense tactile image
      ↓
small sensor-specific ViT
      ↓
shared T3 tactile Transformer
      ↓
tactile token
```

### Array tactile

```Plaintext
tactile array
    ↓
   CNN
    ↓
tactile token
```

### State tactile

```Plaintext
Fn / force / state
      ↓
Fourier Encoding
      ↓
MLP
      ↓
tactile token
```

最后统一进入：

```Plaintext
Shared Tactile Transformer Expert
```

---

## 原论文效果

FTP\-1 本身直接构建于 **π0\.5**。

- seen tactile setups：平均 **\+17\.2 percentage points**

- unseen tactile setups：约 **\+31 points**

尤其值得注意的是论文包含 **Flexiv\-Xense** unseen tactile setup：

```Plaintext
π0.5 average:       15.0%
FTP-π0.5:           15.0%
FTP-1:              46.6%
```

并且 tactile\-pretrained FTP\-1 在 Flexiv\-Xense 上比没有 tactile pretraining 的同结构模型高 **37\.5 points**。

这说明：

> 对跨 sensor 泛化，仅仅“增加 tactile branch”不够，**tactile pretraining 本身非常重要**。

---

# 13\. 我建议你最终采用的 ablation tree

```Plaintext
π0.5
                           │
          ┌────────────────┴────────────────┐
          │                                 │
      Vision-only                       + tactile
          │                                 │
         B0                ┌────────────────┼────────────────┐
                           │                │                │
                       Raw Image        Physical State   Temporal
                           │                │                │
                          B1               B3               B4
                           │                │                │
                           └────────────────┼────────────────┘
                                            │
                                      Contact Gate
                                            │
                                           B5
                                            │
                                      Slow-Fast Loop
                                            │
                                           B6
                                            │
                         ┌──────────────────┴─────────────────┐
                         │                                    │
                  Representation                         Foundation
                         │                                    │
                 Force Alignment                         Tactile Expert
                     TaF-VLA                               FTP-1
                         B7                                  B9
```

同时加入一个非常特殊的 architecture\-free 对照：

```Plaintext
Xense shear
   ↓
visual annotation
   ↓
π0.5 unchanged
   ↓
TAP-VLA
   B2
```

---

# 14\. 第一轮实验：最值得真正跑的 5 个模型

如果计算资源与真机数据有限，我建议第一轮**不要跑全部 10 个**。

只跑：

|Exp|模型|目的|
|---|---|---|
|**E0**|π0\.5|vision\-only control|
|**E1**|π0\.5 \+ raw Xense tactile image|naive tactile image baseline|
|**E2**|π0\.5 \+ physical MLP|tactile physical\-state baseline|
|**E3**|π0\.5 \+ temporal TCN|tactile dynamics baseline|
|**E4**|π0\.5 \+ temporal TCN \+ contact gate|检验“temporal \+ state\-dependent fusion”|

我认为这 5 个已经能够回答一个很完整的科研问题：

> **For force\-sensitive manipulation, should tactile feedback be represented as visual appearance, instantaneous physical state, or temporal contact dynamics, and when should it be injected into a pretrained VLA?**

---

# 15\. 第二轮：在最优 encoder 上继续增加 fusion/control

假设第一轮结果是：

```Plaintext
TCN > MLP > Raw Image
```

那么不要继续横向增加各种 encoder，而应固定 TCN：

```Plaintext
Best Tactile Encoder = TCN
```

然后研究：

|Exp|修改|
|---|---|
|E5|TCN, always\-on|
|E6|TCN \+ contact gate|
|E7|TCN \+ learned gate|
|E8|TCN \+ gate \+ slow/fast inference|
|E9|TCN/Transformer \+ force alignment|

这样可以将论文问题拆成两个互不混淆的部分：

### Q1 — Representation

```Plaintext
What tactile representation should the VLA use?
```

### Q2 — Fusion / Reaction

```Plaintext
When and how should tactile information affect the VLA action?
```

---

# 16\. 统一评价指标

不要只比较 task success rate。

## A\. Task

- Task Success Rate

- Grasp Success Rate

- Completion Time

## B\. Force safety

- Peak `Fn`

- Mean `Fn`

- `Fn > Fn_safe` 的累计时间

- irreversible deformation count

## C\. Stability

- slip event count

- drop rate

- `Sy_peak`

- `ΔSy_peak`

## D\. Reaction

- contact → first correction latency

- slip onset → correction latency

- recovery success rate

## E\. Action quality

- gripper command total variation

- EE trajectory smoothness

- number of re\-grasp attempts

---

# 17\. 每个实验建议统一保存的数据

```Plaintext
timestamp

# RGB
front_rgb
wrist_rgb

# tactile raw
tac_left_rgb
tac_right_rgb

# tactile physical
Fn_left
Fn_right
Sy_left
Sy_right
CoP_left
CoP_right
contact_area_left
contact_area_right

# tactile dynamics
delta_Fn
delta_Sy
slip_event

# robot
q
ee_pose
gripper_position

# policy
vla_action_raw
executed_action

# events
contact
lift
slip
release

# outcome
success
drop
deformation
```

这样同一份 trajectory 可以离线转换成：

```Plaintext
Raw TacImg
Physical MLP
Temporal TCN
TAP visual annotation
TaF sequence
```

不需要为每一种 encoder 重新采一次数据。

---

# 18\. 最推荐的现实路线

结合 **π0\.5 \+ Xense** 的工程可实现性，我会按下面顺序推进：

```Plaintext
Step 0
π0.5 vision-only
        ↓
Step 1
Xense raw tactile → SigLIP
        ↓
Step 2
Fn / Sy / CoP → MLP token
        ↓
Step 3
history(Fn / Sy / CoP / marker) → TCN token
        ↓
Step 4
+ contact gate
        ↓
Step 5
+ slow VLA / fast tactile Action Expert
        ↓
Step 6
再考虑 force-aligned representation / tactile expert pretraining
```

其中最值得重点验证的不是：

> “能不能把 tactile 塞进 VLA？”

而是：

> **“对于 pretrained VLA，什么 tactile representation 能真正表达 contact dynamics，并且应该在什么时刻、以什么频率影响动作生成？”**

---

# 19\. Reference

1. Black et al\., **π0\.5: A Vision\-Language\-Action Model with Open\-World Generalization**, CoRL 2025\.
https://github\.com/Physical\-Intelligence/openpi

2. Wu et al\., **Tabero: Learning Gentle Manipulation with Closed\-Loop Force Feedback from Vision, Touch, and Language**, 2026\.
https://arxiv\.org/abs/2605\.27886
https://github\.com/NathanWu7/Tabero\-VTLA

3. Zhang et al\., **TacVLA: Contact\-Aware Tactile Fusion for Robust Vision\-Language\-Action Manipulation**, 2026\.
https://arxiv\.org/abs/2603\.12665

4. Li et al\., **AT\-VLA: Adaptive Tactile Injection for Enhanced Feedback Reaction in Vision\-Language\-Action Models**, 2026\.
https://arxiv\.org/abs/2605\.07308

5. Huang et al\., **Tactile\-Force Alignment in Vision\-Language\-Action Models for Force\-aware Manipulation \(TaF\-VLA\)**, 2026\.
https://arxiv\.org/abs/2601\.20321

6. Cheng et al\., **OmniVTLA: Vision\-Tactile\-Language\-Action Models with Semantic\-Aligned Tactile Sensing**, 2026 version\.
https://arxiv\.org/abs/2508\.08706

7. Yuan et al\., **FTP\-1: A Generalist Foundation Tactile Policy Across Tactile Sensors for Contact\-Rich Manipulation**, 2026\.
https://arxiv\.org/abs/2606\.13102

8. Van der Merwe et al\., **TAP\-VLA: Tactile Annotation Prompting for Vision Language Action Models**, 2026\.
https://arxiv\.org/abs/2606\.29089

