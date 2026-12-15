# 🔬 Helical CT Rebin 原理详解

> 从 `DICOM-CT-PD` 原始螺旋锥束投影到平面探测器 **2D Fan-Beam Sinogram** 及逐层解析重建的几何与算法说明

[返回中文主页](README_ZH.md) · [English README](README.md)

本文档从 **扫描几何定义、两阶段重排公式、共轭射线抗伪影机制、下游 2D 重建衔接与高性能数值实现** 五个方面，系统说明 `Helix2Fan+` 的核心数学逻辑与工程落地细节。

---

## 1. 问题定义与整体架构

`DICOM-CT-PD` 原始数据记录的是第三代多排螺旋 CT 的 **螺旋锥束投影（Helical Cone-Beam Projections）**：X 射线源沿螺旋线绕患者连续旋转推进，每次曝光在二维曲面（或平面）探测器阵列上采集一幅锥束投影。

许多二维解析重建、经典迭代重建（`CG / SIRT / SART`）以及深度学习双域/扩散重建模型，均建立在 **逐层独立的平面探测器 2D 扇束正弦图（2D Fan-Beam Sinogram）** 之上。为此，`Helix2Fan+` 通过两个连续的几何重采样阶段完成三维螺旋锥束到二维扇束堆栈的降维映射，并衔接高吞吐 GPU 2D 重建：

1. **探测器重参数化（Curved / Spherical Detector → Virtual Flat Detector）**：保持源点轨迹不变，将弧形多排探测器重采样至经过校准的居中虚拟平面探测器；
2. **螺旋轨迹重排（Helical Cone-Beam Trajectory → 2D Fan-Beam Stack）**：结合单层锥束重排（SSRB）行映射、多排 $180^\circ$ 对向共轭射线插值、 $\cos^2$ 平滑羽化与轴向 SSP `z`-filtering，为每个目标轴向切片 $z$ 构建完整 $2\pi$ 扇束正弦图；
3. **2D 解析/迭代重建衔接**：通过双射扇束-平行束重采样 FBP 与短程余弦边缘外推滤波，在改善外周径向 HU 跌落与视野截断亮环的同时输出物理定标体数据。

![Helix2Fan+ 两阶段几何重排原理总览](Figures/rebin_geometry_stages.png)

---

## 2. 数据布局与核心几何量

读取 `DICOM-CT-PD` 序列后，原始投影在内存中组织为连续 `float32` 三维数组：

```text
raw_projections.shape = [n_proj, nv, nu]
```

- `n_proj`：螺旋扫描总曝光视角数；
- `nv`：探测器轴向排数（detector-$v$ 维，平行于机架旋转轴 $z$ ，如 64 排）；
- `nu`：探测器横向通道数（detector-$u$ 维，位于旋转横断面内，如 Siemens `736`、GE `888`）。

从 DICOM 私有几何 Tag 中恢复的核心物理参数（计算全程以 `float64` 维护几何精度）包括：

| 符号 / 代码变量 | 物理含义 | 单位 |
| :--- | :--- | :---: |
| $R = \text{dso}$ | 焦点到机架旋转轴（等中心）距离（`FocalSpot` 半径） | $\text{mm}$ |
| $D = \text{dsd}$ | 焦点到探测器表面距离（ $\text{ddo} = D - R$ ） | $\text{mm}$ |
| $d_u, d_v$ | 探测器表面横向通道间距与轴向排间距 | $\text{mm}$ |
| $\phi_m$ （`angles`） | 第 $m$ 帧投影的焦点方位角（含面内飞焦点偏移 $\Delta\phi_{\text{FFS}}$ ） | $\text{rad}$ |
| $z_{\text{table}}(m)$ （`z_positions`） | 第 $m$ 帧投影的轴向床位坐标 | $\text{mm}$ |
| $\Delta z_{\text{FFS}}(m)$ （`dz_ffs`） | 轴向飞焦点（ $z$-FFS ）瞬时轴向偏移（无飞焦点设备恒为 $0$ ） | $\text{mm}$ |
| $(c_u, c_v)$ （`det_central_element`） | 焦点主射线投射在探测器上的亚像素中心元标称索引 `(7031,1033)` | index |
| $P$ （`pitch`） | 机架每旋转一圈（ $2\pi$ ）焦点的带符号轴向推进距离 | $\text{mm/turn}$ |
| $N_{\text{rot}}$ （`rotview`） | 单圈 $2\pi$ 等价方位角采样帧数 | views |

经过两阶段重排后，输出的 2D 扇束正弦图堆栈维度为：

```text
proj_fan_geometry.shape = [rotview, nu, nz_rebinned]
```

固定第三维索引 $k$ ，即得到第 $k$ 层横断面切片的一幅完整 $2\pi$ 平面扇束正弦图 $p_{z_k}(\phi, u)$ 。

---

## 3. 阶段一：曲面探测器 → 居中虚拟平面探测器

### 3.1 虚拟平面探测器像素中心坐标

虚拟平面探测器与真实探测器相切于主射线中心，横向与轴向均采用**像素中心**参数化：

$$
u_i = \left(i - \frac{n_u}{2} + 0.5\right) d_u \quad (i = 0, \dots, n_u - 1), \qquad
v_j = \left(j - \frac{n_v}{2} + 0.5\right) d_v \quad (j = 0, \dots, n_v - 1)
$$

### 3.2 射线-探测器求交（柱面与球面几何）

对虚拟平面探测器上的采样点 $(u, v)$ ，从焦点发出的同一条空间射线与真实探测器的交点由 `(7029,100B) DetectorShape` 决定：

- **标准第三代临床 MDCT 柱面探测器（`CYLINDRICAL`）**：横断面内呈半径为 $D$ 的圆弧（ $X^2 + Y^2 = D^2$ ），轴向平直。横向扇角与柱面轴向高度分别为：

$$
\rho_{xy} = \sqrt{u^2 + D^2}, \qquad
\phi_{\text{curved}} = \mathrm{atan2}(u, D), \qquad
v_{\text{curved}} = \frac{v}{\rho_{xy}} D
$$

- **球面探测器（`SPHERICAL`）**：按三维球半径 $\rho = \sqrt{u^2 + D^2 + v^2}$ 投影，对应 $\phi_{\text{curved}} = \arcsin(u / \rho)$ ， $v_{\text{curved}} = (v / \rho) D$ 。

曲面相邻通道间的角步长为：

$$
\Delta\phi_{\text{curved}} = 2 \arctan\left(\frac{d_u}{2 D}\right)
$$

### 3.3 跨厂商亚像素探测器中心（`DetectorCentralElement`）0-based 映射

不同厂商在 `DICOM-CT-PD` 中具有不同的像素存储方向与 1-based 中心元编码约定。经 `LDCT-and-Projection-data` 中 Siemens 与 GE 临床数据旋转中心亚像素标定验证，0-based 中心坐标 $(c_{u,0}, c_{v,0})$ 的映射关系分别为：

- **读取阶段已翻转横向 $u$ 通道（如 Siemens）**：

$$
c_{u,0}^{\text{flipped}} = n_u - c_u, \qquad c_{v,0} = c_v - 1
$$

- **读取阶段未翻转横向 $u$ 通道（如 GE）**：

$$
c_{u,0}^{\text{unflipped}} = (n_u - 1) - c_u, \qquad c_{v,0} = c_v - 1
$$

由此得到原始曲面图像上的浮点取样坐标：

$$
\mathrm{col}(u) = \frac{\phi_{\text{curved}}}{\Delta\phi_{\text{curved}}} + c_{u,0}, \qquad
\mathrm{row}(u, v) = \frac{v_{\text{curved}}}{d_v} + c_{v,0}
$$

随后将 $(\mathrm{row}, \mathrm{col})$ 钳位至 $[0, n_v - 1] \times [0, n_u - 1]$ 并执行预计算四邻点双线性插值（四邻点权重之和恒等于 $1$ ，避免最外侧边缘通道因零填充产生暗带伪影）。这一步可在原地覆写输入缓冲区（`inplace=True`），输出维度仍为 `[n_proj, nv, nu]`。

---

## 4. 阶段二（基础）：锥束单层重排（SSRB）几何公式

### 4.1 飞焦点有效轴向坐标与有符号重排切片网格

首先将床位坐标与轴向飞焦点偏移合并为每帧焦点的真实物理 $z$ 位置：

$$
z_{\text{eff}}(m) = z_{\text{table}}(m) + \Delta z_{\text{FFS}}(m)
$$

在临床数据（如 `LDCT-and-Projection-data` 的部分 GE 扫描）中，扫描可能沿 **负 $z$ 方向** 推进（例如从 $-131\text{ mm}$ 扫向 $-191\text{ mm}$ ）。决定空间几何不错位的关键不是坐标本身的正负，而是**重排轴向步长必须保留推进方向符号**：

$$
\Delta z_{\text{rebin}} = \mathrm{sign}\left(z_{\text{table}}(N-1) - z_{\text{table}}(0)\right) \cdot d_{v,\text{rebin}}
$$

同时，由于螺旋扫描首尾各约半个螺距（ $0.5 |P|$ ）范围内缺乏完整的 $2\pi$ 互补角度覆盖，代码默认将重排起始与终止位置向内裁剪 $0.5 |P|$ （可通过 `--no_crop_valid_z` 关闭），生成均匀切片网格 $z_k = z_{\text{start}} + k \Delta z_{\text{rebin}}$ 。

### 4.2 单层锥束行映射与余弦几何权重（`noo1999single`）

依据 Noo 等人提出的单层重排（Single-Slice Rebinning, SSRB）近似，当焦点位于轴向高度 $z_s$ 、目标重建平面位于 $z$ 时，记轴向偏差 $\Delta z = z_s - z$ 。穿过旋转轴处目标层面 $z$ 并投射到平面探测器横向坐标 $u$ 的倾斜射线，在平面探测器上的轴向交点高度 $v_{\text{precise}}$ 为：

$$
v_{\text{precise}}(\Delta z, u) = \Delta z \cdot \frac{u^2 + D^2}{R D}
$$

对探测器第 $u$ 列在 $v_{\text{precise}}$ 处做轴向线性插值，并乘以倾斜射线长度与平面扇束射线长度之比（锥角余弦因子），即得到该候选源对目标切片的扇束投影估计：

$$
p_z(\phi, u) \approx \frac{\sqrt{u^2 + D^2}}{\sqrt{u^2 + D^2 + v_{\text{precise}}^2}} \cdot g_{\text{flat}}\left(m, v_{\text{precise}}, u\right)
$$

代码实现中预先缓存了与视角无关的三个一维向量：`scale_base` $= u^2 + D^2$ ，`scale_num` $= \sqrt{u^2 + D^2}$ ，以及 `geom_factor` $= (u^2 + D^2)/(R D)$ 。

---

## 5. 阶段二（核心增强）：共轭射线 `180-MCI` 羽化与轴向 `z`-filtering

### 5.1 传统全扫描硬窗口（`ssrb360`）的伪影成因

若仅收集同方位角每隔一圈（步长 $N_{\text{rot}}$ ）的同向射线 $m_k = k N_{\text{rot}} + s$ ，并在硬截断窗口 $|\Delta z| \le |P|/2$ 内直接选取最近的一圈（即 `--rebin_mode ssrb360`），在大螺距（如 GE `0.985:1` 或 `1.375:1`）且无飞焦点的扫描上会产生两类系统误差：

1. **换圈方位角跳变接缝与行边界钳位**：当 $\Delta z$ 跨过 $\pm |P|/2$ 换圈分界点时，取样射线从上一圈的顶部探测器排骤然跳变至下一圈的底部探测器排（外侧通道处 $|v_{\text{precise}}|$ 甚至超出探测器物理半高而被边界钳位），在 2D 正弦图中留下明显的垂直断层线；
2. **多空洞高梯度切片风车状伪影（Windmill Artifacts）**：当肠腔气袋、肺大泡或骨骼边缘在轴向上发生剧烈密度变化时，上述周期性跨圈跳变与 64 排离散行采样混叠经滤波反投影后会转化为围绕空洞旋转的明暗风车条纹。

### 5.2 $180^\circ$ 对向共轭射线联合采样（`taguchi1998algorithm`）

在平面扇束几何中，横向位置 $u$ 对应的扇角为 $\gamma(u) = \mathrm{atan2}(u, D)$ 。方位角为 $\phi$ 、通道坐标为 $+u$ 的射线，与对向方位角 $\phi_{\text{conj}}(u)$ 、反向通道 $-u$ （离散索引 $n_u - 1 - i$ ）的**共轭射线（Complementary / Conjugate Ray）** 在横断面投影上严格共线：

$$
\phi_{\text{conj}}(u) = \phi + \pi \mp 2\gamma(u), \qquad u_{\text{conj}} = -u
$$

（读取阶段未翻转横向通道时取 $-2\gamma(u)$ ，已翻转时取 $+2\gamma(u)$ 。）映射到连续投影帧索引，第 $k$ 圈直接候选源与共轭候选源分别为：

$$
m_{\text{dir}}(k, s) = k N_{\text{rot}} + s, \qquad
m_{\text{conj}}(k, s, u) = k N_{\text{rot}} + s + \frac{\pi \mp 2\gamma(u)}{\Delta\phi_{\text{view}}}
$$

其中共轭源在相邻两帧 $(\lfloor m_{\text{conj}} \rfloor, \lfloor m_{\text{conj}} \rfloor + 1)$ 之间做线性角度插值。将直接圈与共轭圈合并后，有效轴向源点采样间距由 $|P|$ 缩短为 $|P|/2$ ，最大所需探测器排偏移 $|v_{\text{precise}}|$ 随之减半，从源头上避免了常规临床螺距下的探测器行越界钳位。

### 5.3 一阶光滑 $\cos^2$ 冗余羽化融合

在默认模式 `--rebin_mode mci180` 下，对每个输出坐标 $(z, u)$ ，算法在合并后的有序候选源集合中同时检索紧邻的上侧源点 $z^+ \ge z$ （距离 $d^+ = z^+ - z$ ）与下侧源点 $z^- < z$ （距离 $d^- = z - z^-$ ），并以一阶导数连续（ $C^1$ ）的 $\cos^2$ 权重平滑过渡：

$$
t = \frac{d^+}{d^+ + d^-}, \qquad
w^+(t) = \cos^2\left(\frac{\pi}{2} t\right), \qquad
p_z(\phi, u) = w^+(t) p_z^+(\phi, u) + \left(1 - w^+(t)\right) p_z^-(\phi, u)
$$

当 $t \to 0$ 时 $w^+(0) = 1$ 且导数为 $0$ ；当 $t \to 1$ 时 $w^+(1) = 0$ 且导数为 $0$ 。这消除了源点切换处的零阶与一阶导数跳变，使跨圈接缝在正弦图域和重建图像域均平滑闭合。

### 5.4 自适应轴向三角 SSP `z`-filtering（`schaller2000spiral`）

针对轴向高对比度结构引发的排间离散采样混叠，`Helix2Fan+` 支持宽度为 $\Delta_{\text{FWHM}}$ （`--z_filter_fwhm`）的三点亚网格三角层厚灵敏度（Slice Sensitivity Profile, SSP）轴向滤波：

$$
\tilde{p}_z(\phi, u) = \frac{1}{4} p_{z - \Delta_{\text{FWHM}}/2}(\phi, u) + \frac{1}{2} p_z(\phi, u) + \frac{1}{4} p_{z + \Delta_{\text{FWHM}}/2}(\phi, u)
$$

默认 `--z_filter_fwhm auto` 策略依据硬件采样物理特性自动适配：

- **无轴向飞焦点的扫描（如 GE Discovery CT750 HD， $\Delta z_{\text{FFS}} = 0$ ）**：默认取 $\Delta_{\text{FWHM}} = 1.15\text{ mm}$ （对齐临床 `1.25 mm` 薄层标称 SSP），有效压制气腔边缘剩余的排间混叠细风车纹；
- **带轴向飞焦点的扫描（如 Siemens Definition AS+， $\Delta z_{\text{FFS}} \ne 0$ ）**：奇偶帧焦点轴向交替偏转已使物理轴向采样密度翻倍，默认取 $\Delta_{\text{FWHM}} = 0.0\text{ mm}$ ，在保持低伪影的同时保留飞焦点带来的高纵轴空间分辨率。

![共轭射线 180-MCI 羽化与轴向 SSP z-filtering 抗伪影机制](Figures/mci180_conjugate_feathering.png)

---

## 6. 与下游 2D 重建的几何衔接

重排输出的平面扇束正弦图 $p_z(\phi, u)$ 可输入任意二维扇束重建器。在本项目自带的 `recon_from_rebined_fanbeam_sino.py`（基于 `carterbox/torch-radon`）中，额外处理了三项影响定量 HU 精度的关键问题：

### 6.1 双射扇束 → 平行束 2D 解析 FBP（`--fbp_mode exact`）

像素驱动算子 `FanBeam.backward` 实现的是正演算子的一阶几何伴随 $A^T$ ，缺少精确等距扇束 FBP 反投影中的二次距离加权因子，直接用于 FBP 会在远离等中心的外周胸腹壁产生约 $-50 \sim -80\text{ HU}$ 的径向跌落。因此默认路径在 GPU 上按几何映射关系：

$$
t = R \sin\gamma, \qquad \theta = \phi + \gamma, \qquad u = D \tan\left(\arcsin(t / R)\right)
$$

将平面扇束正弦图双射双线性重采样至平行束网格 $(\theta, t)$ ，再调用 `ParallelBeam` 完成解析滤波反投影，在单层毫秒级开销下保证全视野中心与外周 HU 定标平坦。

### 6.2 短程余弦边缘抗截断外推（`--antitruncation_channels`，`ohnesorge2000efficient`）

当大体型患者双肩或检查床超出探测器横向扫描视野（SFOV）时，正弦图边界非零截断经斜坡高通滤波后会产生高达 $+1500\text{ HU}$ 以上的刺眼边缘亮环。滤波前在左右探测器边界外采用 $N_{\text{ext}} = 28$ 通道（约 $20\text{ mm}$ ）的 $\cos^2$ 对称平滑衰减外推再补零做 FFT，可在抑制截断亮环的同时避免过长虚拟组织外推向视野内部引入负向 HU 偏移。

![扇转平解析反投影与超视野抗截断滤波](Figures/recon_fan2par_antitruncation.png)

### 6.3 尺度无关残差线搜索 `CG` 与物理毫米直传

所有算子均直接在 `Volume2D(voxel_size=(sx, sy))` 原生毫米物理单位下构建；针对射线驱动正演与像素驱动反投影在 `voxel_size` $\ne 1$ 时的伴随比例系数差异，`CG` 采用尺度无关的残差空间精确最优步长：

$$
\alpha_k = \frac{\langle r_k, A d_k \rangle}{\|A d_k\|_2^2}
$$

确保在任意体素尺寸与非负投影约束下稳定收敛。

---

## 7. 关键高性能工程实现细节

为在单次扫描逾 $1.4 \times 10^4$ 个小 DICOM 文件、投影堆栈超 $3\text{ GB}$ 的规模下实现百倍级提速与低内存占用，代码采用以下实现策略：

- **最小集 DICOM 流式加载与稳健几何估计**：`read_data.py` 使用 `stop_before_pixels` / 指定私有 Tag 子集解析头信息，通过线性最小二乘稳健拟合床位螺距 $P$ ，并自适应角度旋转方向计算 `rotview`；
- **L2 缓存共轭帧惰性复用与局部圈筛选**：在 `_rebin_mci180_fused_single_angle` 中，每个共轭圈仅提取并角度插值一次 `[nv, nu]` 二维探测帧（约 `225 KB`），在三点亚网格采样 $(z - \Delta/2, z, z + \Delta/2)$ 与相邻切片块之间直接命中 L2 缓存，并通过局部轴向窗口筛选与紧凑矩形活跃带 `[b0:b1]` 全程释放 Python GIL；
- **共享内存多线程与 `memmap` / 显存内转置**：重排并发采用 `joblib` `threading` 共享内存后端避免跨进程序列化大数组；两脚本交接采用连续未压缩 3D TIFF + `tifffile.memmap` 秒级映射读取，并在 GPU 显存内一次性完成 `[angle, det, slice] → [slice, angle, det]` 高带宽转置。

---

## 8. 方法适用边界与代码模块对照

### 8.1 方法适用边界

- **近似本质**：无论是 `ssrb360` 还是 `mci180`，本质上均属于将三维螺旋锥束投影近似重排至二维横断面扇束平面的单层/准单层重排方法，而非三维精确解析反演（如 Katsevich 算法）。在常规医学诊断螺距（ $\le 1.4:1$ ）与 64 排量级探测器下具有良好的伪影控制与信噪比表现，但在超大锥角工业 CT 上轴向锥束近似误差会相应增大。
- **几何头信息依赖**：重排精度直接依赖 `DICOM-CT-PD` 私有几何 Tag（特别是 `DetectorCentralElement`、飞焦点偏移与床位坐标）的准确性。

### 8.2 核心代码文件对照

- [utils/read_data.py](./utils/read_data.py)：最小 Tag 流式读取、飞焦点解析、旋转方向与有效轴向范围裁剪；
- [utils/rebinning_functions.py](./utils/rebinning_functions.py)：曲面/球面转平面探测器、跨厂商 0-based 中心映射、`mci180` 融合重排与 `ssrb360` 核心实现；
- [helical_to_fanbeam.py](./helical_to_fanbeam.py)：重排命令行入口、原地内存调度与共享内存多线程并发；
- [utils/iterative_reconstruction.py](./utils/iterative_reconstruction.py)：GPU 双射扇转平 2D 解析 FBP、短程余弦抗截断滤波及 `CG / SIRT / SART / ART` 迭代算子；
- [recon_from_rebined_fanbeam_sino.py](./recon_from_rebined_fanbeam_sino.py)：`memmap` 读取、显存内转置批处理重建、防溢出 HU 定标与 NIfTI 空间几何写出。

---

## 9. 参考文献

```bibtex
@article{noo1999single,
  author  = {Noo, Fr{\'e}d{\'e}ric and Defrise, Michel and Clackdoyle, Rolf},
  title   = {Single-slice rebinning method for helical cone-beam {CT}},
  journal = {Physics in Medicine \& Biology},
  year    = {1999},
  volume  = {44},
  number  = {2},
  pages   = {561--570},
  doi     = {10.1088/0031-9155/44/2/019}
}

@article{taguchi1998algorithm,
  author  = {Taguchi, Katsuyuki and Aradate, Hiroshi},
  title   = {Algorithm for image reconstruction in multi-slice helical {CT}},
  journal = {Medical Physics},
  year    = {1998},
  volume  = {25},
  number  = {4},
  pages   = {550--561},
  doi     = {10.1118/1.598230}
}

@article{schaller2000spiral,
  author  = {Schaller, Stefan and Flohr, Thomas and Klingenbeck, Karin and Krause, J{\"u}rgen and Fuchs, Theobald and Kalender, Willi A.},
  title   = {Spiral interpolation algorithm for multislice spiral {CT}. {I}. {Theory}},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2000},
  volume  = {19},
  number  = {9},
  pages   = {822--834},
  doi     = {10.1109/42.887832}
}

@article{ohnesorge2000efficient,
  author  = {Ohnesorge, Bernd and Flohr, Thomas and Schwarz, Karina and Heiken, Jay P. and Bae, Kyongtae T.},
  title   = {Efficient correction for {CT} image artifacts caused by objects extending outside the scan field of view},
  journal = {Medical Physics},
  year    = {2000},
  volume  = {27},
  number  = {1},
  pages   = {39--46},
  doi     = {10.1118/1.598855}
}
```
