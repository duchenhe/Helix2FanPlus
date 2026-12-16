# 🌪️ Helix2Fan+

> **Fast & Enhanced** 面向 `DICOM-CT-PD` 原始投影的螺旋锥束 → 平面探测器 2D 扇束重排与重建工具

[English Version](README.md) · [Rebin 原理详解](REBINNING_PRINCIPLE.md) · [开源许可: Apache-2.0](LICENSE.md)

`Helix2Fan+` 用于将符合 [DICOM-CT-PD](https://doi.org/10.1118/1.4935406) 格式的 **螺旋锥束原始投影（Helical Cone-Beam Projections）** 重排为 **平面探测器 2D 扇束正弦图（Flat-Detector 2D Fan-Beam Sinograms）**，并提供基于 GPU 的逐层 2D 重建管线（`FBP`、`CG`、`ART`、`SART`、`SIRT`）。本项目是对 [`faebstn96/helix2fan`](https://github.com/faebstn96/helix2fan) 的清理与工程化增强版本，核心聚焦于三点：

- **跨厂商几何校准与螺旋伪影抑制** — 兼容 [`LDCT-and-Projection-data`](https://doi.org/10.1002/mp.14594) 中的 `Siemens` 与负向 $z$ 推进的 `GE` 临床扫描，集成厂商感知的亚像素旋转中心（`DetectorCentralElement`）映射、共轭射线螺旋插值（`--rebin_mode mci180`）、轴向 SSP `z`-filtering 以及扇束转平行束 2D 解析 FBP。
- **读取、重排与重建吞吐大幅加速（较上游提速 ≈100 倍+）** — 采用最小化 DICOM tag 读取、原地缓冲区复用、共享内存多线程、L2 缓存共轭帧融合插值、`memmap` 零拷贝 TIFF 交接与 GPU 显存内正弦图转置。
- **直接产出可供算法研究复用的真实 2D 正弦图** — 同时输出无换圈断层的 2D 扇束正弦图与带空间几何头信息（`spacing / origin / direction`）的定标 NIfTI 体数据，便于双域网络、迭代重建或扩散模型在真实采集数据上开展实验。

![Helix2Fan+ reconstruction preview](Figures/example_recon.png)

---

## 🚀 Quick Start

### 1. 环境准备

```bash
pip install -r requirements.txt
```

- **重排阶段（`helical_to_fanbeam.py`）仅依赖纯 CPU 环境**，无需安装 CUDA 或 `torch-radon`。
- **重建阶段（`recon_from_rebined_fanbeam_sino.py`）** 依赖 CUDA 版 [`carterbox/torch-radon`](https://github.com/carterbox/torch-radon)；你也可以直接将第一步导出的 `*_flat_fan_projections.tif` / `.nii.gz` 接入 `ASTRA`、`TIGRE`、`CIL` 等任意 2D 扇束重建后端。

### 2. 螺旋投影重排为 2D 扇束正弦图

```bash
python helical_to_fanbeam.py \
  --path_dicom /path/to/dicom_ct_pd_folder \
  --path_out out \
  --scan_id scan_001 \
  --n_jobs 8
```

### 3. 逐层 2D 扇束重建

```bash
python recon_from_rebined_fanbeam_sino.py \
  --path_proj out/scan_001_flat_fan_projections.tif \
  --path_out out \
  --scan_id scan_001 \
  --image_size 512 \
  --voxel_size 1.0 \
  --method fbp \
  --fbp_filter hann
```

---

## ⚡ 核心改进说明

### 1. 运行效率与内存占用优化
针对 `DICOM-CT-PD` 扫描“单次采集逾万个小文件、体数据达数 GB”的特点，项目在全链路做了系统级加速：
- **流式最小集读取与原地内存复用**：仅解析必要 DICOM 私有几何 tag，预分配 `float32` 连续缓冲区并在曲面转平面阶段原地复用；
- **无 GIL 向量化与共享内存并发**：以向量化双线性插值、L2 缓存二维共轭探测帧复用及 `threading` 共享内存并发替代原有的逐像素循环与跨进程大数组拷贝；
- **零拷贝交接与显存内转置**：利用连续块 `tifffile.memmap` 秒级映射正弦图，并在 GPU 显存内一次性完成维度转置，单卡重建 $>512^3$ 全卷 2D FBP 仅需约 `1 s`。

### 2. 跨厂商几何修正与螺旋/截断伪影抑制
面向 `LDCT-and-Projection-data` 中 `GE`（负向 $z$ 扫描、无轴向飞焦点、较大螺距）与 `Siemens`（带飞焦点 FFS、紧凑横向视野）的真实临床采集特性，补充并改进了：
- **有符号轴向步长与边界自动裁剪**：严格保留扫描推进方向符号，稳健拟合螺距并自动裁剪首尾缺少完整角度覆盖的半螺距边界区间；
- **探测器几何求交与亚像素中心校准**：修正柱面/球面探测器射线求交公式，以及 `Siemens / GE` 在横向翻转约定下的 `DetectorCentralElement` 0-based 亚像素中心映射；
- **共轭射线锥束重排与轴向 `z`-filtering**：在单层锥束重排几何（`Noo et al., 1999`）基础上，引入多排螺旋 $180^\circ$ 对向共轭射线插值与 $\cos^2$ 平滑羽化（`Taguchi & Aradate, 1998`；`Schaller et al., 2000`），配合自适应三角核轴向 SSP 滤波（`--z_filter_fwhm auto`），有效抑制全扫描换圈跳变接缝、探测器行越界钳位与多空洞切片风车状伪影；
- **扇束转平行束 2D 解析 FBP 与抗截断外推**：重建端默认在 GPU 上完成双射扇束-平行束重采样与滤波反投影（`--fbp_mode exact`）以改善 `FanBeam.backward` 外周径向 HU 跌落，并通过短程余弦边缘平滑外推（`Ohnesorge et al., 2000`，`--antitruncation_channels 28`）抑制大体型患者超视野（FOV）截断亮环。

完整几何定义与数学推导见 [REBINNING_PRINCIPLE.md](REBINNING_PRINCIPLE.md)。

---

## 🧭 命令行参数与输出说明

### 1. `helical_to_fanbeam.py`（螺旋重排）

| 参数 | 说明 |
| --- | --- |
| `--path_dicom` | 原始 `DICOM-CT-PD` 投影目录 |
| `--path_out` / `--scan_id` | 输出目录（默认 `out`）与文件名前缀（默认 `scan_001`） |
| `--idx_proj_start` / `--idx_proj_stop` | 处理投影帧区间 `[start, stop)`，默认读取完整扫描（`0` 至 `None`） |
| `--rebin_mode` | `mci180`（默认，共轭射线 $\cos^2$ 平滑羽化）或 `ssrb360`（传统单圈全扫描重排） |
| `--z_filter_fwhm` | 轴向三角 SSP 滤波宽度 mm（`auto`：无 z-FFS 的 GE 默认 `1.15`，带 z-FFS 的 Siemens 默认 `0.0`） |
| `--z_spacing` | 重排输出层间距 mm（默认 `1.0`，或设为 `native` 使用等中心原生排厚） |
| `--no_crop_valid_z` | 保留扫描首尾半螺距未完整覆盖的边缘切片 |
| `--save_all` | 额外导出曲面螺旋与平面螺旋中间投影堆栈 |
| `--n_jobs` / `--no_multiprocessing` | 读取与重排工作线程数（默认 `8`）/ 切换为单线程串行 |

**输出文件：**
- `*_flat_fan_projections.tif` — `float32` 3D 扇束正弦图 `[rotview, nu, nz_rebinned]`（完整几何 metadata 以 JSON 形式内嵌于 TIFF `ImageDescription` 头字段）
- `*_flat_fan_projections.nii.gz` — NIfTI 格式正弦图体数据（开启 `--save_all` 时额外输出中间阶段文件）

### 2. `recon_from_rebined_fanbeam_sino.py`（逐层重建）

| 参数 | 说明 |
| --- | --- |
| `--path_proj` | 第一步生成的 `*_flat_fan_projections.tif` 路径 |
| `--path_out` / `--scan_id` | 输出目录与文件名前缀 |
| `--image_size` / `--voxel_size` | 面内重建矩阵尺寸（默认 `512`）与体素物理尺寸 mm（默认 `1.0`） |
| `--center_x` / `--center_y` | 重建靶区中心相对机架等中心的物理偏移 mm |
| `--method` | 重建算法：`fbp`（默认）、`cg`、`art`、`sart`、`sirt` |
| `--fbp_mode` | `exact`（默认，GPU 扇束转平行束 2D 解析 FBP）或 `fanbeam_adjoint` |
| `--fbp_filter` | FBP 滤波器：`hann`（默认）、`hamming`、`cosine`、`shepp-logan`、`ramp` / `ram-lak` |
| `--antitruncation_channels` | 抑制视野边缘截断亮环的短程余弦外推通道数（默认 `28`，设 `0` 关闭） |
| `--num_iters` / `--relaxation` / `--num_subsets` | 迭代次数（`20`）、松弛因子（`1.0`）与 `SART` 有序子集数（`8`） |
| `--enforce_nonnegativity` | 对迭代更新施加非负约束（ $\mu \ge 0$ ） |
| `--batch_size` | 单次 GPU 批处理重建层数（默认 `32`） |
| `--flip_u_for_recon` / `--device` | 探测器 `u` 方向翻转策略（默认 `auto`）与计算设备（`auto` / `cuda`） |

**输出文件：**
- `*_recon_HU_<tag>_<voxel_size>.nii.gz` 与 `*_recon_<tag>_<voxel_size>.nii.gz` — 写入空间 `spacing / origin / direction` 的定标 `int16` HU 体数据与 `float32` 线衰减系数（ $\mu$, $\text{mm}^{-1}$ ）体数据
- `*_recon_<tag>.tif`、`*_metadata.json` 与中间层预览图 `example_recon.png`

---

## 🗂️ 项目结构与自动化测试

```text
.
├── helical_to_fanbeam.py              # 阶段 1：DICOM-CT-PD 读取与螺旋 -> 2D 扇束重排
├── recon_from_rebined_fanbeam_sino.py # 阶段 2：GPU 2D FBP / 迭代重建与定标 NIfTI/HU 导出
├── requirements.txt                   # Python 依赖清单
├── REBINNING_PRINCIPLE.md             # 扫描几何与重排公式推导详解
├── LICENSE.md                         # Apache License 2.0 许可证全文
├── NOTICE                             # 上游版权归属与本项目修改说明
├── CITATION.cff                       # GitHub 学术引用元数据配置
├── tests/
│   └── test_pipeline.py               # 几何中心映射、重排接缝抑制、I/O 与 GPU 物理尺度不变性单元测试
└── utils/
    ├── helper.py                      # 连续存储 TIFF (memmap) 与 JSON metadata 读写
    ├── iterative_reconstruction.py    # GPU 扇转平解析 FBP、抗截断滤波与 CG/SIRT/SART/ART 算子
    ├── read_data.py                   # 最小 tag 流式 DICOM-CT-PD 读取与几何解析
    ├── rebinning_functions.py         # 曲面转平面及 mci180 / ssrb360 轨迹重排核心实现
    └── recon_utils.py                 # NIfTI 空间坐标封装与预览图渲染
```

运行单元测试自检：

```bash
python tests/test_pipeline.py
```

---

## 📝 更新日志

- **2026-12-15** — *几何校准、共轭射线重排抗伪影与解析重建更新*
  - 新增共轭射线 `180-MCI` 螺旋重排与 $\cos^2$ 平滑羽化（`--rebin_mode mci180`）、L2 缓存融合式 3 点轴向 SSP 滤波（`--z_filter_fwhm`）、半螺距边界自动裁剪及厂商亚像素 `DetectorCentralElement` 校准，有效抑制换圈正弦图跳变接缝与 GE 多空洞切片风车状伪影。
  - 重建端新增 GPU 扇束转平行束 2D 解析 FBP（`--fbp_mode exact`）与短程余弦边缘外推（`--antitruncation_channels`），改善外周径向 HU 跌落并抑制超视野（FOV）截断亮环。
  - 统一 `carterbox/torch-radon` 原生毫米物理尺度，改进 `CG` 尺度无关残差线搜索步长与 `SIRT / SART / ART` 权重预计算；引入连续 `tifffile.memmap` 秒读与 GPU 显存内正弦图转置，补充 `int16` HU 防溢出、`requirements.txt` 与自动化单元测试 `tests/test_pipeline.py`。
- **2026-03-18** — *`Helix2Fan+` 初始版本*
  - 基于 `faebstn96/helix2fan` 完成代码结构清理与工程化重构，通过最小化 DICOM tag 读取、数组预分配、几何缓存与向量化插值实现约两个数量级（≈100 倍+）的读取与 SSRB 重排提速。
  - 新增对 `LDCT-and-Projection-data` 中 GE 负向 $z$ 螺旋扫描的方向支持，集成 `carterbox/torch-radon` GPU 2D 扇束重建（`FBP / CG / ART / SART / SIRT`）与 NIfTI 空间几何信息写出。

---

## 🙏 致谢与参考文献

本项目的问题设定与基础流程源于 [`faebstn96/helix2fan`](https://github.com/faebstn96/helix2fan)（Wagner et al., [*ISBI 2023*](https://doi.org/10.1109/ISBI53787.2023.10230511)），跨厂商兼容性开发与定量验证依托于公开临床投影数据集 [`LDCT-and-Projection-data`](https://doi.org/10.1002/mp.14594)（Moen et al., *Medical Physics*, 2021）。

上游基础框架与本仓库实现的锥束单层重排、多排螺旋共轭射线插值、轴向 `z`-filtering 及视野截断外推校正主要参考以下文献：

```bibtex
@inproceedings{wagner2023dual,
  author    = {Wagner, Fabian and Thies, Mareike and Pfaff, Laura and Aust, Oliver and Pechmann, Sabrina and Maul, Noah and Rohleder, Maximilian and Gu, Mingxuan and Utz, Jonas and Denzinger, Felix and Maier, Andreas},
  title     = {On the Benefit of Dual-domain Denoising in a Self-Supervised Low-dose {CT} Setting},
  booktitle = {2023 IEEE 20th International Symposium on Biomedical Imaging (ISBI)},
  year      = {2023},
  pages     = {1--5},
  doi       = {10.1109/ISBI53787.2023.10230511}
}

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

---

## 📄 开源许可

本仓库代码遵循 **Apache License 2.0** 开源许可证分发——许可证全文见 [LICENSE.md](LICENSE.md)，上游项目归属（`faebstn96/helix2fan`）及 `Helix2Fan+` 的重构与新增模块说明详见 [NOTICE](NOTICE)。

本仓库不包含任何患者临床数据；使用 `LDCT-and-Projection-data` 开展实验时，请遵守 [TCIA 数据集使用条款](https://doi.org/10.7937/9NPB-2637) 并按规定引用原数据集文献。
