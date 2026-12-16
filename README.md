# 🌪️ Helix2Fan+

> **Fast & Enhanced** helical cone-beam to flat-detector 2D fan-beam rebinning and reconstruction for `DICOM-CT-PD` raw projections

[中文说明](README_ZH.md) · [Rebinning Principle (中文推导)](REBINNING_PRINCIPLE.md) · [License: Apache-2.0](LICENSE.md)

`Helix2Fan+` converts helical cone-beam CT raw projections in the [DICOM-CT-PD](https://doi.org/10.1118/1.4935406) format into **flat-detector 2D fan-beam sinograms**, paired with a GPU-accelerated slice-wise 2D reconstruction pipeline (`FBP`, `CG`, `ART`, `SART`, `SIRT`). Built as an engineering-focused continuation of [`faebstn96/helix2fan`](https://github.com/faebstn96/helix2fan), it focuses on:

- **Cross-vendor geometric accuracy & artifact suppression** — supporting both `Siemens` and negative-$z$ `GE` scans from [`LDCT-and-Projection-data`](https://doi.org/10.1002/mp.14594), with vendor-aware sub-pixel `DetectorCentralElement` calibration, conjugate-ray helical interpolation (`--rebin_mode mci180`), axial SSP `z`-filtering, and analytic fan-to-parallel 2D FBP.
- **High-throughput processing (~100x+ faster than upstream)** — minimal-tag DICOM loading, in-place buffer reuse, shared-memory multithreading, L2-cached conjugate-frame evaluation, zero-copy `memmap` TIFF handoff, and in-VRAM sinogram transposition.
- **Ready-to-use 2D sinograms for downstream research** — producing clean 2D fan-beam sinograms paired with calibrated NIfTI volumes (`spacing / origin / direction`) for dual-domain, iterative, or learned CT reconstruction experiments.

![Helix2Fan+ reconstruction preview](Figures/example_recon.png)

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

- **Rebinning (`helical_to_fanbeam.py`) runs purely on CPU** and does not require CUDA or `torch-radon`.
- **Reconstruction (`recon_from_rebined_fanbeam_sino.py`)** uses the CUDA build of [`carterbox/torch-radon`](https://github.com/carterbox/torch-radon). You may also feed the exported `*_flat_fan_projections.tif` / `.nii.gz` sinograms into any other 2D fan-beam backend (`ASTRA`, `TIGRE`, `CIL`, etc.).

### 2. Rebin Helical Projections

```bash
python helical_to_fanbeam.py \
  --path_dicom /path/to/dicom_ct_pd_folder \
  --path_out out \
  --scan_id scan_001 \
  --n_jobs 8
```

### 3. Reconstruct 2D Fan-Beam Slices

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

## ⚡ Key Improvements Over Upstream

### 1. Runtime & Memory Efficiency
`DICOM-CT-PD` scans typically consist of over $10^4$ small per-view DICOM files. `Helix2Fan+` accelerates both I/O and computation by:
- reading only minimal required DICOM tags into preallocated `float32` buffers (reused in-place during curved-to-flat rebinning);
- replacing per-pixel Python loops and process-pool array serialization with vectorized NumPy kernels, shared-memory threading, and L2-cached 2D conjugate detector frames;
- using contiguous `tifffile.memmap` loading and GPU-side sinogram transposition, reducing full-volume (> $512^3$) 2D FBP reconstruction to ~1 second on a single modern GPU.

### 2. Multi-Vendor Geometry & Helical Artifact Mitigation
To handle clinical `Siemens` and `GE` scans (including negative-$z$ table progression and high helical pitch in `LDCT-and-Projection-data`), `Helix2Fan+` introduces:
- **Signed $z$-progression & boundary cropping**: preserves negative-$z$ scan direction, fits table pitch robustly, and automatically crops incomplete half-pitch scan margins;
- **Detector geometry & sub-pixel COR calibration**: exact cylindrical/spherical ray-detector intersection and vendor-aware 0-based `DetectorCentralElement` mapping;
- **Conjugate-ray cone-beam rebinning & axial `z`-filtering**: combines single-slice cone-beam rebinning (`Noo et al., 1999`) with multi-slice $180^\circ$ complementary-ray interpolation and $\cos^2$ feathering (`Taguchi & Aradate, 1998`; `Schaller et al., 2000`) plus configurable triangular SSP `z`-filtering (`--z_filter_fwhm auto`) to suppress turn-handover sinogram seams, row clamping, and cavity windmill artifacts;
- **Analytic fan-to-parallel 2D FBP & anti-truncation filtering**: resamples flat-fan sinograms onto an exact parallel-beam grid on GPU (`--fbp_mode exact`) to avoid `FanBeam.backward` peripheral radial HU droop, paired with short-range raised-cosine edge extrapolation (`Ohnesorge et al., 2000`, `--antitruncation_channels 28`) to suppress FOV boundary truncation rings.

For a full mathematical and geometric walkthrough, see [REBINNING_PRINCIPLE.md](REBINNING_PRINCIPLE.md).

---

## 🧭 CLI Reference

### 1. `helical_to_fanbeam.py`

| Argument | Description |
| --- | --- |
| `--path_dicom` | Input `DICOM-CT-PD` raw projection directory |
| `--path_out` | Output directory (default: `out`) |
| `--scan_id` | Output filename prefix (default: `scan_001`) |
| `--idx_proj_start` / `--idx_proj_stop` | Projection index slice `[start, stop)`; defaults to full scan (`0` to `None`) |
| `--rebin_mode` | `mci180` (default, conjugate-ray $\cos^2$ feathered) or `ssrb360` (full-scan single-turn SSRB) |
| `--z_filter_fwhm` | Axial triangular SSP filter width in mm (`auto`: `1.15` for non-FFS GE, `0.0` for z-FFS Siemens) |
| `--z_spacing` | Rebinned axial slice spacing in mm (`1.0` default, or `native` for isocenter row thickness) |
| `--no_crop_valid_z` | Keep incomplete half-pitch boundary slices at scan start and end |
| `--save_all` | Also export intermediate curved-helical and flat-helical stacks |
| `--n_jobs` / `--no_multiprocessing` | Worker thread count for I/O and rebinning (default: `8`) / serial fallback |

**Outputs:**
- `*_flat_fan_projections.tif` — float32 3D sinogram `[rotview, nu, nz_rebinned]` with JSON geometry metadata embedded in the TIFF `ImageDescription` tag
- `*_flat_fan_projections.nii.gz` — NIfTI sinogram volume (plus intermediate stacks when `--save_all` is set)

### 2. `recon_from_rebined_fanbeam_sino.py`

| Argument | Description |
| --- | --- |
| `--path_proj` | Input `*_flat_fan_projections.tif` generated by Step 1 |
| `--path_out` / `--scan_id` | Output directory and filename prefix |
| `--image_size` / `--voxel_size` | In-plane matrix size (default: `512`) and physical voxel size in mm (default: `1.0`) |
| `--center_x` / `--center_y` | Target reconstruction FOV center offset `[mm]` relative to gantry isocenter |
| `--method` | `fbp` (default), `cg`, `art`, `sart`, or `sirt` |
| `--fbp_mode` | `exact` (default, GPU fan-to-parallel analytic 2D FBP) or `fanbeam_adjoint` |
| `--fbp_filter` | `hann` (default), `hamming`, `cosine`, `shepp-logan`, `ramp` / `ram-lak` |
| `--antitruncation_channels` | Short-range cosine edge extrapolation width in channels (`28` default, `0` to disable) |
| `--num_iters` / `--relaxation` / `--num_subsets` | Iteration count (`20`), relaxation (`1.0`), and ordered subsets (`8`, for `SART`) |
| `--enforce_nonnegativity` | Clamp iterative updates to $\mu \ge 0$ |
| `--batch_size` | Number of slices reconstructed per GPU batch (default: `32`) |
| `--flip_u_for_recon` / `--device` | Detector-`u` orientation (`auto` default, `true`, `false`) / device (`auto`, `cuda`) |

**Outputs:**
- `*_recon_HU_<tag>_<voxel_size>.nii.gz` & `*_recon_<tag>_<voxel_size>.nii.gz` — calibrated `int16` HU and `float32` linear attenuation ($\mu$, $\text{mm}^{-1}$) NIfTI volumes with spatial `spacing / origin / direction`
- `*_recon_<tag>.tif`, `*_metadata.json`, and `example_recon.png`

---

## 🗂️ Project Layout & Testing

```text
.
├── helical_to_fanbeam.py              # Stage 1: DICOM-CT-PD loading & helical -> 2D fan-beam rebinning
├── recon_from_rebined_fanbeam_sino.py # Stage 2: GPU 2D FBP / iterative reconstruction & NIfTI/HU export
├── requirements.txt                   # Python package dependencies
├── REBINNING_PRINCIPLE.md             # Geometric & mathematical derivation
├── LICENSE.md                         # Apache License 2.0
├── NOTICE                             # Upstream attribution & summary of modifications
├── CITATION.cff                       # Citation metadata for GitHub
├── tests/
│   └── test_pipeline.py               # Automated geometry, rebinning, I/O, and GPU scale-invariance tests
└── utils/
    ├── helper.py                      # Contiguous TIFF (memmap) & JSON metadata I/O
    ├── iterative_reconstruction.py    # GPU fan-to-parallel FBP, anti-truncation filter & CG/SIRT/SART/ART
    ├── read_data.py                   # Streaming minimal-tag DICOM-CT-PD reader & geometry parser
    ├── rebinning_functions.py         # Curved-to-flat & mci180 / ssrb360 trajectory rebinning kernels
    └── recon_utils.py                 # NIfTI coordinate metadata & preview rendering
```

Run the automated test suite with:

```bash
python tests/test_pipeline.py
```

---

## 📝 Changelog

- **2026-12-15** — *Geometry Calibration, Conjugate-Ray Rebinning & Analytic Reconstruction Update*
  - Added conjugate-ray `180-MCI` helical rebinning with $\cos^2$ feathering (`--rebin_mode mci180`), fused L2-cached 3-tap axial SSP `z`-filtering (`--z_filter_fwhm`), half-pitch boundary cropping, and vendor-aware sub-pixel `DetectorCentralElement` calibration to suppress turn-handover sinogram seams and cavity windmill artifacts.
  - Added GPU fan-to-parallel analytic 2D FBP (`--fbp_mode exact`) and short-range cosine edge extrapolation (`--antitruncation_channels`) to reduce peripheral radial HU droop and FOV boundary truncation rings.
  - Aligned `carterbox/torch-radon` operators to native physical millimeter units, added scale-invariant residual line search for `CG` and precomputed weights for `SIRT / SART / ART`, accelerated I/O with contiguous `tifffile.memmap` and in-VRAM sinogram transposition, and added `int16` HU overflow protection, `requirements.txt`, and `tests/test_pipeline.py`.
- **2026-03-18** — *Initial `Helix2Fan+` Release*
  - Refactored `faebstn96/helix2fan` for `DICOM-CT-PD` projections, achieving ~100x+ faster loading and SSRB rebinning via minimal-tag DICOM I/O, array preallocation, geometry caching, and vectorization.
  - Added signed $z$-direction handling for negative-$z$ GE scans in `LDCT-and-Projection-data`, GPU 2D fan-beam reconstruction (`FBP / CG / ART / SART / SIRT`), and NIfTI spatial geometry export.

---

## 🙏 Acknowledgements & References

This repository builds directly upon the problem formulation and original implementation of [`faebstn96/helix2fan`](https://github.com/faebstn96/helix2fan) (Wagner et al., [*ISBI 2023*](https://doi.org/10.1109/ISBI53787.2023.10230511)), and was developed and validated using the public clinical dataset [`LDCT-and-Projection-data`](https://doi.org/10.1002/mp.14594) (Moen et al., *Medical Physics*, 2021).

Key references for the upstream framework and the helical rebinning / artifact-mitigation algorithms implemented in this repository:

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

## 📄 License

This project is distributed under the **Apache License 2.0** — see [LICENSE.md](LICENSE.md) for the full license text and [NOTICE](NOTICE) for upstream attribution (`faebstn96/helix2fan`) and a summary of modifications made in `Helix2Fan+`.

No clinical patient data are included in this repository; users working with `LDCT-and-Projection-data` must comply with the corresponding [TCIA data usage policy](https://doi.org/10.7937/9NPB-2637).
