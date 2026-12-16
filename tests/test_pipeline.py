# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Licensed under the Apache License, Version 2.0; see LICENSE.md and NOTICE.

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon_from_rebined_fanbeam_sino import _convert_to_hu
from utils.iterative_reconstruction import (
    build_exact_fan_to_parallel_context,
    build_fanbeam_operator,
    precompute_iterative_weights,
    reconstruct_batch,
)
from utils.rebinning_functions import (
    _resolve_detector_centers_0based,
    rebin_curved_to_flat_detector,
    rebin_helical_to_fan_beam_trajectory,
)


def test_vendor_detector_center_mapping():
    ge_args = SimpleNamespace(nu=888, nv=64, det_central_element=[444.75, 32.5], resolved_detector_u_flip=False)
    cu_ge, cv_ge = _resolve_detector_centers_0based(ge_args)
    assert np.isclose(cu_ge, 442.25), f"Expected GE cu=442.25, got {cu_ge}"
    assert np.isclose(cv_ge, 31.5), f"Expected GE cv=31.5, got {cv_ge}"

    siem_args = SimpleNamespace(nu=736, nv=64, det_central_element=[369.625, 32.5], resolved_detector_u_flip=True)
    cu_s, cv_s = _resolve_detector_centers_0based(siem_args)
    assert np.isclose(cu_s, 366.375), f"Expected Siemens cu=366.375, got {cu_s}"
    assert np.isclose(cv_s, 31.5), f"Expected Siemens cv=31.5, got {cv_s}"


def test_mci180_eliminates_sinogram_seam_and_clamping():
    dso, dsd = 538.52, 946.746
    nv, dv = 64, 1.098782
    nu, du = 148, 1.0239 * 6.0
    rotview = 164
    pitch = -55.0  # High pitch 1.375:1 negative-z GE scan
    n_turns = 4
    n_proj = n_turns * rotview

    angles = np.arange(n_proj, dtype=np.float64) * (2.0 * np.pi / rotview) - (np.pi / 2.0)
    z_positions = 80.0 + (np.arange(n_proj, dtype=np.float64) / rotview) * pitch

    u_pos = (np.arange(nu, dtype=np.float64) - nu / 2.0 + 0.5) * du
    v_pos = (np.arange(nv, dtype=np.float64) - nv / 2.0 + 0.5) * dv

    # Analytic ray integral of water cylinder (R=130mm) + off-axis air cavity sphere (r=10mm at (65, 35, -28))
    def sim_rays(sx, sy, sz, dx, dy, dz):
        dxy2 = dx * dx + dy * dy
        b_c = sx * dx + sy * dy
        c_c = sx * sx + sy * sy - 130.0**2
        disc = np.maximum(0.0, b_c * b_c - dxy2 * c_c)
        l_cyl = np.maximum(0.0, (-b_c + np.sqrt(disc)) / np.maximum(dxy2, 1e-12) - (-b_c - np.sqrt(disc)) / np.maximum(dxy2, 1e-12)) * (disc > 0)
        ox, oy, oz = sx - 65.0, sy - 35.0, sz - (-28.0)
        b_s = ox * dx + oy * dy + oz * dz
        d_s = b_s * b_s - (ox * ox + oy * oy + oz * oz - 10.0**2)
        chord_s = 2.0 * np.sqrt(np.maximum(0.0, d_s)) * (d_s > 0)
        return (0.019 * (l_cyl - chord_s)).astype(np.float32)

    a_radon = angles[:, None, None] + np.pi / 2.0
    ddo = dsd - dso
    sx = dso * np.sin(a_radon)
    sy = dso * np.cos(a_radon)
    sz = z_positions[:, None, None]
    ex = u_pos[None, None, :] * np.cos(a_radon) - ddo * np.sin(a_radon)
    ey = -u_pos[None, None, :] * np.sin(a_radon) - ddo * np.cos(a_radon)
    ez = sz - v_pos[None, :, None]
    rx, ry, rz = ex - sx, ey - sy, ez - sz
    rn = np.sqrt(rx * rx + ry * ry + rz * rz)
    proj_flat = sim_rays(sx, sy, sz, rx / rn, ry / rn, rz / rn)

    base_kwargs = dict(
        nu=nu,
        nv=nv,
        du=du,
        dv=dv,
        dso=dso,
        dsd=dsd,
        ddo=ddo,
        pitch=pitch,
        dv_rebinned=1.0,
        z_start_rebinned=-25.0,
        nz_rebinned=10,
        rotview=rotview,
        manufacturer="GE",
        resolved_detector_u_flip=False,
        has_z_ffs=False,
        angles=angles.tolist(),
        z_positions=z_positions.tolist(),
        dz_ffs=np.zeros_like(z_positions).tolist(),
    )

    sino_ssrb = rebin_helical_to_fan_beam_trajectory(
        SimpleNamespace(**base_kwargs, rebin_mode="ssrb360", z_filter_fwhm=0.0),
        proj_flat,
    )
    sino_mci = rebin_helical_to_fan_beam_trajectory(
        SimpleNamespace(**base_kwargs, rebin_mode="mci180", z_filter_fwhm=0.0),
        proj_flat,
    )

    # Exact 2D ground-truth sinogram at slice k=5 (z = -30.0 mm)
    zt = -30.0
    a1 = angles[:rotview, None] + np.pi / 2.0
    sx2, sy2 = dso * np.sin(a1), dso * np.cos(a1)
    ex2 = u_pos[None, :] * np.cos(a1) - ddo * np.sin(a1)
    ey2 = -u_pos[None, :] * np.sin(a1) - ddo * np.cos(a1)
    rx2, ry2 = ex2 - sx2, ey2 - sy2
    rn2 = np.hypot(rx2, ry2)
    sino_gt = sim_rays(sx2, sy2, np.full_like(rx2, zt), rx2 / rn2, ry2 / rn2, np.zeros_like(rx2))

    rmse_ssrb = float(np.sqrt(np.mean((sino_ssrb[:, :, 5] - sino_gt) ** 2)))
    rmse_mci = float(np.sqrt(np.mean((sino_mci[:, :, 5] - sino_gt) ** 2)))
    seam_ssrb = float(np.max(np.mean(np.abs(np.diff(sino_ssrb[:, :, 5] - sino_gt, axis=0)), axis=1)))
    seam_mci = float(np.max(np.mean(np.abs(np.diff(sino_mci[:, :, 5] - sino_gt, axis=0)), axis=1)))
    assert rmse_mci < 0.5 * rmse_ssrb, f"Expected >2x RMSE reduction on cut cavity, got ssrb={rmse_ssrb}, mci={rmse_mci}"
    assert seam_mci < 0.35 * seam_ssrb, f"Expected >3x seam discontinuity reduction, got ssrb={seam_ssrb}, mci={seam_mci}"


def test_hu_overflow_protection():
    extreme = np.array([0.0, 0.0186, 2.5], dtype=np.float32)
    hu = _convert_to_hu(extreme, {"hu_factor": 0.0186})
    assert hu.dtype == np.int16
    assert hu[0] == -1000
    assert hu[1] == 0
    assert hu[2] == 32767, f"Expected saturated +32767 instead of negative wraparound, got {hu[2]}"


def test_gpu_voxel_size_invariance_and_exact_fbp():
    if not torch.cuda.is_available():
        return
    rotview, nu = 360, 680
    dso, ddo, du = 540.0, 410.0, 1.0
    angles = (np.linspace(0.0, 2.0 * np.pi, rotview, endpoint=False) - np.pi / 2.0).tolist()
    meta = {"angles": angles, "rotview": rotview, "dso": dso, "ddo": ddo, "du": du}

    # Build synthetic physical sinogram of a 90mm radius water disc (mu = 0.02 mm^-1) at voxel_size = 0.65 mm
    vs = 0.65
    n_img = 384
    radon_gt = build_fanbeam_operator(meta, det_count=nu, image_size=n_img, voxel_size=vs, device="cuda")
    yy, xx = torch.meshgrid(
        (torch.arange(n_img, device="cuda") - n_img / 2.0 + 0.5) * vs,
        (torch.arange(n_img, device="cuda") - n_img / 2.0 + 0.5) * vs,
        indexing="ij",
    )
    disc = ((xx * xx + yy * yy) <= 90.0**2).float() * 0.02
    with torch.no_grad():
        sino = radon_gt.forward(disc[None])

        ctx = build_exact_fan_to_parallel_context(meta, det_count=nu, image_size=n_img, voxel_size=vs, device="cuda")
        rec_exact = reconstruct_batch(
            radon_gt, sino, "fbp", n_img, nu, 1, 1.0, 1, "hann", fbp_mode="exact", fan_to_par_ctx=ctx
        )
        rec_cg = reconstruct_batch(
            radon_gt, sino, "cg", n_img, nu, 15, 1.0, 1, "hann", enforce_nonnegativity=True
        )
        w_sirt = precompute_iterative_weights(radon_gt, "sirt", rotview, n_img, nu, 1, "cuda")
        rec_sirt = reconstruct_batch(
            radon_gt, sino, "sirt", n_img, nu, 25, 1.0, 1, "hann", enforce_nonnegativity=True, precomputed_weights=w_sirt
        )

    center_mask = (xx * xx + yy * yy) <= 30.0**2
    edge_in_mask = ((xx * xx + yy * yy) >= 70.0**2) & ((xx * xx + yy * yy) <= 82.0**2)
    outside_mask = (xx * xx + yy * yy) >= 105.0**2

    for name, rec in [("exact_fbp", rec_exact[0]), ("cg_nn", rec_cg[0]), ("sirt_nn", rec_sirt[0])]:
        c_mu = float(rec[center_mask].mean().item())
        e_mu = float(rec[edge_in_mask].mean().item())
        o_mu = float(rec[outside_mask].abs().mean().item())
        assert abs(c_mu - 0.02) < 0.0012, f"{name} center mu={c_mu} deviated from 0.02 at voxel_size={vs}"
        assert abs(e_mu - 0.02) < 0.0015, f"{name} peripheral mu={e_mu} drooped from 0.02 at voxel_size={vs}"
        assert o_mu < 0.001, f"{name} outside disc mu={o_mu} non-zero (FOV scaling error!)"

        # Truncated large object test: verify 28-channel cosine extrapolation suppresses boundary bright ring
    big_disc = ((xx * xx + yy * yy) <= 210.0**2).float() * 0.02
    nu_trunc = 360
    radon_tr = build_fanbeam_operator(meta, det_count=nu_trunc, image_size=n_img, voxel_size=vs, device="cuda")
    ctx_tr = build_exact_fan_to_parallel_context(meta, det_count=nu_trunc, image_size=n_img, voxel_size=vs, device="cuda")
    with torch.no_grad():
        sino_tr = radon_tr.forward(big_disc[None])
        rec_no_extrap = reconstruct_batch(
            radon_tr, sino_tr, "fbp", n_img, nu_trunc, 1, 1.0, 1, "hann",
            fbp_mode="exact", fan_to_par_ctx=ctx_tr, antitruncation_channels=0,
        )[0]
        rec_extrap = reconstruct_batch(
            radon_tr, sino_tr, "fbp", n_img, nu_trunc, 1, 1.0, 1, "hann",
            fbp_mode="exact", fan_to_par_ctx=ctx_tr, antitruncation_channels=28,
        )[0]
    fov_ring_mask = ((xx * xx + yy * yy) >= 88.0**2) & ((xx * xx + yy * yy) <= 102.0**2)
    peak_no_extrap = float(rec_no_extrap[fov_ring_mask].max().item())
    peak_extrap = float(rec_extrap[fov_ring_mask].max().item())
    assert peak_extrap < 0.65 * peak_no_extrap, (
        f"Expected anti-truncation extrapolation to suppress FOV boundary spike, got {peak_no_extrap} -> {peak_extrap}"
    )


def test_tiff_metadata_memmap_roundtrip():
    import tempfile
    from utils.helper import load_tiff_stack_with_metadata, save_to_tiff_stack, save_to_tiff_stack_with_metadata

    arr = np.linspace(-1.0, 2.5, 4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    meta_in = {"scan_id": "test_01", "dso": 538.52, "angles": [0.0, 1.57]}
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "sino.tif"
        p2 = Path(td) / "recon.tif"
        save_to_tiff_stack_with_metadata(arr, p1, meta_in)
        loaded, meta_out = load_tiff_stack_with_metadata(p1)
        assert np.allclose(np.asarray(loaded), arr)
        assert meta_out["scan_id"] == "test_01" and np.isclose(meta_out["dso"], 538.52)
        save_to_tiff_stack(arr.astype(np.int16), p2)
        assert p2.is_file()


def test_recon_geometry_isocenter_origin_and_lps_z():
    import SimpleITK as sitk
    from utils.recon_utils import build_recon_geometry, set_image_geometry

    # Siemens FFS case (e.g., C030: 512x512, voxel_size=0.9765625, gantry z +21 -> +377)
    meta_siemens = {
        "manufacturer": "SIEMENS",
        "patient_position": "FFS",
        "z_positions": [21.08, 377.74],
        "dv_rebinned": 1.0,
        "z_start_rebinned": 38.2987,
    }
    sp_s, org_s, dir_s = build_recon_geometry(0.9765625, meta_siemens, center=(0.0, 0.0), image_size=512)
    assert np.isclose(org_s[0], -249.51171875) and np.isclose(org_s[1], -249.51171875)
    assert np.isclose(org_s[2], -38.2987) and dir_s[8] == -1.0

    # Verify image center ((512-1)/2, (512-1)/2) maps strictly to gantry isocenter (0.0, 0.0) in ITK world space
    img = sitk.Image(512, 512, 10, sitk.sitkInt16)
    set_image_geometry(img, sp_s, org_s, dir_s)
    pt_center = img.TransformContinuousIndexToPhysicalPoint((255.5, 255.5, 0.0))
    assert np.allclose(pt_center, (0.0, 0.0, -38.2987))

    # GE FFS case (e.g., C009: already in LPS Z)
    meta_ge = {
        "manufacturer": "GE",
        "patient_position": "FFS",
        "z_positions": [2.03, -324.34],
        "dv_rebinned": 1.0,
        "z_start_rebinned": -17.702,
    }
    sp_g, org_g, dir_g = build_recon_geometry(0.775391, meta_ge, center=(-2.5, -24.5), image_size=512)
    assert np.isclose(org_g[0], -2.5 - 255.5 * 0.775391)
    assert np.isclose(org_g[1], -24.5 - 255.5 * 0.775391)
    assert np.isclose(org_g[2], -17.702) and dir_g[8] == -1.0


if __name__ == "__main__":
    test_vendor_detector_center_mapping()
    test_mci180_eliminates_sinogram_seam_and_clamping()
    test_hu_overflow_protection()
    test_tiff_metadata_memmap_roundtrip()
    test_recon_geometry_isocenter_origin_and_lps_z()
    test_gpu_voxel_size_invariance_and_exact_fbp()
    print("ALL TESTS PASSED SUCCESSFULLY!")
