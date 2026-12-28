"""2DGS → 메쉬: 렌더 깊이를 MVS 깊이에 고정 → TSDF 융합 → marching cubes → 최대 성분.

형상의 위치는 MVS가 정한다: 2DGS는 visual hull에서 출발해 색·실루엣으로만 학습하므로, 적게 찍힌
부위(뒤꿈치·발목)는 hull 위치에 머물러 부푼다. 그래서 뷰마다 MVS 메쉬를 렌더한 깊이와 비교해
어긋난 픽셀은 MVS 깊이로 바꾸고, MVS가 없는 곳만 2DGS 깊이로 채운다 (anchor_to_mvs).
여러 뷰가 실제로 관측한 표면만 메쉬로 만들고 (열린 메쉬), 구멍은 합성 단계(fuse.py)가 패치로 닫는다.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from ..surface import largest_component
from .scene import Views
from .train import render

log = logging.getLogger(__name__)

MIN_OBS_VIEWS = 3    # 이보다 적은 뷰의 깊이만 닿은 복셀은 표면으로 쓰지 않음 (한두 뷰 깊이는 형상 근거가 약함)
MIN_OBS_FRAC = 0.1   # 뷰가 많을 때는 전체의 이 비율 이상 (다리처럼 일부 프레임에만 걸친 잡음 조각 제외.
                     # 실측: 0.2부터는 발 표면까지 잘려 MVS 일치가 0.7 아래로 떨어짐)
TSDF_SMOOTH = 1.2    # marching cubes 전 TSDF 가우시안 평활 (복셀) → MVS 메쉬의 잔 요철 완화
MVS_TOL = 0.01       # 2DGS 깊이가 MVS와 이 이상(작업 반경 비율) 어긋난 픽셀은 MVS 깊이 사용.
                     # 실측(4개 영상): MVS 바깥으로 대각 1% 넘게 부푼 표면 28~45% → 약 1%
MVS_SAMPLES = 3_000_000  # MVS 메쉬 깊이 렌더용 표면 샘플 수


@torch.no_grad()
def render_depths(splats, views: Views) -> tuple[torch.Tensor, torch.Tensor]:
    """뷰별 (median 깊이 [C,H,W], alpha [C,H,W])."""
    ds, als = [], []
    for i in range(len(views)):
        _, a, _, _, _, med, _, _ = render(splats, views.viewmats[i:i + 1], views.Ks[i:i + 1],
                                         views.width, views.height)
        ds.append(med[0, ..., 0])
        als.append(a[0, ..., 0])
    return torch.stack(ds), torch.stack(als)


@torch.no_grad()
def mesh_depths(mesh: trimesh.Trimesh, views: Views) -> torch.Tensor:
    """메쉬를 뷰마다 렌더한 깊이 [C,H,W] (0 = 없음). 표면 샘플 점 z-버퍼.

    열린 메쉬의 구멍 너머로 보이는 안쪽 면은 표면이 아니므로, 앞면이 가장 가까운 픽셀만 유효하다.
    """
    dev = views.viewmats.device
    p, fid = trimesh.sample.sample_surface(mesh, MVS_SAMPLES, seed=0)
    pts = torch.tensor(p, device=dev, dtype=torch.float32)
    nrm = torch.tensor(mesh.face_normals[fid], device=dev, dtype=torch.float32)
    h, w = views.height, views.width
    out = []
    for i in range(len(views)):
        r, t = views.viewmats[i, :3, :3], views.viewmats[i, :3, 3]
        xc = pts @ r.T + t
        uvw = xc @ views.Ks[i].T
        z = uvw[:, 2]
        u = (uvw[:, 0] / z).round().long()
        v = (uvw[:, 1] / z).round().long()
        ok = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        front = ((pts + r.T @ t) * nrm).sum(1) < 0  # 카메라 중심 = -Rᵀt
        near = []
        for sel in (ok & front, ok & ~front):
            zb = torch.full((h * w,), 1e9, device=dev)
            zb.scatter_reduce_(0, (v * w + u)[sel], z[sel], "amin")
            near.append(-F.max_pool2d(-zb.view(1, 1, h, w), 3, 1, 1)[0, 0])  # 샘플 점 사이 틈 메움
        zf, zback = near
        out.append(torch.where((zf < 1e8) & (zf <= zback * 1.01), zf, torch.zeros_like(zf)))
    return torch.stack(out)


def anchor_to_mvs(depths: torch.Tensor, valid: torch.Tensor, mvs_depth: torch.Tensor,
                  tol: float) -> tuple[torch.Tensor, torch.Tensor, float]:
    """MVS 깊이가 있는 픽셀에서 2DGS가 없거나 tol 넘게 어긋나면 MVS 깊이로 바꾼다.

    반환: (깊이, 유효, 2DGS·MVS가 겹친 픽셀 중 MVS로 바뀐 비율 = 2DGS가 어긋난 정도).
    2DGS는 MVS와 일치하는 곳(매끈한 디테일)과 MVS가 비어 있는 곳(구멍)에만 남는다.
    """
    has = mvs_depth > 0
    off = has & valid & ((depths - mvs_depth).abs() > tol)
    use = has & (~valid | off)
    ratio = float(off.sum() / (has & valid).sum().clamp(min=1))
    return torch.where(use, mvs_depth, depths), valid | has, ratio


@torch.no_grad()
def tsdf_mesh(depths: torch.Tensor, valid: torch.Tensor, views: Views, center: np.ndarray,
              radius: float, res: int, trunc_vox: float = 4.0) -> trimesh.Trimesh:
    """valid 픽셀 깊이를 융합해 충분한 뷰가 관측한 표면만 추출 (작업 구 안, 최대 성분)."""
    dev = depths.device
    voxel = 2 * radius / res
    origin = torch.tensor(np.asarray(center) - radius + voxel / 2, device=dev, dtype=torch.float32)
    ax = torch.arange(res, device=dev, dtype=torch.float32) * voxel
    gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
    pts = torch.stack([gx, gy, gz], -1).reshape(-1, 3) + origin
    tsdf = torch.ones(len(pts), device=dev)
    weight = torch.zeros(len(pts), device=dev)
    trunc = trunc_vox * voxel
    for i in range(len(views)):
        xc = pts @ views.viewmats[i, :3, :3].T + views.viewmats[i, :3, 3]
        uvw = xc @ views.Ks[i].T
        z = uvw[:, 2]
        u = (uvw[:, 0] / z).round().long()
        v = (uvw[:, 1] / z).round().long()
        inb = (z > 1e-6) & (u >= 0) & (u < views.width) & (v >= 0) & (v < views.height)
        idx = inb.nonzero()[:, 0]
        d = depths[i, v[idx], u[idx]]
        ok = valid[i, v[idx], u[idx]] & (d > 0)
        sdf = d - z[idx]
        ok &= sdf > -trunc
        idx, sdf = idx[ok], sdf[ok]
        s = (sdf / trunc).clamp(-1, 1)
        w0 = weight[idx]
        tsdf[idx] = (tsdf[idx] * w0 + s) / (w0 + 1)
        weight[idx] = w0 + 1

    inside = torch.linalg.norm(pts - torch.tensor(center, device=dev, dtype=torch.float32), dim=1) < radius
    seen = ((weight >= max(MIN_OBS_VIEWS, MIN_OBS_FRAC * len(views))) & inside).reshape(res, res, res).cpu().numpy()
    vol = tsdf.reshape(res, res, res).cpu().numpy()
    if TSDF_SMOOTH > 0:
        vol = ndimage.gaussian_filter(vol, TSDF_SMOOTH)
    verts, faces, _, _ = marching_cubes(vol, 0.0, mask=seen)
    mesh = trimesh.Trimesh(verts * voxel + origin.cpu().numpy(), faces, process=False)
    # marching_cubes 기본 방향은 값이 큰 쪽(TSDF 양수 = 빈 공간)이 바깥 → 면 방향 보정 불필요
    return largest_component(mesh)
