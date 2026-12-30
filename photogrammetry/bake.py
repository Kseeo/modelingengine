"""텍스처 굽기: 고정 UV 전개 위에 여러 뷰의 색을 연속 가중으로 섞는다.

면마다 뷰 하나를 고르는 방식(OpenMVS TextureMesh)은 이웃 면이 다른 뷰를 고를 때마다 색이 끊겨 얼룩·조각이
생기고, 스치듯 본 면에는 배경색이 묻는다. 여기서는 텍셀마다

    색 = Σ_뷰 w · 사진 색 / Σ w,   w = 가시성 · (정면도)^p · (마스크 경계에서 안쪽으로 떨어진 정도)

로 섞는다. w가 표면 위에서 연속이라 이음새가 없고, 마스크 경계 근처(배경이 묻는 곳)는 가중이 0으로 간다.
어느 뷰에도 안 보인 곳은 메쉬 위에서 주변 색을 확산시켜 채우고, 발목 단면(마개)은 단색으로 칠한다.
"""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from .gs.mesh import mesh_depths
from .gs.scene import Views

log = logging.getLogger(__name__)

ATLAS = 2048
POWER = 4.0          # 정면도 지수: 클수록 정면에서 본 뷰가 지배 (선명하지만 뷰 간 밝기 차가 드러남)
MIN_COS = 0.2        # 이보다 비스듬히 본 뷰는 쓰지 않음
EDGE_PX = 10.0       # 마스크 경계에서 이만큼(뷰 긴 변 960 기준 px) 안쪽이어야 가중 1
VIS_TOL = 0.012      # 가시성: 정점 깊이와 렌더 깊이의 허용 차 (메쉬 길이 대비)
FILL_EPS = 0.02      # 가중 합이 이보다 작은 텍셀은 확산 색 쪽으로
FILL_ITERS = 400
GAIN_ITERS, GAIN_RANGE = 3, (0.4, 2.5)   # 뷰별·채널별 노출 보정: 반복 횟수와 허용 범위
OUTLIER_SIGMA = 0.2  # 합의 색에서 이만큼(0~1 RGB 거리) 벗어난 표본은 가중 1/√e (가림·반사·배경 혼입 억제)
CAP_WHITE = 0.25     # 발목 단면 색 = 피부 중앙값에 흰색을 이만큼 섞은 것
PAD_ITERS = 12       # 차트 바깥으로 색을 번지게 하는 횟수 (밉맵·쌍선형 보간에서 빈 색이 섞이지 않게)


@torch.no_grad()
def rasterize_uv(uv: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """uv [M,3,2] (v 위 = 1) → 덮인 텍셀의 (평면 인덱스 [T], 면 번호 [T], 무게중심 [T,3])."""
    dev = uv.device
    p = torch.stack([uv[..., 0] * size - 0.5, (1 - uv[..., 1]) * size - 0.5], -1)   # 텍셀 중심이 정수 좌표
    lo = torch.floor(p.min(1).values).long()
    span = (torch.ceil(p.max(1).values).long() - lo + 1).max(1).values
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    fid_map = torch.full((size * size,), -1, dtype=torch.long, device=dev)
    bary_map = torch.zeros(size * size, 3, device=dev)
    prev = 0
    for S in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        sel = ((span > prev) & (span <= S) & (den.abs() > 1e-12)).nonzero()[:, 0]
        prev = S
        if not len(sel):
            continue
        oy, ox = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing="ij")
        off = torch.stack([ox, oy], -1).reshape(-1, 2)
        for k in range(0, len(sel), max(1, 4_000_000 // (S * S))):
            f = sel[k:k + max(1, 4_000_000 // (S * S))]
            q = lo[f][:, None] + off[None]                                   # [n,S²,2]
            x, y = q[..., 0].float(), q[..., 1].float()
            w0 = ((b[f, 1] - c[f, 1])[:, None] * (x - c[f, 0, None]) + (c[f, 0] - b[f, 0])[:, None] * (y - c[f, 1, None])) / den[f, None]
            w1 = ((c[f, 1] - a[f, 1])[:, None] * (x - c[f, 0, None]) + (a[f, 0] - c[f, 0])[:, None] * (y - c[f, 1, None])) / den[f, None]
            w2 = 1 - w0 - w1
            ok = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (q[..., 0] >= 0) & (q[..., 0] < size) & (q[..., 1] >= 0) & (q[..., 1] < size)
            t = (q[..., 1] * size + q[..., 0])[ok]
            fid_map[t] = f[:, None].expand(-1, S * S)[ok]
            bary_map[t] = torch.stack([w0, w1, w2], -1)[ok]
    tex = (fid_map >= 0).nonzero()[:, 0]
    return tex, fid_map[tex], bary_map[tex].clamp(min=0)


@torch.no_grad()
def _edge_weight(views: Views) -> torch.Tensor:
    """뷰별 [C,H,W]: 마스크 안에서 경계까지 거리 / EDGE_PX (0~1)."""
    m = (views.masks > 0.5).cpu().numpy().astype(np.uint8)
    px = EDGE_PX * max(views.height, views.width) / 960
    d = np.stack([cv2.distanceTransform(np.pad(x, 1), cv2.DIST_L2, 3)[1:-1, 1:-1] for x in m])
    return torch.from_numpy(np.clip(d / px, 0, 1)).to(views.masks.device)


@torch.no_grad()
def _samples(P, N, views: Views, depth, edge, L: float, chunk: int = 1_500_000):
    """뷰마다 (뷰 번호, 점 인덱스 [m], 가중 [m], 색 [m,3])를 차례로 낸다 (가중 0인 점 제외)."""
    H, W = views.height, views.width
    R, T = views.viewmats[:, :3, :3], views.viewmats[:, :3, 3]
    cam = -torch.einsum("cji,cj->ci", R, T)
    imgs = views.images.permute(0, 3, 1, 2)
    for c in range(len(views)):
        for s in range(0, len(P), chunk):
            p, n = P[s:s + chunk], N[s:s + chunk]
            cosv = (F.normalize(cam[c][None] - p, dim=1) * n).sum(1)
            k = (cosv > MIN_COS).nonzero()[:, 0]
            if not len(k):
                continue
            xc = p[k] @ R[c].T + T[c]
            z = xc[:, 2].clamp(min=1e-6)
            uvw = xc @ views.Ks[c].T
            u, v = uvw[:, 0] / z, uvw[:, 1] / z
            ok = (u > 1) & (u < W - 2) & (v > 1) & (v < H - 2) & (xc[:, 2] > 1e-6)
            grid = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[None, :, None]
            zr = F.grid_sample(depth[c][None, None], grid, mode="nearest", align_corners=False)[0, 0, :, 0]
            ok &= (zr > 0) & ((z - zr).abs() < VIS_TOL * L)
            e = F.grid_sample(edge[c][None, None], grid, mode="bilinear", align_corners=False)[0, 0, :, 0]
            w = ok.float() * cosv[k] ** POWER * e
            j = (w > 0).nonzero()[:, 0]
            if not len(j):
                continue
            col = F.grid_sample(imgs[c][None], grid[:, j], mode="bilinear", align_corners=False)[0, :, :, 0].T
            yield c, s + k[j], w[j], col


def _blend(n, samples, gains, ref=None, dev="cuda"):
    """표본을 섞은 (가중 색 합 [n,3], 가중 합 [n]). ref가 있으면 합의 색에서 벗어난 표본의 가중을 줄인다."""
    acc, wsum = torch.zeros(n, 3, device=dev), torch.zeros(n, device=dev)
    for c, idx, w, col in samples:
        col = col * gains[c]
        if ref is not None:
            w = w * torch.exp(-((col - ref[idx]) ** 2).sum(1) / (2 * OUTLIER_SIGMA ** 2))
        acc.index_add_(0, idx, w[:, None] * col)
        wsum.index_add_(0, idx, w)
    return acc, wsum


@torch.no_grad()
def solve_gains(n, samples, C: int, dev) -> torch.Tensor:
    """뷰별·채널별 배율 [C,3]: 같은 점을 본 뷰들의 색이 일치하도록 (합의 색 ↔ 배율 교대 추정).

    역광으로 찍힌 뷰는 발바닥·옆면이 검붉게 나온다. 그대로 섞으면 그 뷰가 정면인 부위만 어둡게 얼룩진다."""
    # 출발점: 뷰마다 발 전체의 평균색이 같아지도록 (맨발의 색은 부위별 차이가 작다). 겹치는 뷰가 적은 발바닥은
    # 합의만으로는 어두운 뷰끼리 맞춰지고 끝나므로, 이 사전 가정이 없으면 발바닥만 검붉게 남는다
    mean = torch.ones(C, 3, device=dev)
    has = torch.zeros(C, dtype=torch.bool, device=dev)
    for c, idx, w, col in samples:
        mean[c] = (w[:, None] * col).sum(0) / w.sum().clamp(min=1e-6)
        has[c] = True
    gains = torch.ones(C, 3, device=dev)
    if has.any():
        gains[has] = (mean[has].median(0).values[None] / mean[has].clamp(min=1e-3)).clamp(*GAIN_RANGE)
    for _ in range(GAIN_ITERS):
        acc, wsum = _blend(n, samples, gains, dev=dev)
        ref = acc / wsum.clamp(min=1e-6)[:, None]
        num, den = torch.zeros(C, 3, device=dev), torch.zeros(C, 3, device=dev)
        for c, idx, w, col in samples:
            num[c] = (w[:, None] * ref[idx]).sum(0)
            den[c] = (w[:, None] * col * gains[c]).sum(0)
        has = den[:, 0] > 0
        gains = torch.where(has[:, None], gains * (num / den.clamp(min=1e-6)), gains).clamp(*GAIN_RANGE)
        if has.any():
            gains = gains / gains[has].median(0).values.clamp(min=1e-6)     # 전체 밝기·색조는 유지
    return gains


@torch.no_grad()
def _diffuse(col, known, edges, iters: int = FILL_ITERS):
    """known이 아닌 정점의 색을 이웃 평균으로 반복 갱신 (조화 보간의 야코비 근사)."""
    n = len(col)
    i, j = edges[:, 0], edges[:, 1]
    deg = torch.zeros(n, device=col.device).index_add_(0, i, torch.ones(len(i), device=col.device)).index_add_(0, j, torch.ones(len(i), device=col.device))
    x = col.clone()
    x[~known] = col[known].mean(0) if known.any() else 0.5
    for _ in range(iters):
        s = torch.zeros_like(x).index_add_(0, i, x[j]).index_add_(0, j, x[i]) / deg.clamp(min=1)[:, None]
        x = torch.where(known[:, None], x, s)
    return x


@torch.no_grad()
def bake(V: np.ndarray, Fc: np.ndarray, uv: np.ndarray, cap: np.ndarray, views: Views, L: float,
         size: int = ATLAS) -> tuple[np.ndarray, dict]:
    """세계 좌표 정점 V, 면 Fc, 면 꼭짓점 UV, 마개 정점 마스크 → (텍스처 [size,size,3] uint8, 통계)."""
    t0 = time.time()
    dev = views.viewmats.device
    mesh = trimesh.Trimesh(V, Fc, process=False)
    Vt = torch.tensor(V, device=dev, dtype=torch.float32)
    VN = torch.tensor(np.asarray(mesh.vertex_normals), device=dev, dtype=torch.float32)
    Ft = torch.tensor(Fc, device=dev, dtype=torch.long)
    capt = torch.tensor(cap, device=dev)
    tex, fid, bary = rasterize_uv(torch.tensor(uv, device=dev, dtype=torch.float32), size)
    t1 = time.time()
    depth = mesh_depths(mesh, views)
    edge = _edge_weight(views)
    t2 = time.time()
    P = (bary[..., None] * Vt[Ft[fid]]).sum(1)
    N = F.normalize((bary[..., None] * VN[Ft[fid]]).sum(1), dim=1)
    # 정점 단위(10만 점)로 뷰별 배율과 합의 색을 구한다
    vs = list(_samples(Vt, VN, views, depth, edge, L))
    gains = solve_gains(len(Vt), vs, len(views), dev)
    vacc, vw = _blend(len(Vt), vs, gains, dev=dev)
    vacc, vw = _blend(len(Vt), vs, gains, vacc / vw.clamp(min=1e-6)[:, None], dev)
    # 안 보인 정점은 메쉬 위에서 주변 색 확산
    known = (vw > FILL_EPS) & ~capt
    vcol = _diffuse(vacc / vw.clamp(min=1e-6)[:, None], known, torch.tensor(np.asarray(mesh.edges_unique), device=dev, dtype=torch.long))
    skin = vcol[known].median(0).values if known.any() else vcol.mean(0)
    fill = (bary[..., None] * vcol[Ft[fid]]).sum(1)
    acc, wsum = _blend(len(P), _samples(P, N, views, depth, edge, L), gains, fill, dev)
    col = (acc + FILL_EPS * fill) / (wsum + FILL_EPS)[:, None]
    is_cap = capt[Ft[fid]].all(1)
    col[is_cap] = skin * (1 - CAP_WHITE) + CAP_WHITE
    t3 = time.time()
    img = torch.zeros(size * size, 3, device=dev)
    filled = torch.zeros(size * size, device=dev)
    img[tex], filled[tex] = col, 1.0
    img, filled = img.view(size, size, 3).permute(2, 0, 1)[None], filled.view(1, 1, size, size)
    for _ in range(PAD_ITERS):
        s = F.avg_pool2d(img * filled, 3, 1, 1)
        c = F.avg_pool2d(filled, 3, 1, 1)
        img = torch.where(filled > 0, img, s / c.clamp(min=1e-6))
        filled = torch.maximum(filled, (c > 0).float())
    img = torch.where(filled > 0, img, skin[None, :, None, None].expand_as(img))
    out = (img[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    seen = wsum[~is_cap] > FILL_EPS
    info = {"texels": int(len(tex)), "seen": round(float(seen.float().mean()), 3), "atlas": size,
            "gain_range": [round(float(gains.min()), 2), round(float(gains.max()), 2)],
            "sec": {"raster": round(t1 - t0, 2), "depth": round(t2 - t1, 2), "blend": round(t3 - t2, 2), "pad": round(time.time() - t3, 2)}}
    return out, info


def textured_mesh(V: np.ndarray, Fc: np.ndarray, uv: np.ndarray, image: np.ndarray) -> trimesh.Trimesh:
    """UV 이음새에서 정점을 나눈 텍스처 메쉬."""
    key = np.column_stack([Fc.reshape(-1), np.round(uv.reshape(-1, 2) * 65535).astype(np.int64)])
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(image), metallicFactor=0.0, roughnessFactor=1.0)
    return trimesh.Trimesh(V[uniq[:, 0]], inv.reshape(-1, 3), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uniq[:, 1:] / 65535.0, material=mat))
