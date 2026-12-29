"""발 템플릿 정합: 닫힌 발 템플릿을 복원 표면에 맞춰 변형해 "온전한 발" 메쉬를 만든다.

복원 표면(MVS·2DGS)은 근거가 있는 곳만 그리므로 발목이 찢기고 받침대 조각이 붙고 구멍이 남는다.
여기서는 형상의 위상(닫힌 발 하나)을 템플릿이 보장하고, 치수와 굴곡은 복원 표면이 정한다.

1. 강체 + 축척: 주축 후보 x 좌우 반전 x 축척을 GPU 일괄 ICP로 돌리고, 정밀·완전 표면 각각의
   상위 후보 중 실루엣 IoU가 가장 좋은 것을 고른다 (MVS가 빈약한 영상은 완전 표면 쪽이 맞는다).
2. 변형 그래프(ARAP): 완전한 표면(coarse = MVS에 고정한 2DGS 표면)에 큰 형태를 맞춘다.
   강성이 있어 받침대·의자 조각과 다리 쪽 잉여 표면은 따라가지 않는다.
3. 스냅: 정밀 표면(fine = MVS)으로 법선 방향 이동. 근거가 없는 정점은 오프셋을 조화 보간한다.

torch CUDA가 필요하므로 2DGS 워커 안에서 호출된다 (gs/__main__.py).
"""
from __future__ import annotations

import logging
import time
from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import trimesh
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

log = logging.getLogger(__name__)

DEFAULT_TEMPLATE = Path(__file__).parent / "assets" / "foot_template.ply"  # z 최대 = 발바닥, 발목 위에서 닫힘

SIL_VIEWS, SIL_SIZE = 30, 320          # 실루엣 항에 쓰는 뷰 수, 마스크 긴 변
MIN_SCORE = 0.08                       # 강체 정합 점수(템플릿 설명 비율 x 대상 설명 비율)가 이 미만이면 발이 아니라고 본다
NEAR = 0.03                            # 점수 계산: 템플릿 길이 대비 이 거리 안이면 설명됨
FOOT_PART = 0.35                       # 템플릿 높이의 아래 이 비율(정강이)은 강체 정합에서 가중치를 낮춘다
GRAPH_NODES = 400
GRAPH_STAGES = ((0.10, 10.0, 60), (0.06, 3.0, 60), (0.04, 1.0, 60), (0.03, 0.3, 60))  # (대응 허용 거리, ARAP 강성, 반복)
SIL_WEIGHT, RIM_TOL = 1.0, 0.03
EDGE_DIV = 170.0                       # 스냅 전 변 길이 상한 = 템플릿 길이 / 이 값
SNAP_STAGES = ((0.05, 0.03), (0.03, 0.1), (0.02, 0.3))  # (대응 허용 거리, 근거 가중). 가중이 작을수록 요철을 덜 따라감
FINISH_SMOOTH = 10


def _t(a, dev):
    return torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)


def _surface(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    p, f = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(p), np.asarray(mesh.face_normals[f])


# ---------------- 실루엣 ----------------
def make_views(viewmats: torch.Tensor, Ks: torch.Tensor, masks: torch.Tensor, n: int = SIL_VIEWS,
               size: int = SIL_SIZE) -> tuple:
    """(R [C,3,3], T [C,3], K [C,4], 부호 거리 [C,1,h,w]). masks [C,H,W] (0~1), 거리는 밖 +, 안 - (px)."""
    step = max(1, len(viewmats) // n)
    idx = torch.arange(0, len(viewmats), step, device=viewmats.device)[:n]
    H, W = masks.shape[-2:]
    sc = size / max(H, W)
    m = F.interpolate(masks[idx, None].float(), scale_factor=sc, mode="area")[:, 0] >= 0.5
    sd = [cv2.distanceTransform(1 - x, cv2.DIST_L2, 5) - cv2.distanceTransform(x, cv2.DIST_L2, 5)
          for x in m.cpu().numpy().astype(np.uint8)]
    K = Ks[idx]
    k4 = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], 1) * sc
    return viewmats[idx, :3, :3], viewmats[idx, :3, 3], k4, _t(np.stack(sd), viewmats.device)[:, None]


def _project(views, x):
    VR, VT, VK, VSD = views
    xc = torch.einsum("cij,nj->cni", VR, x) + VT[:, None]
    z = xc[..., 2].clamp(min=1e-6)
    u = VK[:, None, 0] * xc[..., 0] / z + VK[:, None, 2]
    v = VK[:, None, 1] * xc[..., 1] / z + VK[:, None, 3]
    H, W = VSD.shape[-2:]
    inb = (u > 1) & (u < W - 2) & (v > 1) & (v < H - 2) & (xc[..., 2] > 1e-6)
    return xc, z, u, v, inb


@torch.no_grad()
def _sil_iou(views, x) -> float:
    """점 스플랫 실루엣 vs 마스크, 뷰별 IoU의 중앙값."""
    VSD = views[3]
    C, _, H, W = VSD.shape
    _, _, u, v, inb = _project(views, x)
    img = torch.zeros(C, H * W, device=x.device)
    img.scatter_(1, v.long().clamp(0, H - 1) * W + u.long().clamp(0, W - 1), inb.float())
    img = F.max_pool2d(img.view(C, 1, H, W), 5, 1, 2) > 0
    m = VSD < 0
    inter = (img & m).flatten(1).sum(1).float()
    return float((inter / (img | m).flatten(1).sum(1).float().clamp(min=1)).median())


def _sil_loss(views, x, nrm, rim_tol):
    """마스크 밖으로 나간 거리² + 윤곽 정점이 마스크 경계에서 안쪽으로 떨어진 거리² (장면 단위)."""
    VR, _, VK, VSD = views
    xc, z, u, v, inb = _project(views, x)
    H, W = VSD.shape[-2:]
    grid = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[:, :, None]
    d = F.grid_sample(VSD, grid, align_corners=False, padding_mode="border")[:, 0, :, 0] * z / VK[:, None, 0]
    out = (d.clamp(min=0) ** 2 * inb).sum() / inb.sum().clamp(min=1)
    cosv = (torch.einsum("cij,nj->cni", VR, nrm) * F.normalize(xc, dim=-1)).sum(-1).abs()
    rim = inb & (cosv < 0.15) & (d < 0) & (d > -rim_tol)
    return out + (d ** 2 * rim).sum() / rim.sum().clamp(min=1)


# ---------------- 1. 강체 + 축척 ----------------
def _pca(x):
    c = x.mean(0)
    _, s, vt = np.linalg.svd(x - c, full_matrices=False)
    return c, vt, s / np.sqrt(len(x))


def _umeyama(a, b, w):
    """배치 가중 상사 변환 b ≈ s R a + t.  a, b [B,N,3], w [B,N]"""
    w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
    ma, mb = (a * w[..., None]).sum(1, keepdim=True), (b * w[..., None]).sum(1, keepdim=True)
    A, Bm = a - ma, b - mb
    U, S, Vt = torch.linalg.svd((A * w[..., None]).transpose(1, 2) @ Bm)
    D = torch.ones(len(a), 3, device=a.device)
    D[:, 2] = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    R = Vt.transpose(1, 2) @ torch.diag_embed(D) @ U.transpose(1, 2)
    s = (S * D).sum(1) / (w * (A ** 2).sum(-1)).sum(1).clamp(min=1e-12)
    return s, R, mb[:, 0] - s[:, None] * (R @ ma.transpose(1, 2))[..., 0]


@torch.no_grad()
def _icp(a, an, wa, P, PN, s, R, t, len0, iters):
    """a [B,N,3] 템플릿 점(반전 적용), wa [N] 점 가중, P [M,3] 대상. 양방향 절사 ICP 후 점수."""
    B = len(a)
    for it in range(iters + 1):
        x = s[:, None, None] * (a @ R.transpose(1, 2)) + t[:, None]
        xn = an @ R.transpose(1, 2)
        D = torch.cdist(x, P[None].expand(B, -1, -1))
        d1, i1 = D.min(2)
        d2, j2 = D.min(1)
        jj = j2[..., None].expand(-1, -1, 3)
        dot1, dot2 = (xn * PN[i1]).sum(-1), (torch.gather(xn, 1, jj) * PN[None]).sum(-1)
        if it == iters:
            break
        w1 = ((dot1 > 0.2) & (d1 <= torch.quantile(d1, 0.8, dim=1, keepdim=True))).float() * wa[None]
        w2 = ((dot2 > 0.2) & (d2 <= torch.quantile(d2, 0.5, dim=1, keepdim=True))).float() * wa[j2]
        s, R, t = _umeyama(torch.cat([a, torch.gather(a, 1, jj)], 1),
                           torch.cat([P[i1], P[None].expand(B, -1, -1)], 1), torch.cat([w1, w2], 1) + 1e-9)
    L = (s * len0)[:, None]
    f1 = ((d1 < NEAR * L) & (dot1 > 0.3)).float().mean(1)   # 템플릿 중 대상이 설명하는 비율
    f2 = ((d2 < NEAR * L) & (dot2 > 0.3)).float().mean(1)   # 대상 중 템플릿이 설명하는 비율
    return f1 * f2, s, R, t


def _axis_rotations() -> list[np.ndarray]:
    rots = []
    for perm in permutations(range(3)):
        for sg in product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for r in range(3):
                m[r, perm[r]] = sg[r]
            if np.linalg.det(m) > 0:
                rots.append(m)
    return rots


def _rigid_candidates(tp, tn, foot, P, PN, dev, top=2) -> list[tuple]:
    """대상 표면 하나에 대한 상위 후보 [(score, s, R, t, mirror)]. 템플릿 x -> s R (x * [1,1,mirror]) + t"""
    tc, tax, tsd = _pca(tp)
    pc, pax, psd = _pca(P)
    len0 = float(np.ptp(tp @ tax[0]))
    init = []
    for mirror in (1, -1):
        S = np.array([1.0, 1.0, mirror])
        for m in _axis_rotations():
            R0 = pax.T @ m @ tax
            for sc in (1.0, 0.7, 0.5):          # 대상에 다리가 길게 포함되면 주축 길이 비가 축척을 과대평가한다
                s0 = sc * psd[0] / tsd[0]
                init.append((mirror, s0, R0, pc - s0 * R0 @ (tc * S)))
    mir = _t([c[0] for c in init], dev)
    s, R, t = (_t([c[k] for c in init], dev) for k in (1, 2, 3))
    A, AN, Pt, PNt = _t(tp, dev), _t(tn, dev), _t(P, dev), _t(PN, dev)
    Sm = torch.ones(len(init), 1, 3, device=dev)
    Sm[:, 0, 2] = mir
    ones = torch.ones(len(A), device=dev)
    res = []
    for b in range(0, len(init), 48):           # 거친 탐색: 전 후보, 점 적게
        k = slice(b, b + 48)
        res.append(_icp(A[None, :1500] * Sm[k], AN[None, :1500] * Sm[k], ones[:1500], Pt[:3000], PNt[:3000],
                        s[k], R[k], t[k], len0, 12))
    sc, s, R, t = (torch.cat(x) for x in zip(*res))
    o = sc.argsort(descending=True)[:16]        # 정밀: 상위 16개, 발 부분 가중
    wa = _t(foot.astype(np.float32) * 0.9 + 0.1, dev)
    sc, s, R, t = _icp(A[None, :3000] * Sm[o], AN[None, :3000] * Sm[o], wa[:3000], Pt[:6000], PNt[:6000],
                       s[o], R[o], t[o], len0, 20)
    return [(float(sc[i]), float(s[i]), R[i].double().cpu().numpy(), t[i].double().cpu().numpy(), int(mir[o][i]))
            for i in sc.argsort(descending=True)[:top]]


# ---------------- 2. 변형 그래프 ----------------
def _fps(x: torch.Tensor, n: int) -> np.ndarray:
    idx = torch.zeros(n, dtype=torch.long, device=x.device)
    d = torch.full((len(x),), 1e30, device=x.device)
    for i in range(1, n):
        d = torch.minimum(d, ((x - x[idx[i - 1]]) ** 2).sum(1))
        idx[i] = d.argmax()
    return idx.cpu().numpy()


def _rodrigues(w):
    th = w.norm(dim=1, keepdim=True).clamp(min=1e-8)
    k = w / th
    K = torch.zeros(len(w), 3, 3, device=w.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    return torch.eye(3, device=w.device)[None] + torch.sin(th)[..., None] * K + (1 - torch.cos(th))[..., None] * K @ K


def _graph_fit(V, Fc, P, PN, L, views, dev) -> np.ndarray:
    """embedded deformation: 노드마다 회전+이동, 정점은 가까운 노드 4개의 가중 합. 점-평면 양방향 + ARAP."""
    rng = np.random.default_rng(0)
    vt = _t(V, dev)
    G = V[_fps(vt, GRAPH_NODES)]
    g, gt = _t(G, dev), cKDTree(G)
    dk, ik = gt.query(V, k=5)
    wk = np.maximum(1 - dk[:, :4] / (dk[:, 4:5] + 1e-9), 1e-4) ** 2
    wk = _t(wk / wk.sum(1, keepdims=True), dev)
    ik = torch.as_tensor(ik[:, :4], device=dev)
    nb = torch.as_tensor(gt.query(G, k=9)[1][:, 1:], device=dev)
    w = torch.zeros(len(G), 3, device=dev, requires_grad=True)
    tr = torch.zeros(len(G), 3, device=dev, requires_grad=True)
    Pt, PNt, ptree = _t(P, dev), _t(PN, dev), cKDTree(P)
    sub = rng.choice(len(V), min(len(V), 20000), replace=False)
    subt = torch.as_tensor(sub, device=dev)
    psub = rng.choice(len(P), min(len(P), 30000), replace=False)
    mesh = trimesh.Trimesh(V, Fc, process=False)

    def deform():
        Rm = _rodrigues(w)
        x = (Rm[ik] @ (vt[:, None] - g[ik])[..., None])[..., 0] + g[ik] + tr[ik]
        return (x * wk[..., None]).sum(1), Rm

    optim = torch.optim.Adam([w, tr], lr=0.002 * L)
    for tol, reg, iters in GRAPH_STAGES:
        for it in range(iters):
            x, Rm = deform()
            if it % 10 == 0:                     # 대응 갱신 (CPU KD 트리)
                xn = x.detach().cpu().numpy()
                mesh.vertices = xn
                vn = np.asarray(mesh.vertex_normals)
                d1, i1 = ptree.query(xn[sub], workers=-1)
                k1 = (d1 < tol * L) & ((vn[sub] * PN[i1]).sum(1) > 0.3)
                c1 = (subt[torch.as_tensor(k1, device=dev)], torch.as_tensor(i1[k1], device=dev))
                d2, j2 = cKDTree(xn).query(P[psub], workers=-1)
                k2 = (d2 < tol * L) & ((vn[j2] * PN[psub]).sum(1) > 0.3)
                c2 = (torch.as_tensor(j2[k2], device=dev), torch.as_tensor(psub[k2], device=dev))
                vnt = _t(vn[sub[::4]], dev)
            e1 = ((x[c1[0]] - Pt[c1[1]]) * PNt[c1[1]]).sum(1)
            e2 = ((x[c2[0]] - Pt[c2[1]]) * PNt[c2[1]]).sum(1)
            data = (e1 ** 2).mean() + (e2 ** 2).mean() if len(e1) and len(e2) else x.sum() * 0
            if views is not None:
                data = data + SIL_WEIGHT * _sil_loss(views, x[subt[::4]], vnt, RIM_TOL * L)
            pred = (Rm[:, None] @ (g[nb] - g[:, None])[..., None])[..., 0] + g[:, None] + tr[:, None]
            arap = ((pred - (g[nb] + tr[nb])) ** 2).sum(-1).mean()
            optim.zero_grad()
            ((data + reg * arap) / L ** 2).backward()
            optim.step()
    return deform()[0].detach().cpu().numpy()


# ---------------- 3. 스냅 ----------------
def _snap(mesh: trimesh.Trimesh, Q, QN, L) -> np.ndarray:
    """정점을 정밀 표면으로 법선 방향 이동. 오프셋 장을 라플라시안으로 정칙화해 근거 없는 곳은 보간된다.
    반환: 마지막 단계에서 근거가 있던 정점 마스크."""
    V = np.asarray(mesh.vertices).copy()
    n = len(V)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    lap = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    qtree, O, has = cKDTree(Q), np.zeros_like(V), np.zeros(n, bool)
    for tol, lam in SNAP_STAGES:
        X = V + O
        mesh.vertices = X
        d, i = qtree.query(X, workers=-1)
        has = (d < tol * L) & ((np.asarray(mesh.vertex_normals) * QN[i]).sum(1) > 0.4)
        tgt = O + ((Q[i] - X) * QN[i]).sum(1)[:, None] * QN[i]      # 점-평면, 누적 오프셋 기준
        W = sp.diags(has.astype(float) * lam)
        lu = splu((lap + W + 1e-8 * sp.eye(n)).tocsc())
        O = np.stack([lu.solve(W @ tgt[:, k]) for k in range(3)], 1)
    mesh.vertices = V + O
    return has


def fit(template: trimesh.Trimesh, coarse: trimesh.Trimesh, fine: trimesh.Trimesh | None, views: tuple | None,
        device: str = "cuda") -> tuple[trimesh.Trimesh | None, dict]:
    """템플릿을 맞춘 닫힌 메쉬와 통계. 발로 보이지 않으면 (None, 통계).

    coarse: 구멍이 적은 완전한 표면(큰 형태), fine: 위치가 정확한 표면(세부, None이면 coarse).
    views: make_views() 결과 (없으면 실루엣 항·선택 생략)."""
    t0 = time.time()
    fine = fine if fine is not None and len(fine.faces) else coarse
    tp, tn = _surface(template, 6000, seed=1)
    z = tp[:, 2]
    foot = z > z.min() + FOOT_PART * np.ptp(z)
    dense = np.asarray(trimesh.sample.sample_surface(template, 60000, seed=2)[0])
    cands = []
    for name, m in (("fine", fine), ("coarse", coarse)) if fine is not coarse else (("coarse", coarse),):
        P, PN = _surface(m, 12000, seed=3)
        for score, s, R, t, mirror in _rigid_candidates(tp, tn, foot, P, PN, device):
            S = np.array([1.0, 1.0, mirror])
            iou = _sil_iou(views, _t(s * (dense * S) @ R.T + t, device)) if views is not None else 0.0
            cands.append((iou + 0.5 * score, name, score, iou, s, R, t, mirror))
    _, name, score, iou, s, R, t, mirror = max(cands, key=lambda c: c[0])
    info = {"rigid_target": name, "rigid_score": round(score, 3), "rigid_iou": round(iou, 3), "mirror": mirror}
    log.info("템플릿 강체 정합: 대상 %s, 점수 %.2f, 실루엣 IoU %.2f, 좌우 반전 %s", name, score, iou, mirror < 0)
    if score < MIN_SCORE:
        return None, info
    S = np.array([1.0, 1.0, mirror])
    V = s * (np.asarray(template.vertices) * S) @ R.T + t
    Fc = np.asarray(template.faces) if mirror > 0 else np.asarray(template.faces)[:, ::-1]
    L = float(s * np.ptp(tp @ _pca(tp)[1][0]))
    t1 = time.time()
    V = _graph_fit(V, Fc, *_surface(coarse, 200_000), L, views, device)
    t2 = time.time()
    v, f = trimesh.remesh.subdivide_to_size(V, Fc, max_edge=L / EDGE_DIV, max_iter=12)  # 늘어난 면을 쪼개 해상도 확보
    out = trimesh.Trimesh(v, f, process=True)
    has = _snap(out, *_surface(fine, 400_000), L)
    trimesh.smoothing.filter_taubin(out, iterations=FINISH_SMOOTH)
    info.update(evidence=round(float(has.mean()), 3), faces=int(len(out.faces)), watertight=bool(out.is_watertight),
                sec={"rigid": round(t1 - t0, 1), "graph": round(t2 - t1, 1), "snap": round(time.time() - t2, 1)})
    return out, info
