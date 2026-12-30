"""발 형상 정합: 닫힌 발 템플릿을 발 전용 마스크의 visual hull에 놓고, 실루엣·MVS 점·학습 법선으로 다듬는다.

복원 표면(MVS 메쉬·2DGS)은 어려운 영상에서 찢기고 겹쳐 정합 대상으로 쓸 수 없다. 반면 발 전용 마스크의
visual hull은 포즈만 맞으면 항상 발 모양이므로 이것을 뼈대로 삼는다.

1. 강체 + 축척: hull 표면에 템플릿을 맞춘 후보를 만든다. hull에는 다리가 붙어 있고 템플릿에는 발목 그루터기뿐이라
   hull 전체에 맞추면 템플릿이 다리 쪽에 놓일 수 있다. 그래서 다리 쪽 끝과 발끝을 먼저 찾아(open_end) 발끝을 기준으로
   발 길이를 바꿔 가며 맞춘 후보를 더하고, 발끝이 어긋난 후보는 버린다.
2. 변형 그래프(ARAP) 1차: 실루엣만으로 큰 형태 (MVS를 기다리는 동안 끝난다). 자세 후보마다 왼발·오른발 가설을 모두
   맞춰 보고 실루엣을 비슷하게 설명하는 가설 중 덜 찌그러지고 학습 법선과 잘 맞는 것을 고른다.
3. MVS 조밀 점 거르기: 템플릿 근처 + 그 점을 본 뷰 대부분에서 마스크 안 + 고립점 제거. MVS *메쉬*는 쓰지 않는다.
4. 변형 그래프 2차(실루엣 + 점) → 스냅 → 학습 법선 결합.
5. 발목을 평면으로 자르고 평평하게 닫는다. 결과는 발 기준 좌표(발끝 +x, 위 +z, 발바닥 z = 0).

가림 처리: 발 전용 마스크에서는 의자·손·반대쪽 다리가 발을 가린 곳도 "마스크 밖"이다. 이를 빈 공간으로
취급하면 가려진 발목·뒤꿈치가 깎여 나간다. 그래서 마스크 밖 픽셀은 학습 깊이가 그 정점보다 뚜렷이 멀 때만
(= 배경이 보일 때만) 빈 공간으로 보고 벌칙을 준다. 가려서 못 본 부위는 템플릿 모양이 유지된다.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import normals as NM
from . import template as T
from .gs import hull as hull_mod
from .gs.mesh import mesh_depths
from .gs.scene import Views

log = logging.getLogger(__name__)

DEFAULT_TEMPLATE = Path(__file__).parent / "assets" / "foot_template_v2.npz"  # scripts/make_foot_template.py로 생성
HULL_RES, HULL_RATIO, HULL_MIN_VIEWS = 160, 0.75, 5
HULL_SEEN = 0.5                     # 가장 많이 찍힌 곳의 이 비율보다 적은 뷰에만 찍힌 공간은 hull에서 뺀다 (화면 밖 다리, 시선 방향 덩어리)
OPEN_OFFSET = 0.04                  # 열린 끝 찾기: hull 표면에서 바깥으로 이만큼 띄운 점을 본다 (hull 대각 대비)
OPEN_MAX = 0.03                     # 그 점이 빈 공간으로 확인된 뷰의 비율이 이 미만이면 열린 점 (물체가 hull 밖으로 이어진다)
OPEN_MIN = 0.01                     # 열린 점 덩어리가 hull 표면의 이 비율은 돼야 다리 쪽 끝으로 본다
FOOT_BALL = 1.1                     # 발끝에서 발 길이의 이 배 안쪽 hull만 발로 본다 (템플릿 그루터기 끝이 1.08배)
TOE_SCALES = tuple(np.geomspace(0.4, 1.15, 7))   # 발 길이 후보 = (발끝 ~ 다리 쪽 끝 거리) x 이 값. 실측 0.83~1.08
TIP_TOL = 0.25                      # 후보의 발끝이 찾은 발끝에서 발 길이의 이 비율 넘게 떨어지면 버린다 (옳은 정합은 0.1 이내)
TOE_TRUST = 0.1                     # 발끝 조건을 지킨 최선 후보가 조건 없는 최선보다 이만큼 넘게 나쁘면 찾은 발끝을 믿지 않는다
MIN_RECALL = 0.3                    # hull 투영이 마스크를 이만큼도 못 덮는 뷰는 오분할로 보고 실루엣에서 뺀다
SIL_VIEWS, SIL_SIZE = 40, 320
FREE_MARGIN = 0.12                  # 관측 깊이가 정점 깊이보다 이 비율 넘게 멀어야 빈 공간 (학습 깊이 오차 ~5%)
FREE_SPREAD = 1.35                  # 마스크 안 (hull 깊이 / 학습 깊이)의 p90/p10이 이보다 크면 그 뷰의 깊이는 안 믿음
FREE_POOL = 7                       # 경계에서 번진 깊이 제거: 주변 마스크 밖 픽셀 중 가장 먼 값 (학습 깊이 해상도 px)
MIN_FREE_VIEWS = 12                 # 학습 깊이를 믿을 수 있는 뷰가 이보다 적으면 가림 구분을 포기하고 전체 뷰의 실루엣을 쓴다
STAGES_SIL = ((10.0, 60), (3.0, 60))                                  # (ARAP 강성, 반복)
N_POSES = 2                         # 좌우를 가릴 자세 후보 수. 후보마다 왼발·오른발 두 가설을 실루엣에 맞춰 본다
SAME_POSE = 0.94                    # 발끝·발바닥 방향의 코사인이 모두 이 이상(20° 안)이면 같은 자세 후보로 본다
IOU_SLACK = 0.05                    # 실루엣 IoU가 가장 좋은 가설보다 이만큼 넘게 낮은 가설은 고르지 않는다
GAP_VIEWS = 32                      # 가설의 법선 일치도를 잴 때 쓰는 뷰 수
STAGES_PTS = ((0.06, 3.0, 40), (0.04, 1.0, 120))                     # (대응 허용 거리, ARAP 강성, 반복)
PT_NEAR, PT_VOTE, PT_MIN_SEEN = 0.05, 0.7, 3   # 점 거르기: 템플릿까지 거리(길이 대비), 마스크 안 비율, 최소 가시 뷰
PT_OUT = 0.015                      # 실루엣으로 맞춘 템플릿보다 이만큼 넘게 바깥인 점은 버림 (발은 실루엣 안에 있다)
MIN_POINTS = 2000
PT_K, PT_RADIUS, PT_MIN_SUPPORT = 48, 0.015, 8   # 정점별 근거: 가까운 점 수, 법선 축 주변 반경(길이 대비), 최소 지지 점 수
PT_SPREAD = 0.006                   # 지지 점들의 법선 방향 흩어짐(MAD, 길이 대비)이 이 정도면 신뢰 1/e
# (대응 허용 거리, 근거 가중). 가중 0.03 = 파장 약 5 cm 아래는 점을 따르지 않는다: MVS는 무늬 없는 피부에서 1~3 cm 크기의
# 거짓 요철을 만들므로 점은 큰 형태(아치 높이·폭)만 정하고, 그 아래 굴곡(발가락·복사뼈)은 학습 법선이 정한다
SNAP_STAGES = ((0.05, 0.03), (0.03, 0.03))
CUT_Z = 0.34                        # 발목 절단 높이: 발바닥에서 발 길이의 이 비율 (복사뼈 바로 위, 250 mm 발에서 85 mm)
FRAME_PART = 0.5                    # 발 기준 좌표를 정할 때 쓰는 템플릿 부분: 높이의 이 비율 아래쪽 (발목 위는 자세에 따라 꺾인다)


def _tensor(a, dev):
    return torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)


# ---------------- 템플릿 ----------------
@dataclass
class Template:
    v: np.ndarray        # [N,3] z 최대 = 발바닥, x 최소 = 발끝
    f: np.ndarray        # [M,3]
    h: np.ndarray        # [N] 늘리기 전 높이 (끝단 0 → 발바닥 1)
    length: float
    uv: np.ndarray       # [M,3,2] 면 꼭짓점별 UV (v 위쪽 = 1)


def load_template(path=None, edge_div: float = T.EDGE_DIV) -> Template:
    """자산(정강이를 늘린 템플릿 + UV 전개)을 읽어 변 길이 상한까지 세분한다. UV·높이는 원래 면 안에서 선형이라 무게중심 보간으로 정확히 물려받는다."""
    d = np.load(path or DEFAULT_TEMPLATE)
    v0, f0, h0, uv0, L = d["v"].astype(np.float64), d["f"].astype(np.int64), d["h"].astype(np.float64), d["uv"].astype(np.float64), float(d["length"])
    v, f, idx = trimesh.remesh.subdivide_to_size(v0, f0, max_edge=L / edge_div, max_iter=12, return_index=True)
    tri = v0[f0[idx]]
    uv, hc = np.zeros((len(f), 3, 2)), np.zeros((len(f), 3))
    for k in range(3):
        b = np.nan_to_num(trimesh.triangles.points_to_barycentric(tri, v[f[:, k]]), nan=1 / 3)
        uv[:, k] = (b[..., None] * uv0[idx]).sum(1)
        hc[:, k] = (b * h0[f0[idx]]).sum(1)
    m = trimesh.Trimesh(v, f, process=False)
    m.merge_vertices()
    h = np.zeros(len(m.vertices))
    h[np.asarray(m.faces)] = hc
    return Template(np.asarray(m.vertices), np.asarray(m.faces), h, L, uv)


# ---------------- 실루엣 + 빈 공간 ----------------
@dataclass
class Sil:
    R: torch.Tensor      # [C,3,3]
    T: torch.Tensor      # [C,3]
    K: torch.Tensor      # [C,4] fx, fy, cx, cy (실루엣 해상도)
    sdf: torch.Tensor    # [C,1,h,w] 부호 거리 px (밖 +)
    far: torch.Tensor | None   # [C,1,h,w] 그 픽셀 너머로 보이는 깊이 (장면 단위). None이면 마스크 밖은 전부 빈 공간


@torch.no_grad()
def view_far_depth(pred: NM.Prediction, ref_depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """학습 깊이를 뷰별로 기준 깊이(hull 렌더)에 맞춘 뒤 마스크 밖 픽셀의 '너머 깊이' [C,h,w]와 뷰별 신뢰 [C]."""
    d = pred.depth
    C, h, w = d.shape
    zr = F.interpolate(ref_depth[:, None], size=(h, w), mode="nearest")[:, 0]
    m = F.interpolate(pred.views.masks[:, None].float(), size=(h, w), mode="area")[:, 0]
    far = torch.zeros_like(d)
    ok = torch.zeros(C, dtype=torch.bool, device=d.device)
    for c in range(C):
        k = (zr[c] > 0) & (m[c] > 0.99) & (d[c] > 1e-6)
        if k.sum() < 50:
            continue
        r = zr[c][k] / d[c][k]
        q = torch.quantile(r, r.new_tensor([0.1, 0.5, 0.9]))
        if q[2] / q[0] > FREE_SPREAD:
            continue
        out = torch.where(m[c] < 0.5, d[c] * q[1], torch.zeros_like(d[c]))
        far[c] = F.max_pool2d(out[None, None], FREE_POOL, 1, FREE_POOL // 2)[0, 0]
        ok[c] = True
    return far, ok


@torch.no_grad()
def open_end(hp: np.ndarray, hn: np.ndarray, pv: Views, far: torch.Tensor, ok: torch.Tensor) -> tuple[np.ndarray, np.ndarray] | None:
    """hull에서 다리 쪽 끝의 중심 E와 발끝 T. 못 찾으면 None.  hp·hn = hull 표면 점·법선, far·ok = view_far_depth 결과.

    발은 사방에서 찍히므로 표면 바로 바깥이 어느 뷰에선가 빈 공간(마스크 밖이고 배경이 보임)으로 확인된다. 다리는 화면
    밖으로 이어지므로 잘린 끝의 바깥은 어느 뷰에서도 빈 공간이 아니다. 그런 점이 모인 가장 큰 덩어리가 다리 쪽 끝이고,
    거기서 가장 먼 hull 점이 발끝이다 (발을 든 자세·발목 각도와 무관)."""
    dev = pv.viewmats.device
    size = float(np.linalg.norm(np.ptp(hp, 0)))
    q = _tensor(hp + OPEN_OFFSET * size * hn, dev)
    H, W = pv.masks.shape[-2:]
    free = torch.zeros(len(q), device=dev)
    use = torch.nonzero(ok)[:, 0].tolist()
    for i in use:
        xc = q @ pv.viewmats[i, :3, :3].T + pv.viewmats[i, :3, 3]
        uvw = xc @ pv.Ks[i].T
        z = uvw[:, 2].clamp(min=1e-6)
        u, v = uvw[:, 0] / z, uvw[:, 1] / z
        inb = (xc[:, 2] > 1e-6) & (u > 2) & (u < W - 3) & (v > 2) & (v < H - 3)
        grid = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[None, :, None]
        m = F.grid_sample(pv.masks[i][None, None].float(), grid, align_corners=False)[0, 0, :, 0] > 0.5
        f = F.grid_sample(far[i][None, None], grid, align_corners=False)[0, 0, :, 0]
        free += inb & ~m & (f > z * (1 + FREE_MARGIN))
    idx = np.flatnonzero((free / max(len(use), 1)).cpu().numpy() < OPEN_MAX)
    if len(idx) < OPEN_MIN * len(hp):
        return None
    pr = cKDTree(hp[idx]).query_pairs(OPEN_OFFSET * size, output_type="ndarray")
    lab = connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx))), directed=False)[1]
    cnt = np.bincount(lab)
    if cnt.max() < OPEN_MIN * len(hp):
        return None
    E = hp[idx[lab == cnt.argmax()]].mean(0)
    return E, hp[np.linalg.norm(hp - E, axis=1).argmax()]


def make_sil(views: Views, keep: np.ndarray, far: torch.Tensor | None = None, n: int = SIL_VIEWS,
             size: int = SIL_SIZE) -> Sil:
    """keep인 뷰에서 n장을 고르게. far [C,h,w]는 views와 같은 순서 (없으면 가림 구분 없이)."""
    dev = views.viewmats.device
    cand = np.flatnonzero(keep)
    idx = torch.as_tensor(cand[np.linspace(0, len(cand) - 1, min(n, len(cand))).round().astype(int)], device=dev)
    H, W = views.masks.shape[-2:]
    sc = size / max(H, W)
    m = F.interpolate(views.masks[idx, None].float(), scale_factor=sc, mode="area")[:, 0] >= 0.5
    sd = [cv2.distanceTransform(1 - x, cv2.DIST_L2, 5) - cv2.distanceTransform(x, cv2.DIST_L2, 5)
          for x in m.cpu().numpy().astype(np.uint8)]
    K = views.Ks[idx]
    k4 = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], 1) * sc
    sdf = _tensor(np.stack(sd), dev)[:, None]
    f = None if far is None else F.interpolate(far[idx, None], size=sdf.shape[-2:], mode="bilinear", align_corners=False)
    return Sil(views.viewmats[idx, :3, :3], views.viewmats[idx, :3, 3], k4, sdf, f)


def _project(sil: Sil, x):
    xc = torch.einsum("cij,nj->cni", sil.R, x) + sil.T[:, None]
    z = xc[..., 2].clamp(min=1e-6)
    u = sil.K[:, None, 0] * xc[..., 0] / z + sil.K[:, None, 2]
    v = sil.K[:, None, 1] * xc[..., 1] / z + sil.K[:, None, 3]
    H, W = sil.sdf.shape[-2:]
    inb = (u > 1) & (u < W - 2) & (v > 1) & (v < H - 2) & (xc[..., 2] > 1e-6)
    grid = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[:, :, None]
    d = F.grid_sample(sil.sdf, grid, align_corners=False, padding_mode="border")[:, 0, :, 0]
    if sil.far is None:
        free = torch.ones_like(inb)
    else:
        free = F.grid_sample(sil.far, grid, align_corners=False, padding_mode="border")[:, 0, :, 0] > z * (1 + FREE_MARGIN)
    return xc, z, u, v, inb, d, free


@torch.no_grad()
def sil_iou(sil: Sil, x) -> float:
    """점 스플랫 실루엣 vs 마스크, 뷰별 IoU의 중앙값. 가려진 곳(마스크 밖인데 빈 공간이 아닌 곳)에 놓인 점은 세지 않는다."""
    C, _, H, W = sil.sdf.shape
    _, _, u, v, inb, d, free = _project(sil, x)
    ok = inb & ((d <= 0) | free)
    img = torch.zeros(C, H * W, device=x.device)
    img.scatter_reduce_(1, v.long().clamp(0, H - 1) * W + u.long().clamp(0, W - 1), ok.float(), "amax")
    img = F.max_pool2d(img.view(C, 1, H, W), 5, 1, 2) > 0
    m = sil.sdf < 0
    inter = (img & m).flatten(1).sum(1).float()
    return float((inter / (img | m).flatten(1).sum(1).float().clamp(min=1)).median())


def sil_loss(sil: Sil, x, nrm, rim_tol):
    """빈 공간으로 나간 거리² + 윤곽 정점이 마스크 경계에서 안쪽으로 떨어진 거리² (장면 단위). rim_tol 0이면 뒤 항 생략."""
    xc, z, _, _, inb, d, free = _project(sil, x)
    d = d * z / sil.K[:, None, 0]
    out = (d.clamp(min=0) ** 2 * (inb & free)).sum() / inb.sum().clamp(min=1)
    if rim_tol <= 0:
        return out
    cosv = (torch.einsum("cij,nj->cni", sil.R, nrm) * F.normalize(xc, dim=-1)).sum(-1).abs()
    rim = inb & (cosv < 0.15) & (d < 0) & (d > -rim_tol)
    return out + (d ** 2 * rim).sum() / rim.sum().clamp(min=1)


# ---------------- 변형 그래프 ----------------
class Graph:
    """embedded deformation: 노드마다 회전+이동, 정점은 가까운 노드 4개의 가중 합."""

    def __init__(self, V: np.ndarray, Fc: np.ndarray, L: float, dev, nodes: int = T.GRAPH_NODES):
        self.V, self.Fc, self.L, self.dev = V, Fc, L, dev
        self.vt = _tensor(V, dev)
        G = V[T._fps(self.vt, nodes)]
        self.g, gt = _tensor(G, dev), cKDTree(G)
        dk, ik = gt.query(V, k=5, workers=-1)
        wk = np.maximum(1 - dk[:, :4] / (dk[:, 4:5] + 1e-9), 1e-4) ** 2
        self.wk = _tensor(wk / wk.sum(1, keepdims=True), dev)
        self.ik = torch.as_tensor(ik[:, :4], device=dev)
        self.nb = torch.as_tensor(gt.query(G, k=9)[1][:, 1:], device=dev)
        self.w = torch.zeros(len(G), 3, device=dev, requires_grad=True)
        self.tr = torch.zeros(len(G), 3, device=dev, requires_grad=True)
        rng = np.random.default_rng(0)
        self.sub = rng.choice(len(V), min(len(V), 20000), replace=False)
        self.ft = torch.as_tensor(np.ascontiguousarray(Fc), device=dev, dtype=torch.long)
        self.mesh = trimesh.Trimesh(V.copy(), Fc, process=False)

    def normals(self, x: torch.Tensor) -> torch.Tensor:
        """정점 법선 (면적 가중). 반복마다 CPU에서 구하면 정합 시간의 대부분을 차지한다."""
        a, b, c = (x[self.ft[:, k]] for k in range(3))
        fn = torch.cross(b - a, c - a, dim=1)
        vn = torch.zeros_like(x)
        for k in range(3):
            vn.index_add_(0, self.ft[:, k], fn)
        return F.normalize(vn, dim=1)

    def deform(self):
        Rm = T._rodrigues(self.w)
        x = (Rm[self.ik] @ (self.vt[:, None] - self.g[self.ik])[..., None])[..., 0] + self.g[self.ik] + self.tr[self.ik]
        return (x * self.wk[..., None]).sum(1), Rm

    def vertices(self) -> np.ndarray:
        with torch.no_grad():
            return self.deform()[0].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def energy(self) -> float:
        """ARAP 에너지 (길이² 대비): 템플릿이 얼마나 찌그러져야 했는가."""
        Rm = T._rodrigues(self.w)
        pr = (Rm[:, None] @ (self.g[self.nb] - self.g[:, None])[..., None])[..., 0] + self.g[:, None] + self.tr[:, None]
        return float(((pr - (self.g[self.nb] + self.tr[self.nb])) ** 2).sum(-1).mean()) / self.L ** 2

    def fit(self, sil: Sil, stages, ev: "PointEvidence | None" = None) -> None:
        """stages: 점 근거가 없으면 (강성, 반복), 있으면 (대응 허용 거리, 강성, 반복).

        점 근거가 있으면 윤곽을 마스크 경계로 끌어내는 항은 끈다: hull은 발보다 크므로(오목한 곳·적게 찍힌 방향)
        점과 싸우게 되고, 점이 있는 곳과 없는 곳 사이에 단차가 생긴다. 실루엣은 바깥 한계로만 쓴다."""
        dev, L, sub = self.dev, self.L, self.sub
        subt = torch.as_tensor(sub, device=dev)
        rim_tol = 0.0 if ev is not None else T.RIM_TOL * L
        opt = torch.optim.Adam([self.w, self.tr], lr=0.002 * L)
        for st in stages:
            tol, reg, iters = st if ev is not None else (None, *st)
            for it in range(iters):
                x, Rm = self.deform()
                if it % 10 == 0:
                    with torch.no_grad():
                        vn = self.normals(x)
                    vnt = vn[subt[::4]]
                    if ev is not None:
                        xs, ns = x.detach()[subt].double().cpu().numpy(), vn[subt].double().cpu().numpy()
                        med, conf = ev.targets(xs, ns, tol)
                        k = conf > 0
                        tk = torch.as_tensor(k, device=dev)
                        tgt = _tensor(xs[k] + med[k, None] * ns[k], dev)
                        tn, tw = _tensor(ns[k], dev), _tensor(conf[k], dev)
                data = T.SIL_WEIGHT * sil_loss(sil, x[subt[::4]], vnt, rim_tol)
                if ev is not None and len(tgt):
                    e = ((x[subt[tk]] - tgt) * tn).sum(1)
                    data = data + 2 * (tw * e ** 2).sum() / len(sub)
                pr = (Rm[:, None] @ (self.g[self.nb] - self.g[:, None])[..., None])[..., 0] + self.g[:, None] + self.tr[:, None]
                arap = ((pr - (self.g[self.nb] + self.tr[self.nb])) ** 2).sum(-1).mean()
                opt.zero_grad()
                ((data + reg * arap) / L ** 2).backward()
                opt.step()


# ---------------- MVS 점 거르기 ----------------
@torch.no_grad()
def filter_points(xyz: np.ndarray, nrm: np.ndarray, views: Views, surface: np.ndarray, surface_n: np.ndarray,
                  L: float) -> tuple[np.ndarray, dict]:
    """발 표면으로 볼 점의 마스크와 통계. surface: 실루엣으로 맞춘 템플릿 정점·법선 (안쪽 PT_NEAR, 바깥 PT_OUT 안의 점만 후보)."""
    dev = views.viewmats.device
    dist, j = cKDTree(surface).query(xyz, distance_upper_bound=PT_NEAR * L, workers=-1)
    idx = np.flatnonzero(dist < np.inf)
    idx = idx[((xyz[idx] - surface[j[idx]]) * surface_n[j[idx]]).sum(1) < PT_OUT * L]
    stats = {"points": int(len(xyz)), "near": int(len(idx))}
    keep = np.zeros(len(xyz), bool)
    if len(idx) < MIN_POINTS:
        return keep, {**stats, "kept": 0}
    P_all = _tensor(xyz, dev)
    P, N = P_all[torch.as_tensor(idx, device=dev)], F.normalize(_tensor(nrm[idx], dev), dim=1)
    h, w = views.height, views.width
    masks = F.max_pool2d(views.masks[:, None], 7, 1, 3)[:, 0] > 0.5
    inside, seen = torch.zeros(len(P), device=dev), torch.zeros(len(P), device=dev)
    tol = 0.01 * L
    zw = w // 4 + 1
    for i in range(len(views)):
        Rm, tv = views.viewmats[i, :3, :3], views.viewmats[i, :3, 3]

        def proj(p):
            xc = p @ Rm.T + tv
            uvw = xc @ views.Ks[i].T
            z = uvw[:, 2]
            u, v = (uvw[:, 0] / z).floor().long(), (uvw[:, 1] / z).floor().long()
            return xc, z, u, v, (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        # z-버퍼 (1/4 해상도): 전체 점군(의자·다리 포함) 중 더 가까운 점이 가리면 그 뷰는 이 점을 못 본 것
        _, za, ua, va, oka = proj(P_all)
        zb = torch.full(((h // 4 + 1) * zw,), 1e9, device=dev)
        zb.scatter_reduce_(0, ((va // 4) * zw + ua // 4)[oka], za[oka], "amin")
        xc, z, u, v, ok = proj(P)
        ok &= -((N @ Rm.T) * F.normalize(xc, dim=1)).sum(1) > 0.2
        ok &= torch.where(ok, z <= zb[((v // 4) * zw + u // 4).clamp(0, len(zb) - 1)] + tol, ok)
        seen += ok
        hit = torch.zeros_like(ok)
        hit[ok] = masks[i, v[ok], u[ok]]
        inside += hit
    vote = ((seen >= PT_MIN_SEEN) & (inside >= PT_VOTE * seen)).cpu().numpy()
    k = idx[vote]
    if len(k) >= MIN_POINTS:
        d = cKDTree(xyz[k]).query(xyz[k], k=9, workers=-1)[0][:, -1]
        k = k[d <= 4 * np.median(d)]
    keep[k] = True
    return keep, {**stats, "vote": int(vote.sum()), "kept": int(len(k))}


# ---------------- 점 근거: 정점별 강건 목표 ----------------
class PointEvidence:
    """정점마다 법선 축 주변의 점들을 모아 법선 방향 오프셋의 중앙값을 목표로 삼는다.

    가장 가까운 점 하나를 따르면 MVS 잡음·떠 있는 점 한두 개에도 표면이 끌려가 주름이 생긴다.
    중앙값은 드문 이상점을 무시하고 잡음을 평균해 낸다."""

    def __init__(self, P: np.ndarray, PN: np.ndarray, L: float):
        self.P, self.PN, self.L, self.tree = P, PN, L, cKDTree(P)

    def targets(self, X: np.ndarray, N: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
        """(법선 방향 오프셋 [n], 신뢰 0~1 [n]). 근거 없는 정점은 신뢰 0."""
        L = self.L
        d, idx = self.tree.query(X, k=PT_K, distance_upper_bound=float(np.hypot(tol, PT_RADIUS)) * L, workers=-1)
        ok = d < np.inf
        j = np.where(ok, idx, 0)
        off = ((self.P[j] - X[:, None]) * N[:, None]).sum(-1)
        lat2 = np.clip(d ** 2 - off ** 2, 0, None, where=ok, out=np.zeros_like(d))
        ok &= (np.abs(off) < tol * L) & (lat2 < (PT_RADIUS * L) ** 2) & ((self.PN[j] * N[:, None]).sum(-1) > 0.4)
        cnt = ok.sum(1)
        o = np.where(ok, off, np.nan)
        has = cnt >= PT_MIN_SUPPORT
        med, mad = np.zeros(len(X)), np.zeros(len(X))
        med[has] = np.nanmedian(o[has], axis=1)
        mad[has] = np.nanmedian(np.abs(o[has] - med[has, None]), axis=1)
        conf = has * np.clip(cnt / (PT_K / 2), 0, 1) * np.exp(-(mad / (PT_SPREAD * L)) ** 2)
        return med, conf


def snap(mesh: trimesh.Trimesh, ev: PointEvidence) -> np.ndarray:
    """정점을 점 근거로 법선 방향 이동. 오프셋 장을 라플라시안으로 정칙화해 근거 없는 곳은 매끈하게 이어진다.
    반환: 마지막 단계의 정점 신뢰."""
    V = np.asarray(mesh.vertices).copy()
    n = len(V)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    lap = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    O, conf = np.zeros_like(V), np.zeros(n)
    for tol, lam in SNAP_STAGES:
        X = V + O
        mesh.vertices = X
        N = np.asarray(mesh.vertex_normals)
        med, conf = ev.targets(X, N, tol)
        tgt = O + med[:, None] * N
        W = sp.diags(conf * lam)
        lu = splu((lap + W + 1e-8 * sp.eye(n)).tocsc())
        O = np.stack([lu.solve(W @ tgt[:, k]) for k in range(3)], 1)
    mesh.vertices = V + O
    return conf


# ---------------- 발목 절단 ----------------
def cut_ankle(V: np.ndarray, Fc: np.ndarray, seed: np.ndarray, z_cut: float) -> tuple[np.ndarray, np.ndarray]:
    """발 기준 좌표(z 위)에서 z_cut 위쪽의 다리 부분을 평면으로 눌러 평평한 마개로 만든다 (연결 관계 유지).
    seed: 템플릿 끝단 정점 (이것과 이어진 z > z_cut 영역만 누른다). 반환: 정점, 마개 정점 마스크.

    발바닥과 평행하게 자른다: 다리 축에 수직으로 자르면 발목이 펴진 자세에서 뒤꿈치가 잘려 나간다."""
    from scipy.sparse.csgraph import connected_components

    up = V[:, 2] > z_cut
    e = trimesh.Trimesh(V, Fc, process=False).edges_unique
    k = up[e[:, 0]] & up[e[:, 1]]
    n = len(V)
    lab = connected_components(sp.coo_matrix((np.ones(k.sum()), (e[k, 0], e[k, 1])), shape=(n, n)), directed=False)[1]
    above = up & np.isin(lab, np.unique(lab[seed & up]))
    if not above.any():
        return V, above
    q = V.copy()
    q[:, 2] -= z_cut
    q = _flatten_above(q, e, above)
    q[:, 2] += z_cut
    return q, above


def _flatten_above(V: np.ndarray, e: np.ndarray, above: np.ndarray) -> np.ndarray:
    """above 정점을 z = 0 평면의 원판으로: 테두리는 변이 평면과 만나는 점, 안쪽은 조화 사상."""
    V = V.copy()
    zc = 0.0
    n = len(V)
    a, b = e[:, 0], e[:, 1]
    cross = above[a] != above[b]
    up, dn = np.where(above[a[cross]], a[cross], b[cross]), np.where(above[a[cross]], b[cross], a[cross])
    t = np.clip((zc - V[up, 2]) / np.minimum(V[dn, 2] - V[up, 2], -1e-12), 0, 1)
    hit = V[up] + t[:, None] * (V[dn] - V[up])
    rim = np.zeros(n, bool)
    rim[up] = True
    acc, cnt = np.zeros((n, 3)), np.zeros(n)
    np.add.at(acc, up, hit)
    np.add.at(cnt, up, 1)
    V[rim] = acc[rim] / cnt[rim, None]
    inner = above & ~rim
    if inner.any():   # 테두리 고정, 안쪽은 조화 사상 (평면 원판)
        A = sp.coo_matrix((np.ones(len(e)), (a, b)), shape=(n, n))
        A = (A + A.T).tocsr()
        lap = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        ii = np.flatnonzero(inner)
        lu = splu(lap[ii][:, ii].tocsc() + 1e-9 * sp.eye(len(ii), format="csc"))
        rhs = -lap[ii][:, np.flatnonzero(rim)] @ V[rim, :2]
        V[ii, 0], V[ii, 1] = lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])
    V[above, 2] = zc
    return V


# ---------------- 전체 ----------------
@dataclass
class Pose:
    s: float
    R: np.ndarray
    t: np.ndarray
    mirror: int

    def to_foot(self, x: np.ndarray) -> np.ndarray:
        """세계 좌표 → 발 기준 좌표 (발끝 +x, 위 +z). 축척은 세계 단위 유지, 원점은 따로 맞춘다."""
        return (x - self.t) @ self.R * np.array([-1.0, self.mirror, -self.mirror])

    def to_world(self, q: np.ndarray) -> np.ndarray:
        return (q * np.array([-1.0, self.mirror, -self.mirror])) @ self.R.T + self.t

    def place(self, x: np.ndarray) -> np.ndarray:
        """템플릿 좌표 → 세계 좌표: s R (x * [1, 1, mirror]) + t"""
        return self.s * (x * np.array([1.0, 1.0, self.mirror])) @ self.R.T + self.t

    @property
    def toe(self) -> np.ndarray:
        return self.R @ np.array([-1.0, 0.0, 0.0])

    @property
    def sole(self) -> np.ndarray:
        return self.R @ np.array([0.0, 0.0, float(self.mirror)])


@torch.no_grad()
def _mirrored(pose: Pose, yc: float, tip: np.ndarray, length: float, icp: tuple) -> Pose:
    """같은 자세의 반대쪽 발 가설: 템플릿을 제 안쪽-바깥쪽 평면(y = yc)에 반사해 놓고 발 근처 hull에 ICP로 다듬는다."""
    A, AN, wa, P, PN, len0 = icp
    dev = A.device
    S = np.array([1.0, 1.0, pose.mirror])
    R = pose.R @ np.diag([1.0, -1.0, -1.0])       # y 반사 = z 반사 뒤 x축 둘레 180° 회전
    t = pose.t + pose.s * pose.R @ (S * np.array([0.0, 2 * yc, 0.0]))
    Sm = torch.tensor([[[1.0, 1.0, -pose.mirror]]], device=dev)
    k = (P - _tensor(pose.place(tip[None])[0], dev)).norm(dim=1) < FOOT_BALL * pose.s * length   # 다리 쪽으로 끌려가지 않게
    if k.sum() < 500:
        k = slice(None)
    _, s, R, t = T._icp(A[None] * Sm, AN[None] * Sm, wa, P[k], PN[k], _tensor([pose.s], dev), _tensor(R[None], dev),
                        _tensor(t[None], dev), len0, 20)
    return Pose(float(s[0]), R[0].double().cpu().numpy(), t[0].double().cpu().numpy(), -pose.mirror)


@torch.no_grad()
def _toe_candidates(tp, tn, foot, P, PN, E, Tp, tip, dev) -> list[tuple]:
    """발끝 Tp를 기준으로 한 강체 후보 [(s, R, t, mirror)], 발 길이 후보마다 하나.

    발 길이를 L로 가정하면 발은 Tp에서 FOOT_BALL x L 안쪽에 있다. 그 안쪽 hull만 대상으로 삼아 발끝을 Tp에 두고 맞춘다.
    L이 맞으면 대상이 발 + 발목이라 템플릿과 같은 모양이고, 다리가 길게 붙은 hull이나 발목을 편 자세에서도 발을 놓치지 않는다."""
    tc, tax, _ = T._pca(tp)
    len0 = float(np.ptp(tp @ tax[0]))
    dT = np.linalg.norm(P - Tp, axis=1)
    A, AN = _tensor(tp, dev), _tensor(tn, dev)
    wa, ones = _tensor(foot.astype(np.float32) * 0.9 + 0.1, dev), torch.ones(len(tp), device=dev)
    out = []
    for frac in TOE_SCALES:
        L = frac * float(np.linalg.norm(Tp - E))
        k = dT < FOOT_BALL * L
        if k.sum() < 500:
            continue
        pc, pax, _ = T._pca(P[k])
        init = []
        for mirror in (1, -1):
            S = np.array([1.0, 1.0, mirror])
            for m in T._axis_rotations():
                R0 = pax.T @ m @ tax
                if -R0[:, 0] @ (Tp - pc) > 0:      # 템플릿의 발끝(-x)이 Tp를 향하는 방향만
                    init.append((mirror, L / len0, R0, Tp - L / len0 * R0 @ (tip * S)))
        mir = _tensor([c[0] for c in init], dev)
        s, R, t = (_tensor(np.array([c[j] for c in init]), dev) for j in (1, 2, 3))
        Sm = torch.ones(len(init), 1, 3, device=dev)
        Sm[:, 0, 2] = mir
        Pt, PNt = _tensor(P[k], dev), _tensor(PN[k], dev)
        sc, s, R, t = T._icp(A[None, :1500] * Sm, AN[None, :1500] * Sm, ones[:1500], Pt[:3000], PNt[:3000], s, R, t, len0, 12)
        o = sc.argsort(descending=True)[:4]
        sc, s, R, t = T._icp(A[None, :3000] * Sm[o], AN[None, :3000] * Sm[o], wa[:3000], Pt[:6000], PNt[:6000], s[o], R[o], t[o], len0, 20)
        i = int(sc.argmax())
        out.append((float(s[i]), R[i].double().cpu().numpy(), t[i].double().cpu().numpy(), int(mir[o][i])))
    return out


def _pose_score(pose: Pose, tp, tn, foot, tip, length: float, hp, hn, htree: cKDTree) -> float:
    """강체 자세의 점수 = 템플릿 발 부분 중 hull 표면에 놓인 비율 x 발 근처 hull 중 템플릿이 설명하는 비율.

    '발 근처'는 그 자세의 발끝에서 FOOT_BALL x 발 길이 안쪽이다. hull 전체를 분모로 두면 다리가 길게 붙은 hull일수록
    옳은 자세의 점수가 깎여, 다리까지 덮으려고 어긋나게 놓인 자세가 이긴다."""
    L = pose.s * length
    x, xn = pose.place(tp), (tn * np.array([1.0, 1.0, pose.mirror])) @ pose.R.T
    d1, i1 = htree.query(x, workers=-1)
    f1 = ((d1 < T.NEAR * L) & ((xn * hn[i1]).sum(1) > 0.3))[foot].mean()
    k = np.linalg.norm(hp - pose.place(tip[None])[0], axis=1) < FOOT_BALL * L
    if k.sum() < 100:
        return 0.0
    d2, i2 = cKDTree(x).query(hp[k], workers=-1)
    return float(f1 * ((d2 < T.NEAR * L) & ((xn[i2] * hn[k]).sum(1) > 0.3)).mean())


def foot_frame(tpl: Template, V: np.ndarray, mirror: int) -> Pose:
    """변형이 끝난 메쉬의 발 기준 자세: 템플릿의 발 부분을 같은 정점끼리 강체+축척으로 다시 맞춘다 (Umeyama).

    처음의 강체 자세는 부푼 hull에 맞춘 것이라 변형 뒤의 발과 수십 도까지 어긋날 수 있고,
    그 자세로 발바닥 방향을 정하면 절단면이 발목이 아니라 발등·뒤꿈치를 비스듬히 자른다."""
    k = tpl.h > FRAME_PART
    a, b = tpl.v[k] * np.array([1.0, 1.0, mirror]), V[k]
    ma, mb = a.mean(0), b.mean(0)
    U, sv, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ np.diag(d) @ U.T
    s = float((sv * d).sum() / ((a - ma) ** 2).sum())
    return Pose(s, R, mb - s * R @ ma, mirror)


class FootFit:
    """단계별로 나눠 부른다: prepare(뷰) → [MVS 대기] → add_points(점) → finish()."""

    def __init__(self, views: Views, center, radius: float, tpl: Template | None = None):
        self.views, self.dev = views, views.viewmats.device
        self.center, self.radius = np.asarray(center, float), float(radius)
        self.tpl = tpl or load_template()
        self.info: dict = {}
        self.lap: dict = {}
        self.pred: NM.Prediction | None = None
        self.P = self.PN = None

    def _tick(self, name, t):
        torch.cuda.synchronize()
        self.lap[name] = round(time.time() - t, 2)

    def prepare(self, pred: NM.Prediction | None) -> bool:
        """hull → 강체 → 실루엣 그래프. 발로 보이지 않으면 False."""
        views, dev, tpl = self.views, self.dev, self.tpl
        t = time.time()
        self.hull = hull = hull_mod.carve(views, self.center, self.radius, HULL_RES, HULL_RATIO, HULL_MIN_VIEWS,
                                          seen_ratio=HULL_SEEN)
        keep = hull_mod.mask_recall(views, hull) >= MIN_RECALL
        hp, hn = (a.astype(np.float64) for a in hull_mod.surface_samples(hull, 12000))
        self._tick("hull", t)
        t = time.time()
        far = None
        self.pred, self.ends = pred, None
        if pred is not None:
            # 학습 깊이는 뷰가 많으면 일부 뷰에만 있다 (normals.MAX_VIEWS) → 가림을 구분할 수 있는 뷰만 실루엣에 쓴다
            at = [views.names.index(n) for n in pred.views.names]
            f, ok = view_far_depth(pred, mesh_depths(hull.mesh, pred.views))
            trusted = np.zeros(len(views), bool)
            trusted[at] = ok.cpu().numpy()
            self.info["free_views"] = int(trusted.sum())
            if (keep & trusted).sum() >= MIN_FREE_VIEWS:
                far = torch.zeros(len(views), *f.shape[1:], device=dev)
                far[torch.as_tensor(at, device=dev)] = f
                keep &= trusted
                self.ends = open_end(hp, hn, pred.views, f, ok)
            else:
                log.warning("학습 깊이를 믿을 수 있는 뷰가 %d장뿐 → 가림 구분 없이 실루엣 사용", int((keep & trusted).sum()))
        if keep.sum() < HULL_MIN_VIEWS:
            self.info["reason"] = "hull이 마스크와 맞는 뷰가 없음"
            return False
        self.sil = sil = make_sil(views, keep, far)
        self._tick("free", t)

        t = time.time()
        base = trimesh.Trimesh(tpl.v, tpl.f, process=False)
        tp, fi = trimesh.sample.sample_surface(base, 6000, seed=1)
        tp, tn = np.asarray(tp), np.asarray(base.face_normals[fi])
        foot = tpl.h[tpl.f[fi]].mean(1) > T.FOOT_PART
        dense = np.asarray(trimesh.sample.sample_surface(base, 60000, seed=2)[0])
        tip = tpl.v[tpl.v[:, 0].argmin()]            # 템플릿의 발끝 (-x 끝)
        htree = cKDTree(hp)

        def iou_of(pose: Pose) -> float:
            return sil_iou(sil, _tensor(pose.place(dense), dev))

        def score_of(pose: Pose) -> float:
            return _pose_score(pose, tp, tn, foot, tip, tpl.length, hp, hn, htree)

        # 후보: hull 전체에 맞춘 것 + (다리 쪽 끝과 발끝을 찾았으면) 발끝 기준으로 맞춘 것. 순위 = 실루엣 IoU + 점수/2
        cands = [(Pose(s, R, tr, mirror), "hull") for _, s, R, tr, mirror in T._rigid_candidates(tp, tn, foot, hp, hn, dev, top=8)]
        if self.ends is not None:
            cands += [(Pose(*c), "toe") for c in _toe_candidates(tp, tn, foot, hp, hn, *self.ends, tip, dev)]
        cands = sorted(((iou_of(p) + 0.5 * score_of(p), p, src) for p, src in cands), key=lambda c: -c[0])
        if self.ends is not None:
            # 발끝이 어긋난 후보는 버린다. 단, 찾은 발끝이 틀렸을 수 있다 (발바닥을 바닥에 대고 찍으면 발바닥 바깥이 빈 공간으로
            # 확인되지 않아 발바닥이 '열린 끝'이 된다) → 조건을 지킨 최선이 조건 없는 최선보다 뚜렷이 나쁘면 조건을 버린다
            near = [c for c in cands if np.linalg.norm(c[1].place(tip[None])[0] - self.ends[1]) < TIP_TOL * c[1].s * tpl.length]
            self.info["toe_gap"] = round(near[0][0] - cands[0][0], 3) if near else None
            if near and near[0][0] >= cands[0][0] - TOE_TRUST:
                cands = near
            else:
                log.warning("찾은 발끝에 맞는 강체 후보가 없거나 뚜렷이 나쁨 → 발끝 조건 없이 진행")
                self.ends = None
        # 자세가 서로 다른 후보 N_POSES개 (좌우 반전만 다른 것은 같은 자세)
        poses = []
        for _, p, src in cands:
            if all(p.toe @ q.toe < SAME_POSE or p.sole @ q.sole < SAME_POSE for q, _ in poses):
                poses.append((p, src))
            if len(poses) == N_POSES:
                break
        self._tick("rigid", t)

        # 후보마다 왼발·오른발 가설을 모두 실루엣에 맞춰 본다. hull에 대한 강체 점수만으로는 좌우와 길이축 둘레 회전을 못 가린다
        # (hull이 부풀어 있어 두 가설의 점수 차가 실행마다 뒤집힌다). 틀린 가설은 실루엣에 맞추려면 템플릿을 더 찌그러뜨려야 하고
        # (ARAP 에너지), 표면 방향이 학습 법선과 더 어긋난다. 두 근거는 종류가 달라 함께 쓴다.
        # 단, 실루엣 안에 작게 들어앉은 가설은 덜 찌그러지고도 실루엣을 덜 설명한다 → IoU가 비슷한 가설끼리만 비교한다
        t = time.time()
        yc = float(np.median(tpl.v[tpl.h > FRAME_PART][:, 1]))
        icp = (_tensor(tp[:3000], dev), _tensor(tn[:3000], dev), _tensor(foot[:3000] * 0.9 + 0.1, dev), _tensor(hp[:6000], dev),
               _tensor(hn[:6000], dev), float(np.ptp(tp @ T._pca(tp)[1][0])))
        sub = None if pred is None else NM.subset(pred, GAP_VIEWS)
        hyps = []
        for p, src in poses:
            for pose in (p, _mirrored(p, yc, tip, tpl.length, icp)):
                Fc = tpl.f if pose.mirror > 0 else np.ascontiguousarray(tpl.f[:, ::-1])   # 반전하면 면 방향이 뒤집힌다
                g = Graph(pose.place(tpl.v), Fc, pose.s * tpl.length, dev)
                g.fit(sil, STAGES_SIL[:1])
                pose = foot_frame(tpl, g.vertices(), pose.mirror)   # 처음 자세는 hull에 맞춘 것 → 실루엣에 맞춘 뒤 다시 잡는다
                V = pose.place(tpl.v)
                gap = None if sub is None else NM.gap(trimesh.Trimesh(V, Fc, process=False), sub, pose.s * tpl.length)
                g = Graph(V, Fc, pose.s * tpl.length, dev)
                g.fit(sil, STAGES_SIL)
                hyps.append({"score": score_of(pose), "pose": pose, "graph": g, "arap": g.energy(), "gap": gap, "init": src,
                             "rigid_iou": iou_of(pose), "iou": sil_iou(sil, _tensor(g.vertices(), dev)), "cost": None})
        use_gap = all(h["gap"] is not None for h in hyps)
        top = max(h["iou"] for h in hyps)
        fair = [h for h in hyps if h["iou"] >= top - IOU_SLACK]
        a0, g0 = min(h["arap"] for h in fair), (min(h["gap"] for h in fair) if use_gap else 1.0)
        for h in fair:
            h["cost"] = h["arap"] / a0 + (h["gap"] / g0 if use_gap else 0.0)
        best = min(fair, key=lambda h: h["cost"])
        other = [h["cost"] for h in fair if h["pose"].mirror != best["pose"].mirror]
        self.pose = pose = best["pose"]
        self.graph = best["graph"]
        self.L = pose.s * tpl.length
        self.Fc = self.graph.Fc
        self.uv = tpl.uv if pose.mirror > 0 else np.ascontiguousarray(tpl.uv[:, ::-1])
        self.info.update(rigid_score=round(best["score"], 3), rigid_iou=round(best["rigid_iou"], 3), mirror=pose.mirror,
                         side="left" if pose.mirror > 0 else "right",   # 템플릿은 왼발이다
                         side_margin=round(min(other) / best["cost"], 3) if other else None, sil_views=len(sil.R),
                         init=best["init"], toe_found=self.ends is not None,
                         hypotheses=[{"mirror": h["pose"].mirror, "init": h["init"], "score": round(h["score"], 3),
                                      "iou": round(h["iou"], 3), "arap": round(h["arap"] * 1e5, 2),
                                      "gap_deg": None if h["gap"] is None else round(h["gap"], 1),
                                      "cost": None if h["cost"] is None else round(h["cost"], 3)} for h in hyps])
        self._tick("graph_sil", t)
        if best["score"] < T.MIN_SCORE:
            self.info["reason"] = "hull이 발 모양이 아님"
            return False
        return True

    def add_points(self, xyz: np.ndarray, nrm: np.ndarray) -> None:
        t = time.time()
        sv = self.graph.vertices()
        self.graph.mesh.vertices = sv
        keep, st = filter_points(xyz, nrm, self.views, sv, np.asarray(self.graph.mesh.vertex_normals), self.L)
        self.info["points"] = st
        if st["kept"] >= MIN_POINTS:
            self.P = xyz[keep].astype(np.float64)
            pn = nrm[keep].astype(np.float64)
            self.PN = pn / (np.linalg.norm(pn, axis=1, keepdims=True) + 1e-12)
        self._tick("points", t)

    def finish(self) -> trimesh.Trimesh:
        """발 기준 좌표의 닫힌 메쉬. self.cap = 마개 정점 마스크, self.world = 세계 좌표 정점."""
        t = time.time()
        ev = PointEvidence(self.P, self.PN, self.L) if self.P is not None else None
        if ev is not None:
            self.graph.fit(self.sil, STAGES_PTS, ev)
        self._tick("graph_pts", t)
        t = time.time()
        m = trimesh.Trimesh(self.graph.vertices(), self.Fc, process=False)
        conf = snap(m, ev) if ev is not None else np.zeros(len(m.vertices))
        trimesh.smoothing.filter_taubin(m, iterations=T.FINISH_SMOOTH)
        self.info["evidence"] = round(float((conf > 0.3).mean()), 3)
        self._tick("snap", t)
        if self.pred is not None:
            t = time.time()
            m, ninfo = NM.refine(m, self.pred)
            self.info["normals"] = ninfo
            self._tick("normal_refine", t)
        self.info["iou"] = round(sil_iou(self.sil, _tensor(np.asarray(trimesh.sample.sample_surface(m, 60000, seed=2)[0]), self.dev)), 3)
        t = time.time()
        self.uncut = np.asarray(m.vertices).copy()
        rigid = self.pose
        self.pose = foot_frame(self.tpl, self.uncut, rigid.mirror)
        self.L = self.pose.s * self.tpl.length
        self.info["frame_shift_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(rigid.R.T @ self.pose.R) - 1) / 2, -1, 1)))), 1)
        q = self.pose.to_foot(self.uncut)
        if self.ends is not None:   # 결과의 발끝이 hull에서 찾은 발끝과 얼마나 떨어졌나 (발 길이 대비). 0.25를 넘으면 정합이 어긋난 것
            self.info["toe_err"] = round(float(np.linalg.norm(self.uncut[q[:, 0].argmax()] - self.ends[1]) / self.L), 3)
        q, self.cap = cut_ankle(q, self.Fc, self.tpl.h < 0.02, q[:, 2].min() + CUT_Z * self.L)
        self.world = self.pose.to_world(q)
        # 원점: 발바닥 z = 0, x·y 중심
        lo, hi = q.min(0), q.max(0)
        self.origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        out = trimesh.Trimesh(q - self.origin, self.Fc, process=False)
        self._tick("cut", t)
        self.info.update(faces=int(len(out.faces)), watertight=bool(out.is_watertight), sec=self.lap)
        return out
