"""학습 법선 결합: 메쉬의 굴곡을 학습 모델이 본 표면 방향에 맞춘다.

MVS는 무늬 없는 피부에서 깊이를 틀리고(10~30 mm 크기의 주름·혹), 템플릿 정합은 그 요철을 그대로 따라간다.
같은 깊이 근거만으로는 틀린 요철과 진짜 굴곡을 구분할 수 없으므로 종류가 다른 근거를 쓴다.
포즈를 알려 준 Depth Anything 3의 뷰별 깊이는 절대 위치가 수 mm 어긋나 형상으로는 못 쓰지만,
국소적으로 매끈하고 발가락 같은 굴곡을 담고 있다. 여기서 법선만 뽑아 여러 뷰에서 평균한 뒤

    min Σ|x - p|² + λ Σ_변 [ w (n·(x_i - x_j))² + (1 - w) |(x_i - x_j) - (x0_i - x0_j)|² ]

를 풀어, 위치(큰 형태)는 입력 메쉬가 정하고 기울기(굴곡)는 법선이 정하게 한다.
w는 법선 근거의 신뢰도이고, 근거가 없는 변은 지금 모양을 유지한다.

torch CUDA와 depth_anything_3 패키지가 필요하므로 2DGS 워커 안에서 호출된다 (gs/__main__.py).
패키지의 api 모듈은 moviepy·evo 등 추론과 무관한 의존성을 끌어오므로 네트워크만 직접 만든다.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from .gs.mesh import mesh_depths
from .gs.scene import Views

log = logging.getLogger(__name__)

DEFAULT_MODEL = "depth-anything/DA3-BASE"  # 가중치 Apache-2.0 (LARGE·GIANT는 비상업 라이선스)
PROCESS_RES, PATCH = 504, 14              # 모델 입력 긴 변, ViT 패치 크기
MAX_VIEWS = 96                            # 한 번에 넣는 뷰 수 상한 (뷰 간 어텐션이라 VRAM이 뷰 수에 비례, 85장에 5.5 GB)
EDGE_GRAD = 0.03                          # 이웃 픽셀 깊이 차 / 깊이가 이보다 크면 가림 경계 → 그 픽셀 법선은 버림
MIN_VIEWS = 3                             # 정점을 본 뷰가 이보다 적으면 법선 근거 없음
OUTLIER_DEG, SPREAD_DEG = 35.0, 20.0      # 융합 법선에서 이만큼 벗어난 표본 제외, 뷰 간 흩어짐에 따른 신뢰도 감쇠 각
VIS_TOL = 0.01                            # 가시성: 정점 깊이와 렌더 깊이의 허용 차 (메쉬 길이 대비)
WEIGHT = 30.0                             # λ. 30이면 파장 ~70 mm 아래 굴곡을 법선이 정한다 (100 이상은 이동량만 늘고 이득 없음)
ITERS, CG_ITERS = 2, 500                  # 보정된 위치에서 다시 표본하는 횟수, 켤레기울기 반복 상한
MAX_MOVE = 0.005                          # 정점 이동 중앙값이 메쉬 길이의 이 비율을 넘으면 법선을 믿지 않고 버림 (정상 0.001)


@dataclass
class Prediction:
    views: Views            # 법선을 예측한 뷰 (입력 뷰 또는 그 부분집합)
    normals: torch.Tensor   # [c, 3, h, w] 월드 좌표, 카메라 쪽을 향함
    conf: torch.Tensor      # [c, h, w] 0/1
    depth: torch.Tensor     # [c, h, w] 모델 깊이 (축척이 뷰마다 다를 수 있으므로 쓰는 쪽에서 뷰별로 맞춘다)
    sec: float


def _load_model(model_id: str, device) -> torch.nn.Module:
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    name = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text(encoding="utf-8"))["model_name"]
    net = create_object(load_config(MODEL_REGISTRY[name]))
    state = load_file(hf_hub_download(model_id, "model.safetensors"))
    bad = net.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=False)
    missing = [k for k in bad.missing_keys if "output_conv2_aux" not in k]  # 보조(광선) 출력 층은 배포 가중치에 없다
    if missing or bad.unexpected_keys:
        raise RuntimeError(f"가중치가 모델과 맞지 않습니다: 없음 {missing[:3]}, 남음 {bad.unexpected_keys[:3]}")
    return net.to(device).eval()


def _input_size(H: int, W: int) -> tuple[int, int]:
    """긴 변을 PROCESS_RES로 줄인 뒤 각 변을 가장 가까운 PATCH 배수로 (모델 전처리와 같은 규칙)."""
    sc = PROCESS_RES / max(H, W)

    def snap(x: int) -> int:
        down = x // PATCH * PATCH
        return max(PATCH, down + PATCH if down + PATCH - x <= x - down else down)
    return snap(round(H * sc)), snap(round(W * sc))


@torch.no_grad()
def predict(views: Views, model_id: str = DEFAULT_MODEL) -> Prediction:
    """뷰별 깊이를 한 번에 추론해 법선으로 바꾼다. 메쉬가 필요 없으므로 MVS를 기다리는 동안 미리 돌릴 수 있다."""
    t0 = time.time()
    dev = views.images.device
    stride = -(-len(views) // MAX_VIEWS)
    if stride > 1:
        k = torch.arange(0, len(views), stride, device=dev)
        views = Views([views.names[i] for i in k.tolist()], views.images[k], views.masks[k], views.Ks[k],
                      views.viewmats[k], views.width, views.height)
    C, H, W = len(views), views.height, views.width
    h, w = _input_size(H, W)
    img = F.interpolate(views.images.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", antialias=True,
                        align_corners=False)
    img = (img - img.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / img.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    K = views.Ks.clone().float()
    K[:, 0] *= w / W
    K[:, 1] *= h / H
    # 포즈 조건: 첫 카메라 기준, 카메라 중심 거리의 중앙값이 1이 되게 (모델이 학습된 정규화)
    ext = views.viewmats.float() @ torch.linalg.inv(views.viewmats[:1].float())
    ext[:, :3, 3] /= torch.linalg.inv(ext)[:, :3, 3].norm(dim=-1).median().clamp(min=0.1)
    net = _load_model(model_id, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
        d = net(img[None], ext[None], K[None], [], False, False, "saddle_balanced")["depth"]
    d = d.float().reshape(C, h, w)
    del net
    torch.cuda.empty_cache()

    # 깊이 → 카메라 좌표 점 → 법선 (깊이의 축척이 뷰마다 달라도 법선은 같다)
    ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                            torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    P = torch.stack([(xs - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * d,
                     (ys - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * d, d], 1)
    k1 = P.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
    P = F.conv2d(F.pad(P.view(C * 3, 1, h, w), (2, 2, 2, 2), mode="replicate"),
                 (k1[:, None] * k1[None])[None, None]).view(C, 3, h, w)
    dx = P[:, :, 1:-1, 2:] - P[:, :, 1:-1, :-2]
    dy = P[:, :, 2:, 1:-1] - P[:, :, :-2, 1:-1]
    n = F.pad(F.normalize(-torch.cross(dx, dy, dim=1), dim=1), (1, 1, 1, 1), mode="replicate")
    grad = F.pad((dx[:, 2].abs() + dy[:, 2].abs()) / d[:, 1:-1, 1:-1].clamp(min=1e-6), (1, 1, 1, 1), value=1.0)
    inside = F.avg_pool2d(F.interpolate(views.masks[:, None].float(), size=(h, w), mode="area"), 5, 1, 2)[:, 0] > 0.999
    conf = ((grad < EDGE_GRAD) & inside & (d > 0)).float()
    normals = torch.einsum("cij,cjhw->cihw", views.viewmats[:, :3, :3].float().transpose(1, 2), n)
    return Prediction(views, normals, conf, d, round(time.time() - t0, 1))


def _angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos((a * b).sum(1).clamp(-1, 1)))


def subset(pred: Prediction, n: int) -> Prediction:
    """뷰를 고르게 n장으로 추린 예측 (여러 가설을 빠르게 비교할 때)."""
    if len(pred.views) <= n:
        return pred
    v = pred.views
    k = torch.linspace(0, len(v) - 1, n, device=pred.normals.device).round().long()
    views = Views([v.names[i] for i in k.tolist()], v.images[k], v.masks[k], v.Ks[k], v.viewmats[k], v.width, v.height)
    return Prediction(views, pred.normals[k], pred.conf[k], pred.depth[k], pred.sec)


@torch.no_grad()
def gap(mesh: trimesh.Trimesh, pred: Prediction, length: float) -> float | None:
    """메쉬 법선과 융합한 학습 법선의 평균 각도 차(도). 법선 근거가 없으면 None.
    자세·좌우 가설을 비교하는 데 쓴다: 겉모양(실루엣)이 같아도 틀린 가설은 표면 방향이 어긋난다."""
    e = torch.tensor(np.asarray(mesh.edges_unique), device=pred.normals.device)
    _, vn, nf, conf, _ = _fuse(mesh, pred, length, e[:, 0], e[:, 1])
    k = conf > 0.3
    return float(_angle(nf, vn)[k].mean()) if k.any() else None


@torch.no_grad()
def _fuse(mesh: trimesh.Trimesh, pred: Prediction, L: float, i: torch.Tensor, j: torch.Tensor):
    """정점별 (위치, 메쉬 법선, 융합 법선, 신뢰도 0~1, 뷰 간 흩어짐(도))."""
    views = pred.views
    dev = pred.normals.device
    H, W = views.height, views.width
    v = torch.tensor(np.asarray(mesh.vertices), device=dev, dtype=torch.float32)
    vn = torch.tensor(np.asarray(mesh.vertex_normals), device=dev, dtype=torch.float32)
    rendered = mesh_depths(mesh, views)
    R, T = views.viewmats[:, :3, :3].float(), views.viewmats[:, :3, 3].float()
    cam = -torch.einsum("cji,cj->ci", R, T)
    acc, wsum, cnt, samples = torch.zeros_like(v), v.new_zeros(len(v)), v.new_zeros(len(v)), []
    for c in range(len(views)):
        xc = v @ R[c].T + T[c]
        z = xc[:, 2].clamp(min=1e-6)
        uvw = xc @ views.Ks[c].float().T
        u, vv = uvw[:, 0] / z, uvw[:, 1] / z
        grid = torch.stack([(u + 0.5) / W * 2 - 1, (vv + 0.5) / H * 2 - 1], -1)[None, :, None]
        zr = F.grid_sample(rendered[c][None, None], grid, mode="nearest", align_corners=False)[0, 0, :, 0]
        cosv = (F.normalize(cam[c][None] - v, dim=1) * vn).sum(1)
        vis = ((zr > 0) & ((z - zr).abs() < VIS_TOL * L) & (cosv > 0.3)
               & (u > 2) & (u < W - 3) & (vv > 2) & (vv < H - 3))
        ns = F.normalize(F.grid_sample(pred.normals[c][None], grid, mode="bilinear", align_corners=False)[0, :, :, 0].T, dim=1)
        cf = F.grid_sample(pred.conf[c][None, None], grid, mode="bilinear", align_corners=False)[0, 0, :, 0]
        wgt = vis.float() * (cf > 0.99).float() * cosv.clamp(min=0) ** 2   # 정면에서 본 뷰를 더 믿는다
        acc += wgt[:, None] * ns
        wsum += wgt
        cnt += (wgt > 0).float()
        samples.append((wgt, ns))
    nf = F.normalize(acc, dim=1)
    acc2, w2, spread = torch.zeros_like(v), v.new_zeros(len(v)), v.new_zeros(len(v))
    for wgt, ns in samples:                      # 융합 법선에서 크게 벗어난 표본을 빼고 다시 평균
        a = _angle(ns, nf)
        k = wgt * (a < OUTLIER_DEG).float()
        acc2 += k[:, None] * ns
        w2 += k
        spread += k * a
    nf = F.normalize(acc2, dim=1)
    spread = spread / w2.clamp(min=1e-9)
    conf = (cnt >= MIN_VIEWS).float() * torch.exp(-(spread / SPREAD_DEG) ** 2) * (w2 / wsum.clamp(min=1e-9))
    for _ in range(2):                           # 근거가 끊기는 경계에서 가중이 급변하면 찢긴 자국이 생긴다 → 이웃 최솟값 쪽으로 완화
        mn = conf.clone()
        mn.scatter_reduce_(0, i, conf[j], "amin")
        mn.scatter_reduce_(0, j, conf[i], "amin")
        conf = 0.5 * conf + 0.5 * mn
    return v, vn, nf, conf, spread


@torch.no_grad()
def _solve(p0, x0, nf, conf, i, j, lam) -> torch.Tensor:
    """위 최소제곱을 켤레기울기로 푼다 (행렬 없이 변 단위 연산)."""
    ne = F.normalize(nf[i] + nf[j], dim=1)
    w = (torch.minimum(conf[i], conf[j]) * ((nf[i] * nf[j]).sum(1) > 0.5).float())[:, None]

    def A(x):
        d = x[i] - x[j]
        g = lam * (w * (d * ne).sum(1, keepdim=True) * ne + (1 - w) * d)
        y = x.clone()
        y.index_add_(0, i, g)
        y.index_add_(0, j, -g)
        return y

    b = p0.clone()
    g0 = lam * (1 - w) * (x0[i] - x0[j])
    b.index_add_(0, i, g0)
    b.index_add_(0, j, -g0)
    x = x0.clone()
    r = b - A(x)
    p = r.clone()
    rs = (r * r).sum()
    tol = 1e-12 * (b * b).sum()
    for _ in range(CG_ITERS):
        Ap = A(p)
        al = rs / (p * Ap).sum()
        x += al * p
        r -= al * Ap
        rn = (r * r).sum()
        if rn < tol:
            break
        p = r + rn / rs * p
        rs = rn
    return x


def refine(mesh: trimesh.Trimesh, pred: Prediction, weight: float = WEIGHT) -> tuple[trimesh.Trimesh, dict]:
    """법선을 결합한 메쉬(연결 관계는 그대로)와 통계. 법선이 메쉬와 크게 어긋나면 입력 메쉬를 그대로 돌려준다."""
    t0 = time.time()
    dev = pred.normals.device
    out = mesh.copy()
    V = np.asarray(mesh.vertices)
    q = V - V.mean(0)
    L = float(np.ptp(q @ np.linalg.svd(q[:: max(1, len(q) // 5000)], full_matrices=False)[2][0]))
    e = torch.tensor(np.asarray(mesh.edges_unique), device=dev)
    i, j = e[:, 0], e[:, 1]
    p0 = torch.tensor(V, device=dev, dtype=torch.float32)
    info = {}
    for it in range(ITERS):
        v, vn, nf, conf, spread = _fuse(out, pred, L, i, j)
        if it == 0:
            k = conf > 0.3
            if not k.any():
                return mesh, {"applied": False, "evidence": 0.0, "sec": round(time.time() - t0, 1)}
            info = {"views": len(pred.views), "evidence": round(float(k.float().mean()), 3),
                    "spread_deg": round(float(spread[k].median()), 1), "gap_deg": round(float(_angle(nf, vn)[k].median()), 1)}
        out.vertices = _solve(p0, v, nf, conf, i, j, weight).cpu().numpy()
    move = np.linalg.norm(np.asarray(out.vertices) - V, axis=1) / L
    vn = torch.tensor(np.asarray(out.vertex_normals), device=dev, dtype=torch.float32)
    k = conf > 0.3
    info.update(gap_after_deg=round(float(_angle(nf, vn)[k].median()), 1) if k.any() else None,
                move_pct=[round(100 * float(np.median(move)), 3), round(100 * float(move.max()), 2)],
                applied=bool(np.median(move) <= MAX_MOVE), sec=round(time.time() - t0, 1))
    return (out if info["applied"] else mesh), info
