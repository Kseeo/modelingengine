"""MVS 메쉬의 열린 경계(구멍)를 주변 곡률 기반 biharmonic 보간으로 메운다.

2DGS 없이도 watertight에 가까운 결과를 내기 위한 경량 후처리:
1) 경계 엣지 그래프로 구멍 루프 탐지 (퇴화 루프는 버림)
2) 각 루프를 평면에 투영해 earcut으로 메우고 큰 면에 Steiner 점 추가.
   투영이 꼬이는 비평면 루프는 중심 방향으로 줄인 동심 링 띠로 메움 (위상은 항상 닫힘)
3) 새 정점들을 fuse.py와 동일한 biharmonic(Δ²=0) 평활로 주변 곡면에 맞게 당김
"""
from __future__ import annotations

import logging
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.linalg import splu

from .fuse import _adjacency, _largest_component

log = logging.getLogger(__name__)

MIN_LOOP_LEN = 3        # 이보다 짧은 경계 루프는 메쉬 잡티로 보고 버림
MAX_LOOP_SPAN_REL = 0.8    # 메쉬 전체 규모의 루프는 구멍이 아니라 열린 판 → 건너뜀
                           # (비평면 여부는 크기가 아니라 투영 다각형 유효성으로 판단: _triangulate_loop)
PROJ_AREA_TOL = 0.02       # earcut 면적 합이 투영 다각형 면적과 이 비율 넘게 다르면 투영이 꼬인 것
RING_EXPAND = 2          # 패치-원본 이음새를 부드럽게 하기 위해 자유 영역을 몇 링 확장할지
MAX_RINGS = 24           # 비평면 루프 동심 링 패치의 최대 링 수


def _ring_patch(pts3d: np.ndarray, target_edge: float) -> tuple[np.ndarray, np.ndarray]:
    """루프를 중심 쪽으로 선형 축소한 동심 링들을 띠로 잇고 마지막에 중심 부채꼴로 닫는다.
    투영과 무관하게 항상 유효한 원판 위상 → 형상은 이후 biharmonic 평활이 결정.
    반환: (전체 정점 [경계 N + 내부], 면) 로컬 인덱스."""
    n = len(pts3d)
    c = pts3d.mean(0)
    radius = float(np.median(np.linalg.norm(pts3d - c, axis=1)))
    k = int(np.clip(round(radius / max(target_edge, 1e-12)), 1, MAX_RINGS))
    rings = [pts3d + (c - pts3d) * (r / (k + 1)) for r in range(1, k + 1)]
    v = np.vstack([pts3d, *rings, c[None]])
    i = np.arange(n)
    j = (i + 1) % n
    faces = []
    for r in range(k):  # 링 r(바깥) ↔ r+1(안쪽)
        o, inn = r * n, (r + 1) * n
        faces += [np.column_stack([o + i, o + j, inn + j]), np.column_stack([o + i, inn + j, inn + i])]
    last, center = k * n, (k + 1) * n
    faces.append(np.column_stack([last + i, last + j, np.full(n, center)]))
    return v, np.vstack(faces).astype(np.int64)


def _subdivide_interior(pts3d: np.ndarray, faces: np.ndarray, n_loop: int,
                        target_edge: float) -> tuple[np.ndarray, np.ndarray]:
    """earcut 삼각형 중 큰 것만 중심점을 추가해 3분할 — 경계(루프) 엣지는 전혀 건드리지 않아
    원본 메쉬와의 이음새가 항상 맞물린다. 중심점이 biharmonic 평활의 자유도가 된다."""
    extra: list[np.ndarray] = []
    out_faces = []
    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)
        pa, pb, pc = pts3d[a], pts3d[b], pts3d[c]
        longest = max(np.linalg.norm(pa - pb), np.linalg.norm(pb - pc), np.linalg.norm(pc - pa))
        if longest <= target_edge * 1.5:
            out_faces.append((a, b, c))
            continue
        cen = n_loop + len(extra)
        extra.append((pa + pb + pc) / 3.0)
        out_faces.extend([(a, b, cen), (b, c, cen), (c, a, cen)])
    v = np.vstack([pts3d, np.array(extra)]) if extra else pts3d
    return v, np.array(out_faces, dtype=np.int64)


def _boundary_loops(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """경계 half-edge(면 방향 그대로 a→b)를 따라 단순 폐곡선 추출. 루프 순서 = 메쉬 경계 방향.

    bowtie 정점(두 구멍이 한 정점에서 만남)은 같은 정점을 다시 만나는 순간 그 구간을 별도 루프로
    잘라내 단순 루프들로 나눈다. 방향이 어긋나 닫히지 않는 경계(면 방향 불일치)는 버림.
    """
    f = np.asarray(mesh.faces, np.int64)
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inv, counts = np.unique(np.sort(he, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = he[counts[inv.ravel()] == 1]
    if len(boundary) == 0:
        return []

    nxt: dict[int, list[int]] = {}
    for a, b in boundary:
        nxt.setdefault(int(a), []).append(int(b))

    loops: list[np.ndarray] = []
    for start in list(nxt):
        while nxt[start]:
            path, pos, cur = [start], {start: 0}, start
            while True:
                if not nxt.get(cur):
                    break  # 닫히지 않는 경계 → 남은 경로 버림
                n = nxt[cur].pop()
                if n in pos:  # 폐곡선 완성 (bowtie면 중간 정점에서 닫힘)
                    i = pos[n]
                    loop = path[i:]
                    if len(loop) >= MIN_LOOP_LEN:
                        loops.append(np.array(loop, dtype=np.int64))
                    for v in loop[1:]:
                        del pos[v]
                    path, cur = path[:i + 1], n
                    if len(path) == 1:
                        break
                    continue
                pos[n] = len(path)
                path.append(n)
                cur = n
    return loops


def _triangulate_loop(pts3d: np.ndarray, target_edge: float) -> tuple[np.ndarray, np.ndarray] | None:
    """루프(폐곡선, N×3)를 평면에 투영 → earcut으로 간극 없이 메움.
    경계 엣지는 원본 메쉬와 맞물려야 해서 세분화하지 않고(그러면 T-junction 생김), 내부 면만
    큰 면만 중심점 3분할로 밀도를 올린다 (경계 정점 0..N-1은 항상 고정, 추가 정점만 자유도).
    pts3d 순서는 메쉬 경계 half-edge 방향(_boundary_loops) → 패치는 그 역방향으로 감아 면 방향을 맞춘다.
    투영 다각형이 꼬이면(비평면 구멍) 동심 링 패치(_ring_patch)로 대체.
    반환: (내부 Steiner 점 3D 좌표 M×3, 삼각형 인덱스 — 0..N-1은 루프 경계, N..는 Steiner)."""
    centroid = pts3d.mean(0)
    _, _, vt = np.linalg.svd(pts3d - centroid)
    pts2d = np.stack([(pts3d - centroid) @ vt[0], (pts3d - centroid) @ vt[1]], axis=1)
    n_loop = len(pts3d)
    try:
        faces = earcut.triangulate_float64(pts2d, np.array([n_loop], dtype=np.uint32)).reshape(-1, 3).astype(np.int64)
    except Exception:  # noqa: BLE001
        faces = np.empty((0, 3), np.int64)

    # 투영 유효성: 단순 다각형이면 삼각형 면적 합 = 다각형 면적 (자기 교차하면 겹치거나 빠짐)
    x, y = pts2d[:, 0], pts2d[:, 1]
    poly_area = abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))
    e1, e2 = pts2d[faces[:, 1]] - pts2d[faces[:, 0]], pts2d[faces[:, 2]] - pts2d[faces[:, 0]]
    signed = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    if len(faces) and poly_area > 0 and abs(np.abs(signed).sum() - poly_area) <= PROJ_AREA_TOL * poly_area:
        faces[signed < 0] = faces[signed < 0][:, ::-1]  # 2D에서 한 방향으로 통일
        v, f = _subdivide_interior(pts3d, faces, n_loop, target_edge)
    else:
        v, f = _ring_patch(pts3d, target_edge)  # 비평면 루프

    # 메쉬에는 경계 0→1 half-edge가 있으므로 패치에는 1→0이 있어야 면 방향이 이어진다
    nxt = np.roll(f, -1, axis=1)
    if ((f == 0) & (nxt == 1)).any():
        f = f[:, ::-1]
    return v[n_loop:], np.ascontiguousarray(f)  # 로컬 인덱스; 호출부에서 전역 오프셋 적용


def fill_holes(mesh: trimesh.Trimesh, passes: int = 3) -> trimesh.Trimesh:
    """구멍을 메운 새 메쉬 반환. 퇴화 면 정리가 새로 여는 작은 구멍까지 최대 passes번 반복."""
    for _ in range(passes):
        mesh = _fill_once(mesh)
        if mesh.is_watertight:
            break
    return mesh


def _fill_once(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.merge_vertices()
    loops = _boundary_loops(mesh)
    if not loops:
        return mesh

    diag = float(np.linalg.norm(mesh.extents))
    target_edge = float(np.median(mesh.edges_unique_length))
    verts = [np.asarray(mesh.vertices, float)]
    new_faces = [np.asarray(mesh.faces, np.int64)]
    offset = len(mesh.vertices)
    patch_vertex_ids: list[int] = []
    n_filled = 0

    for loop in loops:
        pts = np.asarray(mesh.vertices)[loop]
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        if span > MAX_LOOP_SPAN_REL * diag:
            log.warning("구멍 1개(정점 %d개, span/diag=%.2f)가 메쉬 규모라 건너뜀", len(loop), span / diag)
            continue
        result = _triangulate_loop(pts, target_edge)
        if result is None:
            log.warning("구멍 1개(정점 %d개, span/diag=%.2f) 평면 투영이 꼬여 메움 건너뜀", len(loop), span / diag)
            continue
        steiner3d, local_faces = result
        n_loop = len(loop)
        global_idx = np.concatenate([loop, offset + np.arange(len(steiner3d))])
        faces_global = global_idx[local_faces]
        new_faces.append(faces_global.astype(np.int64))
        if len(steiner3d):
            verts.append(steiner3d)
            patch_vertex_ids.extend(range(offset, offset + len(steiner3d)))
            offset += len(steiner3d)
        n_filled += 1

    if n_filled == 0:
        return mesh

    v = np.vstack(verts)
    f = np.vstack(new_faces)
    out = trimesh.Trimesh(v, f, process=False)

    free = np.zeros(len(v), bool)
    free[patch_vertex_ids] = True
    a, lap = _adjacency(out)
    for _ in range(RING_EXPAND):
        free = free | ((a @ free.astype(float)) > 0)

    if free.any() and (~free).any():
        bi = (lap @ lap).tocsr()
        fi, bo = np.nonzero(free)[0], np.nonzero(~free)[0]
        x = v.copy()
        x[fi] = splu(bi[fi][:, fi].tocsc()).solve(-(bi[fi][:, bo] @ x[bo]))
        out = trimesh.Trimesh(x, f, process=False)
        trimesh.smoothing.filter_taubin(out, iterations=5)

    out.merge_vertices()
    out.update_faces(out.nondegenerate_faces())
    out = _largest_component(out)  # 패치 과정에서 생긴 자잘한 분리 조각 정리
    log.info("구멍 메움: %d개 중 %d개 채움 (정점 +%d)", len(loops), n_filled, offset - len(mesh.vertices))
    return out


def fill_mesh_holes(src: Path, dst: Path) -> Path:
    """ply 파일 단위 래퍼 (mvs.py 파이프라인 호출용)."""
    mesh = trimesh.load(src, process=False, force="mesh")
    out = fill_holes(mesh)
    out.export(dst)
    return dst
