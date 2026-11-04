"""MVS 메쉬의 열린 경계(구멍)를 주변 곡률 기반 biharmonic 보간으로 메운다.

2DGS 없이도 watertight에 가까운 결과를 내기 위한 경량 후처리:
1) 경계 엣지 그래프로 구멍 루프 탐지 (퇴화 루프는 버림)
2) 각 루프를 평면에 투영해 내부에 주변 해상도와 맞는 Steiner 점을 채우고 삼각분할로 즉시 메움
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
MIN_LOOP_SPAN_REL = 0.003  # 메쉬 대각선 대비 이보다 작은 bbox 대각선인 루프도 잡티로 버림
MAX_LOOP_SPAN_REL = 0.4    # 이보다 큰 루프는 평면 투영 근사가 깨짐(비평면 구조적 구멍) → 건너뜀
RING_EXPAND = 2          # 패치-원본 이음새를 부드럽게 하기 위해 자유 영역을 몇 링 확장할지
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
    """경계 엣지 그래프를 순회해 단순 폐곡선(정점 index 순서)만 추출. 분기(비매니폴드)는 버림."""
    edges = mesh.edges_sorted
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    if len(boundary) == 0:
        return []

    adj: dict[int, list[int]] = {}
    for a, b in boundary:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))

    # 분기(차수 != 2) 정점이 섞인 컴포넌트는 복잡한 비매니폴드 경계라 통째로 버림.
    bad_nodes = {n for n, nbrs in adj.items() if len(nbrs) != 2}

    visited: set[int] = set()
    loops: list[np.ndarray] = []
    for start in list(adj):
        if start in visited or start in bad_nodes:
            continue
        loop = [start]
        visited.add(start)
        prev, cur = None, start
        ok = True
        while True:
            nbrs = [n for n in adj[cur] if n != prev]
            if not nbrs:
                ok = False
                break
            nxt = nbrs[0]
            if nxt == start:
                break
            if nxt in bad_nodes or nxt in visited:
                ok = False
                break
            loop.append(nxt)
            visited.add(nxt)
            prev, cur = cur, nxt
        if ok and len(loop) >= MIN_LOOP_LEN:
            loops.append(np.array(loop, dtype=np.int64))
    return loops


def _triangulate_loop(pts3d: np.ndarray, target_edge: float) -> tuple[np.ndarray, np.ndarray] | None:
    """루프(폐곡선, N×3)를 평면에 투영 → earcut으로 간극 없이 메움.
    경계 엣지는 원본 메쉬와 맞물려야 해서 세분화하지 않고(그러면 T-junction 생김), 내부 면만
    1→4 분할로 밀도를 올린다 (경계 정점 0..N-1은 항상 고정, 세분화로 추가되는 정점만 자유도).
    반환: (내부 Steiner 점 3D 좌표 M×3, 삼각형 인덱스 — 0..N-1은 루프 경계, N..는 Steiner)."""
    centroid = pts3d.mean(0)
    _, _, vt = np.linalg.svd(pts3d - centroid)
    normal = vt[2]
    pts2d = np.stack([(pts3d - centroid) @ vt[0], (pts3d - centroid) @ vt[1]], axis=1)
    n_loop = len(pts3d)
    try:
        flat = earcut.triangulate_float64(pts2d, np.array([n_loop], dtype=np.uint32))
    except Exception as e:  # noqa: BLE001
        log.warning("구멍 earcut 삼각분할 실패: %s", e)
        return None
    faces = flat.reshape(-1, 3).astype(np.int64)
    if len(faces) == 0:
        return None

    v, f = _subdivide_interior(pts3d, faces, n_loop, target_edge)

    f = f.copy()
    tri_normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (tri_normals @ normal) < 0
    f[flip] = f[flip][:, ::-1]
    return v[n_loop:], f  # f는 (경계 n_loop개 + steiner) 로컬 인덱스; 호출부에서 전역 오프셋 적용


def fill_holes(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """구멍을 메운 새 메쉬 반환. 메울 구멍이 없으면 원본을 그대로 반환."""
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
        if span < MIN_LOOP_SPAN_REL * diag:
            continue  # 잡티 루프
        if span > MAX_LOOP_SPAN_REL * diag:
            log.warning("구멍 1개(정점 %d개, span/diag=%.2f)가 너무 커서(비평면 구조) 건너뜀", len(loop), span / diag)
            continue
        result = _triangulate_loop(pts, target_edge)
        if result is None:
            log.warning("구멍 1개(정점 %d개) 삼각분할 불가 → 메움 건너뜀", len(loop))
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
