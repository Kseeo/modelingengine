"""메쉬 표면 공용 연산: 최대 성분, 그래프 라플라시안, 장력 보간(relax), 구멍 닫기.

근거 없는 표면(구멍 패치, 관측되지 않은 영역)은 모두 relax() 하나로 만든다.
relax는 장력 있는 얇은 판(L + s·L²)을 푼다: 작은 영역은 주변 곡면을 매끈하게 잇고,
큰 영역은 막(membrane)처럼 경계 사이에 평평하게 걸린다. 순수 biharmonic(L²)과 달리 경계의
기울기를 외삽하지 않으므로 큰 영역이 풍선처럼 부풀지 않는다.
"""
from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.linalg import splu

log = logging.getLogger(__name__)

STIFFNESS = 2.0    # relax의 굽힘 강성 s. 대략 2π·√(1.5·s) 엣지보다 좁은 영역은 곡률을 잇고, 넓으면 막
MAX_RINGS = 40     # 구멍 패치의 최대 동심 링 수 (이보다 큰 구멍은 안쪽을 성기게 채움)


def largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """면 수 기준 최대 연결 성분만 남긴다 (제자리 수정)."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    counts = np.bincount(labels)
    if len(counts) > 1:
        mesh.update_faces(labels == counts.argmax())
        mesh.remove_unreferenced_vertices()
    return mesh


def vertex_graph(mesh: trimesh.Trimesh) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(정점 인접 행렬, 균등 라플라시안 L = D - A)."""
    e = mesh.edges_unique
    n = len(mesh.vertices)
    a = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    return a, (sp.diags(np.asarray(a.sum(1)).ravel()) - a).tocsr()


def grow(adj: sp.csr_matrix, mask: np.ndarray, rings: int) -> np.ndarray:
    """mask를 그래프 이웃으로 rings번 넓힌다."""
    for _ in range(rings):
        mask = mask | ((adj @ mask.astype(np.float32)) > 0)
    return mask


def relax(lap: sp.csr_matrix, values: np.ndarray, free: np.ndarray, stiffness: float = STIFFNESS) -> np.ndarray:
    """free 노드의 값을 나머지(고정) 노드에서 장력 보간한다. values: [N] 또는 [N, K].

    정점 그래프 + 좌표면 표면 보간, 면 그래프 + 색이면 색 확산. 고정 노드가 없으면 그대로 반환.
    """
    fi, bo = np.flatnonzero(free), np.flatnonzero(~free)
    if len(fi) == 0 or len(bo) == 0:
        return values
    a = (lap + stiffness * (lap @ lap)).tocsr() if stiffness > 0 else lap
    rows = a[fi]
    # 고정 노드와 이어지지 않은 free 성분이 있어도 풀리도록 미세 정규화 (그 성분은 0 근처가 아니라 원래 값 유지)
    eps = 1e-8
    lhs = (rows[:, fi] + eps * sp.eye(len(fi))).tocsc()
    out = np.array(values, dtype=np.float64, copy=True)
    out[fi] = splu(lhs).solve(eps * out[fi] - rows[:, bo] @ out[bo])
    return out


def boundary_loops(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """경계 half-edge(면 방향 a→b)를 따라 단순 폐곡선 추출. 루프 순서 = 메쉬 경계 방향.

    두 구멍이 한 정점에서 만나면(bowtie) 같은 정점을 다시 만나는 순간 그 구간을 별도 루프로 자른다.
    면 방향이 어긋나 닫히지 않는 경계는 버린다.
    """
    f = np.asarray(mesh.faces, np.int64)
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inv, counts = np.unique(np.sort(he, axis=1), axis=0, return_inverse=True, return_counts=True)
    nxt: dict[int, list[int]] = {}
    for a, b in he[counts[inv.ravel()] == 1]:
        nxt.setdefault(int(a), []).append(int(b))

    loops: list[np.ndarray] = []
    for start in list(nxt):
        while nxt[start]:
            path, pos, cur = [start], {start: 0}, start
            while nxt.get(cur):
                n = nxt[cur].pop()
                if n not in pos:
                    pos[n] = len(path)
                    path.append(n)
                    cur = n
                    continue
                i = pos[n]  # 폐곡선 완성
                if len(path) - i >= 3:
                    loops.append(np.array(path[i:], dtype=np.int64))
                for v in path[i + 1:]:
                    del pos[v]
                path, cur = path[:i + 1], n
                if len(path) == 1:
                    break
    return loops


def _disk_patch(n: int) -> tuple[int, np.ndarray]:
    """정점 n개 루프를 닫는 원판 위상. 반환: (새 정점 수, 면) — 인덱스 0..n-1은 루프, n부터 새 정점.

    안쪽으로 갈수록 정점 수가 줄어드는 동심 링을 지퍼로 잇고 중심점 부채꼴로 닫는다.
    좌표는 정하지 않는다: 내부 정점 위치는 relax가 연결 관계만으로 결정한다.
    면 방향은 루프의 반대(i+1 → i)라서 메쉬 경계 half-edge와 맞물린다.
    """
    k = int(np.clip(round(n / (2 * np.pi)) - 1, 0, MAX_RINGS))
    sizes = [n] + [min(n, max(3, round(2 * np.pi * (k + 1 - r)))) for r in range(1, k + 1)]
    starts = np.r_[0, np.cumsum(sizes)]
    faces = []
    for r in range(k):  # 링 r(바깥) ↔ r+1(안쪽)
        na, nb, a0, b0 = sizes[r], sizes[r + 1], starts[r], starts[r + 1]
        i = j = 0
        while i < na or j < nb:
            a, b = a0 + i % na, b0 + j % nb
            if j >= nb or (i < na and (i + 1) * nb <= (j + 1) * na):
                faces.append((a0 + (i + 1) % na, a, b))
                i += 1
            else:
                faces.append((a, b, b0 + (j + 1) % nb))
                j += 1
    center, last, nl = starts[-1], starts[k], sizes[k]
    faces += [(last + (i + 1) % nl, last + i, center) for i in range(nl)]
    return int(center) + 1 - n, np.array(faces, dtype=np.int64)


def close_holes(mesh: trimesh.Trimesh, stiffness: float = STIFFNESS) -> tuple[trimesh.Trimesh, np.ndarray]:
    """모든 경계 루프를 원판 패치로 닫고 패치 정점을 relax로 배치한다. 반환: (새 메쉬, 패치 정점 여부 [V]).

    작은 구멍은 주변 곡면을 따라, 큰 구멍(잘린 단면, 찍히지 않은 면)은 평평한 막으로 닫힌다.
    """
    # 정점 병합은 하지 않는다: 한 점에서 맞닿은 두 표면이 합쳐져 비매니폴드 엣지가 생긴다
    loops = boundary_loops(mesh)
    if not loops:
        return mesh, np.zeros(len(mesh.vertices), bool)
    n0 = len(mesh.vertices)
    verts = np.asarray(mesh.vertices, float)
    faces = [np.asarray(mesh.faces, np.int64)]
    new = []
    offset = n0
    for loop in loops:
        n_new, f = _disk_patch(len(loop))
        faces.append(np.r_[loop, offset + np.arange(n_new)][f])
        new.append(np.repeat(verts[loop].mean(0)[None], n_new, axis=0))  # 초기값은 루프 중심 (relax가 덮어씀)
        offset += n_new
    out = trimesh.Trimesh(np.vstack([verts, *new]), np.vstack(faces), process=False)
    free = np.arange(len(out.vertices)) >= n0
    _, lap = vertex_graph(out)
    out.vertices = relax(lap, np.asarray(out.vertices), free, stiffness)
    log.info("구멍 닫기: 경계 루프 %d개 (최대 %d정점), 정점 +%d", len(loops), max(len(x) for x in loops), offset - n0)
    return out, free
