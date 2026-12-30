"""GLB(텍스처, Y-up) / STL·PLY(형상, Z-up) 내보내기."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import trimesh
from PIL import Image

from .plyio import points_and_colors, read_vertex_ply
from .surface import relax

log = logging.getLogger(__name__)

# COLMAP(위 = -Y) → Z-up
_COLMAP_TO_ZUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
# Z-up → Y-up (glTF)
_ZUP_TO_YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
PALETTE_BLOCK = 8   # 팔레트 한 칸 크기 (px)
PALETTE_STEP = 4    # 팔레트 색 양자화 간격 (0~255)


def _to_single_mesh(scene: trimesh.Scene) -> trimesh.Trimesh:
    if hasattr(scene, "to_mesh"):
        return scene.to_mesh()
    return trimesh.util.concatenate(scene.dump())


def vertex_colors_from_points(vertices: np.ndarray, points: np.ndarray, colors: np.ndarray,
                              k: int = 4) -> np.ndarray:
    """가까운 k개 점 색의 역거리 가중 평균 (RGBA uint8)."""
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(points).query(vertices, k=k, workers=-1)
    w = 1.0 / np.maximum(dist, 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    rgb = (colors[idx, :3].astype(np.float64) * w[..., None]).sum(axis=1)
    return np.column_stack([np.clip(rgb.round(), 0, 255), np.full(len(rgb), 255)]).astype(np.uint8)


def textured_surface_samples(scene: trimesh.Scene, n_samples: int) -> tuple[np.ndarray, np.ndarray] | None:
    """텍스처 메쉬 표면 샘플 (점, RGB). 텍스처가 없으면 None."""
    geoms = scene.dump()
    geoms = geoms if isinstance(geoms, list) else [geoms]
    textured = []
    for g in geoms:
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        if getattr(g.visual, "uv", None) is not None and img is not None:
            textured.append((g, np.asarray(img.convert("RGB"))))
    if not textured:
        return None
    total = sum(g.area for g, _ in textured)
    pts_all, rgb_all = [], []
    for g, img in textured:
        pts, fidx = trimesh.sample.sample_surface(g, max(1000, int(n_samples * g.area / total)))
        bary = trimesh.triangles.points_to_barycentric(g.triangles[fidx], pts)
        uv = (g.visual.uv[g.faces[fidx]] * bary[..., None]).sum(axis=1)
        h, w = img.shape[:2]
        x = np.clip(np.round((uv[:, 0] % 1.0) * (w - 1)), 0, w - 1).astype(int)
        y = np.clip(np.round((1.0 - uv[:, 1] % 1.0) * (h - 1)), 0, h - 1).astype(int)
        pts_all.append(pts)
        rgb_all.append(img[y, x])
    return np.vstack(pts_all), np.vstack(rgb_all)


def _face_graph_laplacian(vertices: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """위치 기준 면 인접 그래프의 라플라시안 (UV 이음새로 갈라진 정점도 이어서 본다)."""
    geom = trimesh.Trimesh(vertices, faces, process=False)
    geom.merge_vertices()
    e = geom.face_adjacency
    n = len(faces)
    a = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(a.sum(1)).ravel()) - a).tocsr()


def paint_unseen_faces(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, float]:
    """어느 뷰에도 안 보여 텍스처가 없는 면을 주변 면 색으로 칠한 메쉬와 그런 면의 비율.

    OpenMVS는 뷰 없는 면 전부를 빈 색(주황) 한 점에 매핑한다(세 UV가 같은 면). 그 면들의 색을
    보이는 면에서 면 그래프로 확산시키고, 텍스처 아래에 덧붙인 팔레트 블록을 가리키게 한다.
    """
    uv = getattr(mesh.visual, "uv", None)
    mat = getattr(mesh.visual, "material", None)
    attr = next((k for k in ("image", "baseColorTexture") if getattr(mat, k, None) is not None), None)
    if uv is None or attr is None:
        return mesh, 0.0
    faces = np.asarray(mesh.faces)
    fuv = np.asarray(uv, float)[faces]
    unseen = (fuv[:, 0] == fuv[:, 1]).all(1) & (fuv[:, 0] == fuv[:, 2]).all(1)
    if not unseen.any() or unseen.all():
        return mesh, float(unseen.mean())
    img = np.asarray(getattr(mat, attr).convert("RGB"))
    h, w = img.shape[:2]
    c = fuv.mean(1)
    rgb = img[np.clip(np.round((1 - c[:, 1] % 1.0) * (h - 1)), 0, h - 1).astype(int),
              np.clip(np.round((c[:, 0] % 1.0) * (w - 1)), 0, w - 1).astype(int)].astype(float)
    rgb[unseen] = np.median(rgb[~unseen], axis=0)  # 보이는 면과 이어지지 않은 조각의 기본값
    rgb = relax(_face_graph_laplacian(mesh.vertices, faces), rgb, unseen, stiffness=0.0)

    # 팔레트: 색을 양자화해 밝기순 8×8 블록으로 (JPEG 블록·밉맵에서 이웃 블록과 섞여도 비슷한 색)
    quant = (np.clip(rgb[unseen], 0, 255) / PALETTE_STEP).round().astype(np.int64)
    colors, index = np.unique(quant, axis=0, return_inverse=True)
    index = index.ravel()
    order = np.argsort(colors @ np.array([0.299, 0.587, 0.114]))
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    per_row = w // PALETTE_BLOCK
    rows = -(-len(colors) // per_row)
    cells = np.full((rows * per_row, 3), colors[order[-1]] * PALETTE_STEP, float)
    cells[:len(colors)] = colors[order] * PALETTE_STEP
    palette = np.clip(cells, 0, 255).astype(np.uint8).reshape(rows, per_row, 3)
    palette = palette.repeat(PALETTE_BLOCK, 0).repeat(PALETTE_BLOCK, 1)
    palette = np.pad(palette, ((0, 0), (0, w - palette.shape[1]), (0, 0)), mode="edge")
    new_h = h + palette.shape[0]

    # 기존 UV는 늘어난 높이에 맞춰 위로 밀고, 안 보이는 면은 (정점, 팔레트 칸)별 새 정점으로 분리
    cell = rank[index]
    key, corner = np.unique(np.column_stack([faces[unseen].ravel(), cell.repeat(3)]), axis=0, return_inverse=True)
    new_uv = np.column_stack([(key[:, 1] % per_row + 0.5) * PALETTE_BLOCK / w,
                              1 - (h + (key[:, 1] // per_row + 0.5) * PALETTE_BLOCK) / new_h])
    old_uv = np.column_stack([uv[:, 0], (np.asarray(uv[:, 1], float) * h + (new_h - h)) / new_h])
    faces = faces.copy()
    faces[unseen] = len(mesh.vertices) + corner.reshape(-1, 3)
    material = mat.copy()
    setattr(material, attr, Image.fromarray(np.vstack([img, palette])))
    out = trimesh.Trimesh(np.vstack([mesh.vertices, np.asarray(mesh.vertices)[key[:, 0]]]), faces, process=False,
                          visual=trimesh.visual.TextureVisuals(uv=np.vstack([old_uv, new_uv]), material=material))
    out.remove_unreferenced_vertices()
    log.info("뷰 없는 면 %d개(%.1f%%)를 주변 색으로 칠함 (팔레트 %d색)", unseen.sum(), 100 * unseen.mean(), len(colors))
    return out, float(unseen.mean())


def _ply_vertex_colors(mesh: trimesh.Trimesh, visual: trimesh.Scene, color_source: Path | None,
                       xf: np.ndarray) -> np.ndarray | None:
    """텍스처 샘플 → 조밀 점군 순으로 정점 색 결정. 둘 다 없으면 None."""
    vertices = np.asarray(mesh.vertices)
    samples = textured_surface_samples(visual, int(np.clip(8 * len(vertices), 1_000_000, 4_000_000)))
    if samples is not None:
        # 원본 해상도 텍스처가 점군 색보다 선명
        log.info("PLY 정점 색: 텍스처 표면 %d점 샘플에서 매핑", len(samples[0]))
        return vertex_colors_from_points(vertices, samples[0], samples[1], k=3)
    if color_source is not None and Path(color_source).is_file():
        xyz, rgb = points_and_colors(read_vertex_ply(color_source))
        pts = trimesh.transform_points(xyz, xf)
        log.info("PLY 정점 색: 조밀 점군 %d점에서 매핑", len(pts))
        return vertex_colors_from_points(vertices, pts, rgb)
    return None


def export_models(mesh_path: Path, out_dir: Path, name: str, formats: list[str],
                  scale: float = 1.0, place_on_ground: bool = True,
                  shape_path: Path | None = None, color_source: Path | None = None, z_up: bool = False) -> dict:
    """mesh_path → GLB, shape_path(없으면 mesh_path) → STL/PLY/OBJ. 두 메쉬에 같은 변환 적용.

    z_up: 입력이 이미 Z-up 좌표(발 기준 좌표: 발끝 +x, 위 +z)이면 True. 아니면 COLMAP 좌표(위 = -Y)로 보고 돌린다."""
    visual = trimesh.load(mesh_path, force="scene")
    if not visual.geometry:
        raise ValueError(f"빈 메쉬입니다: {mesh_path}")
    unseen = 0.0
    for key, geom in list(visual.geometry.items()):
        visual.geometry[key], ratio = paint_unseen_faces(geom)
        unseen = max(unseen, ratio)
    shape = trimesh.load(shape_path, force="scene") if shape_path and shape_path != mesh_path else visual

    xf = np.eye(4) if z_up else _COLMAP_TO_ZUP.copy()
    xf[:3, :3] *= scale
    shape.apply_transform(xf)
    if place_on_ground:
        lo, hi = shape.bounds
        t = np.eye(4)
        t[:3, 3] = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        shape.apply_transform(t)
        xf = t @ xf
    if shape is not visual:
        visual.apply_transform(xf)

    lo, hi = shape.bounds
    merged = _to_single_mesh(shape)
    info = {
        "vertices": int(len(merged.vertices)),
        "faces": int(len(merged.faces)),
        "extents_zup": [float(v) for v in (hi - lo)],
        "watertight": bool(merged.is_watertight),
        "texture_unseen": round(unseen, 3),  # 어느 뷰에도 안 보여 주변 색으로 칠한 면 비율
        "files": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        path = out_dir / f"{name}.{fmt}"
        if fmt in ("glb", "gltf"):
            yup = visual.copy()
            yup.apply_transform(_ZUP_TO_YUP)
            yup.export(path)
        elif fmt == "ply":
            colored = merged.copy()
            colors = _ply_vertex_colors(colored, visual, color_source, xf)
            if colors is not None:
                colored.visual = trimesh.visual.ColorVisuals(colored, vertex_colors=colors)
            else:
                log.warning("색 점군이 없어 무색 PLY로 저장합니다.")
            colored.export(path)
        elif fmt in ("stl", "obj"):
            merged.export(path)
        else:
            raise ValueError(f"지원하지 않는 출력 형식: {fmt}")
        info["files"][fmt] = str(path)
        log.info("저장: %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return info
