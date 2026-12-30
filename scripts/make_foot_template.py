"""발 템플릿 자산 생성: 정강이를 늘린 템플릿 + UV 전개(xatlas) → photogrammetry/assets/foot_template_v2.npz

usage: python scripts/make_foot_template.py [foot_template.ply] [out.npz] [preview.png]

자산은 저장소에 들어 있으므로 템플릿 메쉬를 바꿀 때만 다시 돌린다 (pip install xatlas 필요).
런타임에는 이 메쉬를 세분하고 UV를 무게중심 보간으로 물려받으므로(footfit.load_template) xatlas가 필요 없다.
"""
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import xatlas

ASSETS = Path(__file__).resolve().parent.parent / "photogrammetry" / "assets"
SHANK_EXT = 0.15      # 정강이를 발 길이의 이 비율만큼 늘린다. 발목이 펴진 자세에서도 절단면(footfit.CUT_Z) 위에 표면이 남게
ATLAS, PAD = 2048, 8


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "foot_template.ply"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ASSETS / "foot_template_v2.npz"
    m = trimesh.load(src, process=False, force="mesh")
    v, f = np.asarray(m.vertices).copy(), np.asarray(m.faces)
    L = float(np.ptp(v[:, 0]))
    h = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])   # 끝단 0 → 발바닥 1 (늘리기 전)
    v[:, 2] -= SHANK_EXT * L * np.clip((0.25 - h) / 0.22, 0, 1)

    t = time.time()
    atlas = xatlas.Atlas()
    atlas.add_mesh((v * 1000).astype(np.float32), f.astype(np.uint32))   # 좌표가 작으면(길이 0.1) 차트를 수천 개로 쪼갠다
    pack = xatlas.PackOptions()
    pack.resolution, pack.padding = ATLAS, PAD
    atlas.generate(xatlas.ChartOptions(), pack)
    vmap, idx, uvs = atlas[0]
    if not (vmap[idx] == f).all():
        raise RuntimeError("xatlas가 면 순서를 바꿨습니다")
    uv = uvs[idx].astype(np.float32)                   # [F,3,2] 면 꼭짓점별
    print("xatlas %.1fs: charts %d, atlas %dx%d, utilization %.2f"
          % (time.time() - t, atlas.chart_count, atlas.width, atlas.height, atlas.utilization))
    np.savez_compressed(out, v=v.astype(np.float32), f=f.astype(np.int32), h=h.astype(np.float32), uv=uv,
                        length=np.float32(L))
    print("저장:", out)
    if len(sys.argv) > 3:   # 전개 미리보기 (높이별 색)
        import cv2
        img = np.full((1024, 1024, 3), 255, np.uint8)
        hf = h[f].mean(1)
        col = np.stack([hf * 255, 255 - hf * 200, np.full(len(f), 160)], 1).astype(int)
        for tri, c in zip((uv * 1024).astype(np.int32), col):
            cv2.fillConvexPoly(img, tri, tuple(int(x) for x in c))
        cv2.imwrite(sys.argv[3], img)
    return 0


if __name__ == "__main__":
    sys.exit(main())
