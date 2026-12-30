"""발 전용 분할 워커 (별도 파이썬에서 실행): 이미지 폴더 → 발만 남긴 확률 마스크 PNG.

python footseg_worker.py <images_dir> <out_dir> <detector> <sam>

돌출 물체 분할(BiRefNet)은 "눈에 띄는 것"을 고르므로 다리·손·의자·바지·신발이 같이 잡힌다. 여기서는
1) 글자 프롬프트 검출기(Grounding DINO)가 이미지마다 "발" 후보 상자를 내고, SAM 인코더가 임베딩을 만든다 (SfM과 병렬).
2) 부모가 SfM 뒤에 <out_dir>/poses.json 을 쓰면, 후보 상자의 3D 합의로 촬영 대상 발의 위치를 정한다:
   상자 가운데 절반에 들어오는 복셀에 투표 → 최다 득표 지점 P. 신발·슬리퍼는 일부 뷰에서만 잡혀 표가 적다.
3) P를 포함하는 상자로 SAM 마스크 → 마스크들의 합의 hull(3D) → 후보가 없거나 hull과 어긋난 뷰는
   hull 투영 상자로 다시 분할 → 모든 마스크를 hull 투영 주변으로 제한 (드물게 섞인 의자·손 조각 제거).
합의가 서지 않으면 종료 코드 3 (부모가 BiRefNet으로 폴백).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

PROMPT = "bare foot . shoe . slipper ."   # 경쟁 범주를 같이 주면 신발이 "발"로 덜 잡힌다
TARGET = "foot"
DET_SHORT, DET_LONG = 480, 864            # 검출 입력 크기 (발은 화면에서 크므로 작아도 된다)
DET_THR, DET_TOP = 0.2, 3
SAM_SIZE, SAM_LOW = 1024, 256
GRID_HALF = 0.6                           # 투표·hull 격자 반경 (카메라-초점 거리 대비)
VOTE_RES, HULL_RES = 64, 128
MIN_SUPPORT = 0.3                         # 후보가 있는 뷰 중 이 비율 이상이 같은 지점을 가리켜야 합의로 본다
HULL_RATIO = 0.7                          # hull: 보인 뷰 중 마스크 안 비율 (의자·손에 가린 뷰를 감안해 느슨하게)
CLIP_MARGIN = 0.05                        # 마스크 제한: hull 투영을 긴 변의 이 비율만큼 넓힌 영역
EXIT_NO_CONSENSUS = 3
DEV = "cuda"


def imread(p: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Detector:
    def __init__(self, model_id: str):
        from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

        self.net = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEV).eval()
        tok = AutoTokenizer.from_pretrained(model_id)
        self.text = tok(PROMPT, return_tensors="pt").to(DEV)
        ids = self.text.input_ids[0].tolist()
        dot = tok.convert_tokens_to_ids(".")
        spans, start = [], 1                                  # [CLS] 다음부터, "."로 구분
        for i, t in enumerate(ids[1:-1], 1):
            if t == dot:
                spans.append((start, i))
                start = i + 1
        names = [p.strip() for p in PROMPT.split(".") if p.strip()]
        self.spans = spans
        self.target = [k for k, n in enumerate(names) if TARGET in n]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> list[list[list[float]]]:
        """x [B,3,H,W] 0~255 → 이미지별 [[점수, x0, y0, x1, y1]] (발 범주, 점수 내림차순, 원본 픽셀)."""
        B, _, H, W = x.shape
        s = min(DET_SHORT / min(H, W), DET_LONG / max(H, W))
        h, w = round(H * s), round(W * s)
        x = (F.interpolate(x / 255, (h, w), mode="bilinear", antialias=True, align_corners=False) - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.net(pixel_values=x, pixel_mask=torch.ones(B, h, w, dtype=torch.long, device=DEV),
                         input_ids=self.text.input_ids.expand(B, -1), token_type_ids=self.text.token_type_ids.expand(B, -1),
                         attention_mask=self.text.attention_mask.expand(B, -1))
        prob = o.logits.float().sigmoid()                                             # [B,Q,토큰]
        phrase = torch.stack([prob[..., a:b].amax(-1) for a, b in self.spans], -1)    # [B,Q,범주]
        score, label = phrase.max(-1)
        cx, cy, bw, bh = o.pred_boxes.float().unbind(-1)
        box = torch.stack([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H], -1)
        is_target = torch.zeros_like(label, dtype=torch.bool)
        for k in self.target:
            is_target |= label == k
        out = []
        for b in range(B):
            keep = (is_target[b] & (score[b] >= DET_THR)).nonzero()[:, 0]
            keep = keep[score[b, keep].argsort(descending=True)[:DET_TOP]]
            out.append([[float(score[b, k])] + [float(v) for v in box[b, k]] for k in keep])
        return out


class Sam:
    def __init__(self, model_id: str, half: bool = True):   # 인코더만 반정밀도 (디코더는 가볍다)
        from transformers import SamModel

        self.net = SamModel.from_pretrained(model_id, attn_implementation="sdpa").to(DEV).eval()
        self.half = half
        if half:
            self.net.vision_encoder.half()
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([58.395, 57.12, 57.375], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,3,H,W] 0~255 → 임베딩 [B,256,64,64]."""
        H, W = x.shape[-2:]
        s = SAM_SIZE / max(H, W)
        h, w = round(H * s), round(W * s)
        x = (F.interpolate(x, (h, w), mode="bilinear", antialias=True, align_corners=False) - self.mean) / self.std
        x = F.pad(x, (0, SAM_SIZE - w, 0, SAM_SIZE - h))
        return self.net.vision_encoder(x.half() if self.half else x)[0]

    @torch.no_grad()
    def decode(self, emb: torch.Tensor, boxes: torch.Tensor, scale: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        """emb [n,256,64,64], boxes [n,4] 원본 픽셀, scale [n] (= SAM_SIZE / 긴 변), anchor [n,2] 원본 픽셀
        → 저해상도 로짓 [n,256,256].

        상자가 발목에서 다리를 자르므로 "어디까지가 한 물체인가"가 모호하다. 단일 출력은 이럴 때 확신 없는
        얼룩이나 상자 안 배경(뒤집힌 마스크)을 내므로, 후보 3개 중 anchor(발 중심의 투영)를 포함하면서
        예측 IoU가 가장 높은 것을 고른다."""
        out = []
        for i in range(0, len(emb), 16):
            sc = scale[i:i + 16]
            o = self.net(image_embeddings=emb[i:i + 16].float(), input_boxes=(boxes[i:i + 16] * sc[:, None])[:, None],
                         multimask_output=True)
            m, iou = o.pred_masks[:, 0], o.iou_scores[:, 0].float()              # [b,3,256,256], [b,3]
            a = (anchor[i:i + 16] * sc[:, None] * SAM_LOW / SAM_SIZE).long().clamp(0, SAM_LOW - 1)
            hit = m[torch.arange(len(m), device=DEV), :, a[:, 1], a[:, 0]] > 0   # [b,3]
            best = (iou + hit.float() * 10).argmax(1)
            out.append(m[torch.arange(len(m), device=DEV), best])
        return torch.cat(out) if out else torch.zeros(0, SAM_LOW, SAM_LOW, device=DEV)


class Cam:
    """poses.json 한 항목: 월드 → 픽셀 (원본 이미지, 왜곡 포함)."""

    def __init__(self, d: dict):
        self.name, self.w, self.h = d["name"], int(d["w"]), int(d["h"])
        self.R = torch.tensor(d["R"], device=DEV, dtype=torch.float32)
        self.t = torch.tensor(d["t"], device=DEV, dtype=torch.float32)
        self.fx, self.fy, self.cx, self.cy = d["fx"], d["fy"], d["cx"], d["cy"]
        self.k1, self.k2, self.p1, self.p2 = (list(d.get("dist") or []) + [0, 0, 0, 0])[:4]
        self.scale = SAM_SIZE / max(self.w, self.h)

    def project(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(u, v, 카메라 앞, 화면 안)"""
        xc = pts @ self.R.T + self.t
        z = xc[:, 2].clamp(min=1e-6)
        x, y = xc[:, 0] / z, xc[:, 1] / z
        r2 = x * x + y * y
        rad = 1 + self.k1 * r2 + self.k2 * r2 * r2
        u = self.fx * (x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)) + self.cx
        v = self.fy * (y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y) + self.cy
        front = xc[:, 2] > 1e-6
        return u, v, front, front & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)


def grid_points(center: torch.Tensor, half: float, res: int) -> tuple[torch.Tensor, float]:
    voxel = 2 * half / res
    ax = torch.arange(res, device=DEV, dtype=torch.float32) * voxel - half + voxel / 2
    g = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return g + center, voxel


def consensus_point(cams: list[Cam], cands: dict, center: torch.Tensor, half: float) -> tuple[torch.Tensor | None, float]:
    """후보 상자 가운데 절반에 투표 → (최다 득표 지점, 지지율 = 그 지점을 상자로 포함한 뷰 / 후보가 있는 뷰)."""
    pts, _ = grid_points(center, half, VOTE_RES)
    votes = torch.zeros(len(pts), device=DEV)
    voters = 0
    for cam in cams:
        c = cands.get(cam.name) or []
        if not c:
            continue
        voters += 1
        u, v, _, inf = cam.project(pts)
        best = torch.zeros(len(pts), device=DEV)
        for s, x0, y0, x1, y1 in c:
            mx, my = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
            ins = inf & (u >= x0 + mx) & (u <= x1 - mx) & (v >= y0 + my) & (v <= y1 - my)
            best = torch.maximum(best, ins.float() * s)
        votes += best
    if voters == 0:
        return None, 0.0
    vol = ndimage.gaussian_filter(votes.view(VOTE_RES, VOTE_RES, VOTE_RES).cpu().numpy(), 1.0)
    p = pts[int(vol.argmax())]
    support = sum(1 for cam in cams if pick_box(cam, cands.get(cam.name) or [], p) is not None) / voters
    return p, support


def pick_box(cam: Cam, c: list, p: torch.Tensor) -> list[float] | None:
    """p의 투영을 포함하는 후보 중 점수가 가장 높은 상자."""
    u, v, front, inf = cam.project(p[None])
    if not bool(inf[0]):
        return None
    u, v = float(u[0]), float(v[0])
    for s, x0, y0, x1, y1 in c:  # 점수 내림차순
        if x0 <= u <= x1 and y0 <= v <= y1:
            return [x0, y0, x1, y1]
    return None


def low_coords(cam: Cam, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """원본 픽셀 → SAM 저해상도 마스크(256) 좌표."""
    k = cam.scale * SAM_LOW / SAM_SIZE
    return (u * k).long().clamp(0, SAM_LOW - 1), (v * k).long().clamp(0, SAM_LOW - 1)


def carve_hull(cams: list[Cam], masks: dict, center: torch.Tensor, half: float) -> tuple[torch.Tensor | None, float]:
    """마스크 합의 hull (center를 포함하거나 가장 가까운 성분)의 복셀 중심 [N,3]과 복셀 크기."""
    pts, voxel = grid_points(center, half, HULL_RES)
    inside = torch.zeros(len(pts), device=DEV)
    seen = torch.zeros(len(pts), device=DEV)
    for cam in cams:
        m = masks.get(cam.name)
        if m is None:
            continue
        u, v, _, inf = cam.project(pts)
        lu, lv = low_coords(cam, u, v)
        md = F.max_pool2d(m[None, None].float(), 3, 1, 1)[0, 0] > 0   # 경계 1픽셀(저해상도) 허용
        inside += (md[lv, lu] & inf).float()
        seen += inf.float()
    n = len([1 for cam in cams if masks.get(cam.name) is not None])
    occ = (seen >= max(5, 0.3 * n)) & (inside >= HULL_RATIO * seen)
    vol = occ.view(HULL_RES, HULL_RES, HULL_RES).cpu().numpy()
    lab, k = ndimage.label(vol)
    if k == 0:
        return None, voxel
    c = HULL_RES // 2
    if lab[c, c, c] == 0:
        sizes = ndimage.sum(vol, lab, index=np.arange(1, k + 1))
        keep = int(np.argmax(sizes)) + 1
    else:
        keep = lab[c, c, c]
    return pts[torch.from_numpy((lab == keep).ravel()).to(DEV)], voxel


def hull_view(cam: Cam, hull: torch.Tensor, voxel: float) -> tuple[list[float] | None, torch.Tensor | None]:
    """hull 투영: (원본 픽셀 상자 또는 None, 저해상도 제한 마스크 [256,256] 또는 None).

    제한 마스크는 투영의 볼록 껍질을 CLIP_MARGIN만큼 넓힌 것이다. 실루엣 자체로 자르면, 다른 뷰에서
    의자·손에 가려 hull이 깎인 부분(뒤꿈치 등)이 멀쩡한 마스크에서도 구멍으로 뚫린다."""
    u, v, front, inf = cam.project(hull)
    if inf.sum() < 0.05 * len(hull) or front.sum() < 10:
        return None, None
    k = cam.scale * SAM_LOW / SAM_SIZE
    pts = torch.stack([u[front], v[front]], 1) * k
    poly = cv2.convexHull(pts.clamp(-SAM_LOW, 2 * SAM_LOW).cpu().numpy().astype(np.float32))
    clip = np.zeros((SAM_LOW, SAM_LOW), np.uint8)
    cv2.fillConvexPoly(clip, np.round(poly).astype(np.int32), 1)
    r = 2 * round(CLIP_MARGIN * SAM_LOW) + 1
    clip = cv2.dilate(clip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    pad = 0.04 * max(cam.w, cam.h)
    uf, vf = u[front], v[front]
    x0, y0 = max(0.0, float(uf.min()) - pad), max(0.0, float(vf.min()) - pad)
    x1, y1 = min(cam.w - 1.0, float(uf.max()) + pad), min(cam.h - 1.0, float(vf.max()) + pad)
    clip = torch.from_numpy(clip).to(DEV).float()
    if (x1 - x0) * (y1 - y0) < 0.005 * cam.w * cam.h:
        return None, clip
    return [x0, y0, x1, y1], clip


def main() -> int:
    src, out, det_id, sam_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    poses_file = out / "poses.json"
    t0 = time.time()
    det, sam = Detector(det_id), Sam(sam_id)
    lap = {"load": time.time() - t0}
    print(f"models on {DEV}: {lap['load']:.1f}s", flush=True)

    # ---- 1. 후보 상자 + SAM 임베딩 (포즈 없이) ----
    t = time.time()
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    cands, embs, sizes = {}, {}, {}
    with ThreadPoolExecutor(4) as io:
        batch = []

        def flush():
            if not batch:
                return
            x = torch.from_numpy(np.stack([b[1] for b in batch])).to(DEV).permute(0, 3, 1, 2).float()
            for (p, rgb), c, e in zip(batch, det(x), sam.encode(x)):
                cands[p.name], embs[p.name], sizes[p.name] = c, e, rgb.shape[:2]
            batch.clear()

        for p, rgb in io.map(lambda p: (p, imread(p)), files):
            if batch and (rgb.shape != batch[0][1].shape or len(batch) == 4):
                flush()
            batch.append((p, rgb))
        flush()
    lap["detect_encode"] = time.time() - t
    (out / "candidates.json").write_text(json.dumps(cands), encoding="utf-8")
    print(f"candidates {sum(1 for c in cands.values() if c)} / {len(files)}: {lap['detect_encode']:.1f}s", flush=True)

    # ---- 2. 포즈 대기 ----
    t = time.time()
    while not poses_file.is_file():
        time.sleep(0.05)
        if time.time() - t > 900:
            print("poses.json 대기 시간 초과", flush=True)
            return 1
    lap["wait_poses"] = time.time() - t
    t = time.time()
    job = json.loads(poses_file.read_text(encoding="utf-8"))
    cams = [Cam(d) for d in job["cameras"] if d["name"] in embs]
    center = torch.tensor(job["center"], device=DEV, dtype=torch.float32)
    half = GRID_HALF * float(job["distance"])
    stats = {"images": len(files), "registered": len(cams), "with_candidates": sum(1 for c in cams if cands.get(c.name))}

    # ---- 3. 3D 합의 → 상자 → 마스크 → hull → 보정 ----
    p, support = consensus_point(cams, cands, center, half)
    stats["support"] = round(support, 3)
    if p is None or support < MIN_SUPPORT:
        print(f"발 후보의 3D 합의 없음 (지지율 {support:.2f})", flush=True)
        (out / "seg_stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return EXIT_NO_CONSENSUS

    def decode(names: list[str], boxes: list[list[float]]) -> dict:
        if not names:
            return {}
        e = torch.stack([embs[n] for n in names])
        sc = torch.tensor([by_name[n].scale for n in names], device=DEV)
        bx = torch.tensor(boxes, device=DEV, dtype=torch.float32)
        anchor = []
        for n, b in zip(names, boxes):   # 발 중심의 투영. 화면 밖이면 상자 중심
            u, v, _, inf = by_name[n].project(p[None])
            inside = bool(inf[0]) and b[0] <= float(u[0]) <= b[2] and b[1] <= float(v[0]) <= b[3]
            anchor.append([float(u[0]), float(v[0])] if inside else [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        logits = sam.decode(e, bx, sc, torch.tensor(anchor, device=DEV, dtype=torch.float32))
        return dict(zip(names, logits))

    by_name = {c.name: c for c in cams}
    boxes = {c.name: pick_box(c, cands.get(c.name) or [], p) for c in cams}
    picked = [n for n, b in boxes.items() if b is not None]
    logits = decode(picked, [boxes[n] for n in picked])
    hull, voxel = carve_hull(cams, {n: l > 0 for n, l in logits.items()}, p, half)
    stats.update(picked=len(picked), reboxed=0, no_mask=0)
    clips = {}
    if hull is None:
        print("마스크 합의 hull이 비어 hull 보정을 건너뜁니다", flush=True)
    else:
        ext = (hull.amax(0) - hull.amin(0)) / float(job["distance"])
        stats["hull_extent_over_distance"] = [round(float(e), 3) for e in ext]
        redo = {}
        for c in cams:
            hb, clip = hull_view(c, hull, voxel)
            if clip is not None:
                clips[c.name] = clip
            if hb is not None and boxes[c.name] is None:   # 검출 상자가 있는 뷰는 그대로 둔다 (hull은 가림 때문에 작을 수 있다)
                redo[c.name] = hb
        logits.update(decode(list(redo), list(redo.values())))
        boxes.update(redo)
        stats["reboxed"] = len(redo)
    lap["consensus"] = time.time() - t

    # ---- 4. 저장 ----
    t = time.time()

    def save(name: str, prob: np.ndarray):
        cv2.imencode(".png", prob)[1].tofile(str(out / f"{name}.png"))

    with ThreadPoolExecutor(8) as io:
        for c in cams:
            l = logits.get(c.name)
            if l is None:
                stats["no_mask"] += 1
                continue
            h, w = round(c.h * c.scale), round(c.w * c.scale)
            m = F.interpolate(l[None, None], (SAM_SIZE, SAM_SIZE), mode="bilinear", align_corners=False)
            prob = torch.sigmoid(F.interpolate(m[..., :h, :w], (c.h, c.w), mode="bilinear", align_corners=False))[0, 0]
            if c.name in clips:
                k = F.interpolate(clips[c.name][None, None], (SAM_SIZE, SAM_SIZE), mode="bilinear", align_corners=False)
                prob = prob * F.interpolate(k[..., :h, :w], (c.h, c.w), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
            io.submit(save, c.name, (prob * 255).round().byte().cpu().numpy())
    lap["save"] = time.time() - t
    (out / "boxes.json").write_text(json.dumps({n: b for n, b in boxes.items() if b is not None}), encoding="utf-8")
    stats["center"] = [float(v) for v in p]
    stats["sec"] = {k: round(v, 1) for k, v in lap.items()}
    stats["sec"]["total"] = round(time.time() - t0, 1)
    stats["vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    (out / "seg_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"masks {stats['registered'] - stats['no_mask']} / {stats['registered']} "
          f"(picked {stats['picked']}, reboxed {stats['reboxed']}, support {support:.2f}): {stats['sec']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
