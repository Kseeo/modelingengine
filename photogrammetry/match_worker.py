"""학습 매칭 워커 (별도 파이썬, GPU): 사진 폴더 → 물체 마스크 + DISK 특징 + LightGlue 대응점 후보.

python match_worker.py <job.json>

앱으로 찍은 사진은 이웃 사진의 각도 차가 14~22°로(영상 프레임은 6~8°) 커서 SIFT로는 발 위 대응점이 드물고,
발등 쪽 사진과 발바닥 쪽 사진은 배경도 다르다. 학습 특징(DISK)과 학습 매칭(LightGlue)은 이 간격에서도 발 위 대응점을 찾는다.

그런데 들고 찍는 발은 방에 대해 조금씩 움직여, 발 위 대응점과 배경 대응점이 서로 다른 카메라 움직임을 가리키는 촬영이 있다.
배경까지 다 쓰면 그런 촬영에서 발이 복원되지 않고, 발 위 대응점만 쓰면 발이 작게 찍힌 사진들이 이어지지 않는다.
어느 쪽이 옳은지는 촬영마다 다르므로 여기서는 후보를 둘 다 만들고, 고르는 일은 photomatch.py가 카메라를 복원한 뒤에 한다.

  all   대응점 전부. 거르는 일은 COLMAP의 기하 검증에 맡긴다 (여기서 F 행렬로 미리 거르면 바닥이 화면을 채운 쌍에서
        평면에 맞는 엉뚱한 F가 발 위 대응점을 지워, 그런 촬영 두 건의 복원이 무너졌다)
  foot  쌍마다 발 위 대응점으로 F를 세우고 배경은 그와 맞는 것만. 발 위 대응점이 모자란 쌍은 촬영 순서가 가까울 때만 남긴다

출력 (out_dir): masks/<이미지>.png, keypoints.npz (names, count, xy), matches_<후보>.npz (pair, count, idx), match_stats.json.
COLMAP 데이터베이스에 넣는 일은 photomatch.py가 한다.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

MASK_MIN_AREA = 0.005   # 마스크가 화면의 이 비율보다 작으면 물체를 못 찾은 사진으로 본다 (특징을 화면 전체에서 뽑는다)
MASK_GROW = 21          # 발 위 특징을 고를 때 마스크를 이만큼 넓힌다 (특징을 뽑는 해상도의 화소). 윤곽 위 특징을 살린다
F_THRESH = 2.0          # F 행렬 인라이어 문턱 (원본 해상도 화소)
FOOT_MIN_MATCHES = 30   # 발 위 대응점이 이보다 적은 쌍은 발 기준 F를 세우지 않는다
FOOT_MIN_INLIERS = 20
BACK_MIN_MATCHES = 20   # 발 기준 F와 맞는 배경 대응점이 이만큼 있으면 함께 다시 맞춰 본다
BACK_KEEP_FOOT = 0.8    # 다시 맞춘 F에 발 위 인라이어가 이 비율 넘게 남아야 배경과 발이 같은 움직임이다
NEAR_IN_TIME = 2        # 발 위 대응점이 모자란 쌍은 촬영 순서가 이 안일 때만 남긴다 (그 사이에는 발이 거의 안 움직인다)


def _trust_certifi() -> None:
    """가중치를 처음 내려받을 때 Windows 인증서 저장소 오류(ASN1)가 나는 PC가 있다 → certifi 인증서 묶음을 쓴다."""
    try:
        import ssl

        import certifi
    except ImportError:
        return
    ssl._create_default_https_context = lambda *a, **k: ssl.create_default_context(cafile=certifi.where())


def _read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def object_masks(files: list[Path], out: Path, model_name: str, size: int, dev: str) -> dict[str, np.ndarray]:
    """BiRefNet 돌출 물체 마스크 (uint8, 원본 해상도). 발과 함께 다리·사람이 들어올 수 있다."""
    from transformers import AutoModelForImageSegmentation

    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(model_name, trust_remote_code=True).to(dev, dtype).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    masks = {}

    def save(name: str, mask: np.ndarray) -> None:
        cv2.imencode(".png", mask)[1].tofile(str(out / f"{name}.png"))

    with ThreadPoolExecutor(4) as io:
        for p, rgb in zip(files, io.map(_read_rgb, files)):
            h, w = rgb.shape[:2]
            x = torch.from_numpy(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)).to(dev)
            x = x.permute(2, 0, 1)[None].float() / 255
            with torch.no_grad():
                prob = model(((x - mean) / std).to(dtype))[-1].sigmoid()[0, 0].float().cpu().numpy()
            masks[p.name] = (cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) * 255).astype(np.uint8)
            io.submit(save, p.name, masks[p.name])
    del model
    return masks


def extract(files: list[Path], masks: dict[str, np.ndarray], side: int, k_foot: int, k_back: int, dev: str):
    """DISK 특징. 사진마다 (특징 위치·기술자·영상 크기[특징 해상도], 원본 해상도 위치, 발 위 여부).

    점수 높은 순으로만 뽑으면 무늬 많은 배경이 다 가져가므로, 마스크 안에서 k_foot개와 밖에서 k_back개를 따로 뽑는다.
    마스크 안 특징이 모자라면 남는 몫의 절반을 배경에 준다."""
    import kornia.feature as KF

    disk = KF.DISK.from_pretrained("depth").to(dev).eval()
    feats, pix, on_foot = [], [], []
    with torch.no_grad():
        for p in files:
            rgb = _read_rgb(p)
            h, w = rgb.shape[:2]
            s = side / max(h, w)
            small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(small).to(dev).permute(2, 0, 1)[None].float() / 255
            f = disk(t, n=3 * (k_foot + k_back), pad_if_not_divisible=True)[0]
            xy = f.keypoints.round().long()
            mask = masks.get(p.name)
            if mask is None or (mask > 127).mean() < MASK_MIN_AREA:
                inside = torch.zeros(len(xy), dtype=torch.bool, device=dev)
            else:
                m = cv2.resize(mask, (t.shape[3], t.shape[2]), interpolation=cv2.INTER_AREA)
                m = torch.from_numpy(cv2.dilate(m, np.ones((MASK_GROW, MASK_GROW), np.uint8)) > 127).to(dev)
                inside = m[xy[:, 1].clamp(0, t.shape[2] - 1), xy[:, 0].clamp(0, t.shape[3] - 1)]
            score = f.detection_scores
            a, b = torch.where(inside)[0], torch.where(~inside)[0]
            a = a[torch.argsort(score[a], descending=True)[:k_foot]]
            b = b[torch.argsort(score[b], descending=True)[:k_back + (k_foot - len(a)) // 2]]
            keep = torch.cat([a, b])
            feats.append((f.keypoints[keep], f.descriptors[keep],
                          torch.tensor([[t.shape[3], t.shape[2]]], device=dev).float()))
            pix.append(((f.keypoints[keep] + 0.5) / s).cpu().numpy().astype(np.float64))   # 화소 가운데 = (정수 + 0.5), COLMAP 기준
            on_foot.append(np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)])
    del disk
    return feats, pix, on_foot


def match_all_pairs(feats: list, dev: str, min_matches: int) -> list[tuple[int, int, np.ndarray]]:
    """LightGlue로 모든 쌍을 맞춘다. [(i, j, 대응점 색인 (M, 2))], 대응점이 min_matches 미만인 쌍은 뺀다."""
    import kornia.feature as KF

    lg = KF.LightGlue("disk").to(dev).eval()
    pairs = []
    with torch.no_grad():
        for i in range(len(feats)):
            a = {"keypoints": feats[i][0][None], "descriptors": feats[i][1][None], "image_size": feats[i][2]}
            for j in range(i + 1, len(feats)):
                b = {"keypoints": feats[j][0][None], "descriptors": feats[j][1][None], "image_size": feats[j][2]}
                m = lg({"image0": a, "image1": b})["matches"][0].cpu().numpy().astype(np.int32)
                if len(m) >= min_matches:
                    pairs.append((i, j, m))
    return pairs


def _fundamental(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    if len(a) < 8:
        return None
    f, _ = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, F_THRESH, 0.999, 2000)
    return f if f is not None and f.shape == (3, 3) else None


def _sampson(f: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """대응점의 Sampson 거리 제곱 (화소²)."""
    a1, b1 = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    fa, fb = a1 @ f.T, b1 @ f
    return (b1 * fa).sum(1) ** 2 / (fa[:, 0] ** 2 + fa[:, 1] ** 2 + fb[:, 0] ** 2 + fb[:, 1] ** 2 + 1e-12)


def keep_all(a: np.ndarray, b: np.ndarray, foot: np.ndarray, gap: int, count: dict) -> np.ndarray:
    """대응점 전부. 발이 방에 대해 움직였으면 COLMAP 검증에서 수가 많은 배경 쪽이 남는다."""
    return np.ones(len(a), bool)


def keep_foot(a: np.ndarray, b: np.ndarray, foot: np.ndarray, gap: int, count: dict) -> np.ndarray:
    """발 위 대응점(foot)으로 세운 F에 맞는 대응점. gap = 두 사진의 촬영 순서 차."""
    thr = F_THRESH ** 2
    if foot.sum() >= FOOT_MIN_MATCHES:
        f = _fundamental(a[foot], b[foot])
        d = None if f is None else _sampson(f, a, b)
        if d is not None and (foot & (d < thr)).sum() >= FOOT_MIN_INLIERS:
            seed, near = foot & (d < thr), d < 4 * thr
            if (near & ~foot).sum() >= BACK_MIN_MATCHES:
                # 배경이 발 기준 움직임과 맞는다 → 함께 다시 맞추면 더 정확하다. 발 위 인라이어가 떨어져 나가면 되돌린다
                f2 = _fundamental(a[near], b[near])
                d2 = None if f2 is None else _sampson(f2, a, b)
                if d2 is not None and (seed & (d2 < thr)).sum() >= BACK_KEEP_FOOT * seed.sum():
                    count["joint"] += 1
                    return d2 < thr
            count["foot"] += 1
            return (foot & (d < 2.25 * thr)) | (d < thr)
    if gap <= NEAR_IN_TIME:
        count["near"] += 1
        return np.ones(len(a), bool)
    count["dropped"] += 1
    return np.zeros(len(a), bool)


CANDIDATES = {"all": keep_all, "foot": keep_foot}


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    src, out = Path(job["images_dir"]), Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    names = [p.name for p in files]
    sec, t = {}, time.time()

    def lap(name: str) -> None:
        nonlocal t
        sec[name] = round(time.time() - t, 1)
        t = time.time()
        print(f"{name}: {sec[name]}s", flush=True)

    _trust_certifi()
    # 모든 쌍을 맞추므로 매칭 시간이 사진 수의 제곱으로 는다 → 사진이 많으면 사진당 특징 수를 줄여 전체 양을 비슷하게 둔다
    scale = max(min(1.0, job["k_photos"] / max(len(files), 1)), 0.5)
    k_foot, k_back = round(job["k_foot"] * scale), round(job["k_back"] * scale)
    masks = object_masks(files, out / "masks", job["seg_model"], job["seg_size"], dev)
    lap("masks")
    feats, pix, on_foot = extract(files, masks, job["side"], k_foot, k_back, dev)
    lap("extract")
    pairs = match_all_pairs(feats, dev, job["min_matches"])
    lap("match")
    np.savez(out / "keypoints.npz", names=np.array(names), count=np.array([len(k) for k in pix]),
             xy=np.concatenate(pix).astype(np.float32))
    stats = {"images": len(files), "features_per_image": [k_foot, k_back], "pairs_matched": len(pairs),
             "foot_features_median": int(np.median([f.sum() for f in on_foot])),
             "foot_features_min": int(min(f.sum() for f in on_foot)), "candidates": {}}
    for cand, keep in CANDIDATES.items():
        count = {"joint": 0, "foot": 0, "near": 0, "dropped": 0}
        pair, idx = [], [np.zeros((0, 2), np.int32)]
        for i, j, m in pairs:
            k = keep(pix[i][m[:, 0]], pix[j][m[:, 1]], on_foot[i][m[:, 0]] & on_foot[j][m[:, 1]], j - i, count)
            if k.sum() >= job["min_matches"]:
                pair.append((i, j))
                idx.append(m[k])
        np.savez(out / f"matches_{cand}.npz", pair=np.array(pair, np.int32).reshape(-1, 2),
                 count=np.array([len(m) for m in idx[1:]], np.int64), idx=np.concatenate(idx).astype(np.uint32))
        stats["candidates"][cand] = {"pairs": len(pair), **({k: v for k, v in count.items() if v} if cand == "foot" else {})}
    lap("filter")
    stats["sec"] = sec
    (out / "match_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"done: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
