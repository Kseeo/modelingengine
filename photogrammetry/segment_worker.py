"""BiRefNet 분할 워커 (별도 파이썬에서 실행): 이미지 폴더 → 확률 마스크 PNG.

python segment_worker.py <images_dir> <out_dir> <model> <size> [crop_pad] [crop_max_frac]

crop_pad > 0이면 2단계 분할:
  1) 전체 이미지 분할 → 작은 잡음 성분 제거 → 발 영역 bbox
  2) bbox를 정사각형으로 넓혀 잘라 원본 해상도로 다시 분할 → 원래 위치에 붙여 넣기
bbox가 이미지의 crop_max_frac 이상이면 1단계 결과를 그대로 쓴다 (잘라도 해상도 이득이 없음).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageSegmentation

MIN_COMPONENT = 0.1   # 가장 큰 성분 대비 이 비율 미만인 성분은 잡음으로 제거


def keep_main_components(prob: np.ndarray) -> np.ndarray:
    """이진화 후 작은 성분을 지운 확률 마스크 (큰 성분 주변의 부드러운 경계는 유지)."""
    binary = (prob >= 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 2:
        return prob
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= MIN_COMPONENT * areas.max()) + 1
    region = cv2.dilate(np.isin(labels, keep).astype(np.uint8), np.ones((15, 15), np.uint8))
    return prob * region


def square_box(prob: np.ndarray, pad: float) -> tuple[int, int, int] | None:
    """마스크 bbox를 pad만큼 넓힌 정사각형 (x0, y0, side). 이미지 밖으로 나갈 수 있음."""
    ys, xs = np.nonzero(prob >= 0.5)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(round(side))
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def main() -> int:
    src, out, model_name, size = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    crop_pad = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    crop_max_frac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.6
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(model_name, trust_remote_code=True)
    model = model.to(dev, dtype).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    print(f"model {model_name} on {dev}: {time.time() - t0:.1f}s", flush=True)

    def infer(rgb: np.ndarray) -> np.ndarray:
        """RGB(H, W, 3) uint8 → 같은 크기 확률 (float32)."""
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA if min(h, w) > size else cv2.INTER_LINEAR)
        x = torch.from_numpy(x).to(dev).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            prob = model(((x - mean) / std).to(dtype))[-1].sigmoid()[0, 0].float().cpu().numpy()
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)

    def load(p: Path):
        return p, np.asarray(Image.open(p).convert("RGB"))

    def save(p: Path, prob: np.ndarray):
        Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).save(out / f"{p.name}.png")

    stats = {"images": 0, "refined": 0, "crop_fracs": []}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    with ThreadPoolExecutor(4) as io:  # 디코딩·저장을 추론과 겹침
        for p, rgb in io.map(load, files):
            stats["images"] += 1
            prob = infer(rgb)
            if crop_pad > 0:
                prob = keep_main_components(prob)
                box = square_box(prob, crop_pad)
                h, w = prob.shape
                if box is not None:
                    x0, y0, side = box
                    frac = side * side / (h * w)
                    stats["crop_fracs"].append(round(frac, 3))
                    if frac < crop_max_frac:
                        # 이미지 밖은 가장자리 복제로 채워 정사각형 유지 (비율 왜곡 없음)
                        pl, pt = max(0, -x0), max(0, -y0)
                        pr, pb = max(0, x0 + side - w), max(0, y0 + side - h)
                        padded = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
                        crop = padded[y0 + pt:y0 + pt + side, x0 + pl:x0 + pl + side]
                        fine = keep_main_components(infer(np.ascontiguousarray(crop)))
                        merged = np.zeros_like(prob)
                        cx0, cy0 = max(0, x0), max(0, y0)
                        cx1, cy1 = min(w, x0 + side), min(h, y0 + side)
                        merged[cy0:cy1, cx0:cx1] = fine[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
                        prob = merged
                        stats["refined"] += 1
            io.submit(save, p, prob)
    fr = stats.pop("crop_fracs")
    if fr:
        stats["crop_frac_median"] = float(np.median(fr))
    stats["sec"] = round(time.time() - t0, 1)
    (out / "seg_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"masks {stats['images']} (crop refined {stats['refined']}): {stats['sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
