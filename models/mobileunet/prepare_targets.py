import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEFAULT_ROOT = "/home/alexis/Desktop/synthetic-dataset/triplet_dataset"
SIZE = 256
DETAIL_SIGMA = 1.5

STABLE = [10, 151, 9, 8, 168, 6, 197, 195, 109, 67, 103, 54, 21, 338, 297, 332, 284, 251, 127, 356]
STROKE_REGION = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
                 36, 205, 206, 207, 187, 50, 101, 266, 425, 426, 427, 411, 280, 330, 92, 322, 165, 391,
                 152, 148, 176, 149, 150, 136, 172, 58, 377, 400, 378, 379, 365, 397, 288, 361, 18, 200, 199, 175,
                 2, 98, 327]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
RING3 = [8, 35, 46, 50, 52, 53, 55, 65, 111, 117, 124, 187, 194, 200, 201, 202, 204, 207, 212, 216, 265, 276,
         280, 282, 283, 285, 295, 340, 346, 353, 411, 418, 421, 422, 424, 427, 432, 436]


def load(path: Path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0


def save(path: Path, img):
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def stroke_mask(orig_lm):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(orig_lm[STROKE_REGION]).astype(np.int32)), 255)
    return cv2.GaussianBlur(mask, (0, 0), SIZE / 40).astype(np.float32) / 255.0


def outline_fade(orig_lm):
    pad = SIZE
    oval = np.round(orig_lm[FACE_OVAL] + pad).astype(np.int32)
    canvas = np.zeros((3 * SIZE, 3 * SIZE), np.uint8)
    cv2.fillPoly(canvas, [oval], 255)
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)[pad:pad + SIZE, pad:pad + SIZE]
    contour = oval.reshape(-1, 1, 2).astype(np.float32)
    band = np.median([cv2.pointPolygonTest(contour, (float(x + pad), float(y + pad)), True) for x, y in orig_lm[RING3]])
    return np.clip(dist / max(band, 1.0), 0.0, 1.0).astype(np.float32)


def main(root: str = DEFAULT_ROOT) -> None:
    root = Path(root)
    for sub in ("target_refined", "target_detail", "stroke_mask"):
        (root / sub).mkdir(exist_ok=True)

    names = sorted(p.name for p in (root / "original_cropped").glob("*.png"))
    written, skipped = 0, 0
    for i, name in enumerate(names):
        lm_file = root / "landmarks" / (Path(name).stem + ".txt")
        if not lm_file.exists():
            skipped += 1
            continue
        lm = np.loadtxt(lm_file, dtype=np.float32)
        orig_lm, lp_lm = lm[:, :2], lm[:, 2:]

        motion, _ = cv2.estimateAffinePartial2D(orig_lm[STABLE], lp_lm[STABLE], method=cv2.LMEDS)
        if motion is None:
            skipped += 1
            continue
        lp = cv2.warpAffine(load(root / "liveportrait_cropped" / name), cv2.invertAffineTransform(motion),
                            (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warp = load(root / "warped_cropped" / name)
        mask = stroke_mask(orig_lm) * outline_fade(orig_lm)
        refined = mask[..., None] * lp + (1.0 - mask[..., None]) * warp
        detail = (cv2.GaussianBlur(refined, (0, 0), DETAIL_SIGMA)
                  + (warp - cv2.GaussianBlur(warp, (0, 0), DETAIL_SIGMA)))

        save(root / "target_refined" / name, refined)
        save(root / "target_detail" / name, detail)
        Image.fromarray((mask * 255 + 0.5).astype(np.uint8)).save(root / "stroke_mask" / name)
        written += 1
        if i % 200 == 0:
            print(f"{i}/{len(names)}", flush=True)
    print(f"Wrote {written} targets to {root} ({skipped} skipped: no landmarks or no head-motion fit)")


if __name__ == "__main__":
    main(*sys.argv[1:])
