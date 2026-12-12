"""Export a depth field, or infer a replacement from local weights and local footage."""

import argparse
from pathlib import Path
import sys
import os
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studio.paths import calibrated, group, OVERRIDES
from studio.media import frames


def predictor(weights):
    if not weights.is_dir():
        raise ValueError("Supply a local Depth Anything V2 Small directory.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import DepthAnythingForDepthEstimation

    torch.set_num_threads(4)
    model = DepthAnythingForDepthEstimation.from_pretrained(
        weights, local_files_only=True, use_safetensors=True
    ).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(n, image):
        # Pair a neutral observation with a mirrored exposure that lifts shadow detail.
        kind = group(n)
        size = (840, 630) if kind.startswith("row") else (672, 504)
        rgb = cv.resize(image, size, interpolation=cv.INTER_AREA)
        gamma = 0.68 if kind == "portraits" else 0.73
        mirrored = np.uint8(255 * (rgb[:, ::-1] / 255.0) ** gamma)
        x = torch.from_numpy(np.stack([rgb, mirrored])).permute(0, 3, 1, 2).float() / 255.0
        d = model(pixel_values=(x - mean) / std).predicted_depth.numpy()
        lo, hi = np.percentile(d, [0.4, 99.6], axis=(1, 2), keepdims=True)
        d = np.float32(np.clip((d - lo) / np.maximum(hi - lo, 0.01), 0, 1.07))
        if kind == "portraits":
            return 0.5 * (d[0] + d[1, :, ::-1])
        # Preserve the scale assumed by the shot's foreground and occlusion thresholds.
        z = cv.resize(0.5 * (d[0] + d[1, :, ::-1]), (720, 540), interpolation=cv.INTER_CUBIC)
        base = calibrated(n)
        lo, hi = np.percentile(z, [4, 96])
        a, b = np.percentile(base, [4, 96])
        return np.float32(np.clip(a + (z - lo) * (b - a) / max(0.001, hi - lo), 0, 1.1))

    return predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", nargs="+", type=int)
    p.add_argument("--source", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--replace", action="store_true", help="Overwrite local frame overrides.")
    args = p.parse_args()
    if bool(args.source) != bool(args.weights):
        p.error("Supply both --source and --weights for inference.")
    OVERRIDES.mkdir(exist_ok=True, parents=True)
    for n in args.frames:
        if group(n) == "stage":
            p.error(f"{n} uses native geometry. Choose a portrait, audience or runner frame.")
        if not args.replace and (OVERRIDES / f"{n:04}.npy").exists():
            p.error(f"{n} already has an override. Use --replace to overwrite it.")
    predict = predictor(args.weights) if args.weights else None
    for n in args.frames:
        dest = OVERRIDES / f"{n:04}.npy"
        if predict:
            _, rgb = next(frames(args.source.resolve(), n, n + 1))
            z = predict(n, rgb)
        else:
            z = calibrated(n)
        np.save(dest, z, allow_pickle=False)
        thumb = np.uint8(np.clip(z * 255, 0, 255))
        cv.imwrite(str(dest.with_suffix(".png")), cv.applyColorMap(thumb, cv.COLORMAP_INFERNO))
        print(dest)


if __name__ == "__main__":
    main()
