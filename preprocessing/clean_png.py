#!/usr/bin/env python3
# coding: utf-8

"""
Clean Vesuvius PNG dataset with multi-threading (16 workers):
- Classify images/masks based on black pixel ratio.
- Does NOT modify original directories.
- Outputs (preserve original folder structure):
      <output>/vesuvius_processed/images/<case>/<view>/*.png
      <output>/vesuvius_processed/labels/<case>/<view>/*.png

      <output>/bad/images/<case>/<view>/*.png
      <output>/bad/labels/<case>/<view>/*.png
"""

import os
import argparse
from tqdm import tqdm
import cv2
import numpy as np
from pathlib import Path
import shutil
from concurrent.futures import ThreadPoolExecutor


def is_mostly_black(img_path, thresh=0.9):
    """Check if PNG image has more than thresh (default 90%) black pixels."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True  # unreadable counts as bad
    total = img.size
    black = np.sum(img == 0)
    return (black / total) > thresh


def process_single(img_path, images_root, labels_root,
                   out_good_img, out_good_lbl,
                   out_bad_img, out_bad_lbl,
                   thresh):
    """
    Process one (image, mask) pair.

    Output directories include:
        good/images/...   good/labels/...
        bad/images/...    bad/labels/...
    """
    img_path = Path(img_path)
    rel = img_path.relative_to(images_root)
    mask_path = labels_root / rel

    # missing mask → send to bad
    if not mask_path.exists():
        dst_img = out_bad_img / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(img_path, dst_img)
        return

    # evaluate image + mask
    img_black = is_mostly_black(img_path, thresh)
    mask_black = is_mostly_black(mask_path, thresh)

    # destination: good or bad
    if img_black or mask_black:
        dst_img_root = out_bad_img
        dst_lbl_root = out_bad_lbl
    else:
        dst_img_root = out_good_img
        dst_lbl_root = out_good_lbl

    # full output paths
    dst_img = dst_img_root / rel
    dst_lbl = dst_lbl_root / rel

    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy(img_path, dst_img)
    shutil.copy(mask_path, dst_lbl)


def clean_pngs(root_path, output_path, thresh=0.9, workers=16):
    """Multi-threaded cleaning with preserved directory structure."""
    root = Path(root_path)
    images_root = root / "images"
    labels_root = root / "labels"

    # output folder structure
    out_good_img = Path(output_path) / "vesuvius_processed" / "images"
    out_good_lbl = Path(output_path) / "vesuvius_processed" / "labels"
    out_bad_img = Path(output_path) / "bad" / "images"
    out_bad_lbl = Path(output_path) / "bad" / "labels"

    for p in [out_good_img, out_good_lbl, out_bad_img, out_bad_lbl]:
        p.mkdir(parents=True, exist_ok=True)

    # collect image files
    image_files = list(images_root.rglob("*.png"))
    print(f"Found {len(image_files)} PNG images.")

    # multi-thread process
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(tqdm(
            ex.map(
                process_single,
                image_files,
                [images_root] * len(image_files),
                [labels_root] * len(image_files),
                [out_good_img] * len(image_files),
                [out_good_lbl] * len(image_files),
                [out_bad_img] * len(image_files),
                [out_bad_lbl] * len(image_files),
                [thresh] * len(image_files),
            ),
            total=len(image_files),
            desc=f"Processing ({workers} threads)"
        ))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean Vesuvius PNG dataset (16-thread parallel)"
    )
    parser.add_argument("--root", type=str, default="./vespng_raw",
                        help="Path to vesuvius/vespng_raw (must contain images/ and labels/)")
    parser.add_argument("--output", type=str, default="./vespng_cleaned",
                        help="Output folder root")
    parser.add_argument("--thresh", type=float, default=0.9,
                        help="Black pixel threshold (default=0.9)")
    parser.add_argument("--workers", type=int, default=32,
                        help="Number of threads (default=16)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    clean_pngs(args.root, args.output, args.thresh, args.workers)
