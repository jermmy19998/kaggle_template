#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import nibabel as nib
import tifffile
from tqdm import tqdm


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def extract_spacing_from_tiff(path):
    try:
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            xres = tags.get("XResolution")
            yres = tags.get("YResolution")
            if xres and yres:
                spacing_x = float(xres.value[1]) / float(xres.value[0])
                spacing_y = float(yres.value[1]) / float(yres.value[0])
                spacing = [spacing_x, spacing_y, 1.0]
            else:
                spacing = [1.0, 1.0, 1.0]
    except Exception:
        spacing = [1.0, 1.0, 1.0]
    return spacing


def save_nifti(vol, spacing, out_path):
    affine = np.diag(list(spacing) + [1])
    nii = nib.Nifti1Image(vol.astype(np.float32), affine)
    nib.save(nii, out_path)


def spacing_to_str(spacing):
    return f"s{spacing[0]}_{spacing[1]}_{spacing[2]}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", type=str, default="./data/train_images")
    parser.add_argument("--labels_dir", type=str, default="./data/train_labels")
    parser.add_argument("--output_dir", type=str, default="./ves_nii")
    parser.add_argument("--spacing", nargs=3, type=float, default=None)
    args = parser.parse_args()

    image_files = sorted([f for f in os.listdir(args.images_dir) if f.endswith((".tif", ".tiff"))])
    print(f"Found {len(image_files)} TIFF volumes")

    for fname in tqdm(image_files, desc="Converting TIFF → NIfTI"):
        vol_id = os.path.splitext(fname)[0]
        img_path = os.path.join(args.images_dir, fname)
        img_vol = tifffile.imread(img_path)

        spacing = args.spacing if args.spacing else extract_spacing_from_tiff(img_path)
        spacing_tag = spacing_to_str(spacing)

        base_out = os.path.join(args.output_dir, spacing_tag)
        img_out_dir = os.path.join(base_out, "images")
        lbl_out_dir = os.path.join(base_out, "labels")
        ensure_dir(img_out_dir)
        ensure_dir(lbl_out_dir)

        img_out_path = os.path.join(img_out_dir, f"{vol_id}_image.nii.gz")
        save_nifti(img_vol, spacing, img_out_path)

        lbl_path = os.path.join(args.labels_dir, fname)
        if os.path.exists(lbl_path):
            lbl_vol = tifffile.imread(lbl_path)
            lbl_out_path = os.path.join(lbl_out_dir, f"{vol_id}_label.nii.gz")
            save_nifti(lbl_vol, spacing, lbl_out_path)

    print("All TIFF volumes converted to NIfTI!")


if __name__ == "__main__":
    main()
