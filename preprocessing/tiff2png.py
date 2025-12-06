#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert 3D TIFF volumes into 2D PNG slices along three axes and save metadata.

- Each volume is read from images/labels dir
- Each slice is normalized to 0-255 and saved as 1-channel PNG
- Output directory structure:
    output_dir/images/volume_id/axial/slice_0000.png
    output_dir/images/volume_id/coronal/slice_0000.png
    output_dir/images/volume_id/sagittal/slice_0000.png
    output_dir/labels/... (similar)
- Metadata (spacing etc) saved as:
    output_dir/images/volume_id/metadata.json
    output_dir/labels/volume_id/metadata.json
"""

import os
import argparse
import json
import numpy as np
import tifffile
import imageio
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def normalize_slice(slice_2d):
    slice_norm = slice_2d.astype(np.float32)
    slice_norm -= slice_norm.min()
    if slice_norm.max() > 0:
        slice_norm /= slice_norm.max()
    return (slice_norm * 255).astype(np.uint8)

def save_slice(slice_2d, out_path):
    slice_uint8 = normalize_slice(slice_2d)
    imageio.imwrite(out_path, slice_uint8)

def export_slices_multithread(vol, out_dir, max_workers=8, prefix="axial"):
    ensure_dir(out_dir)
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        if prefix == "axial":
            slices = [(i, vol[i, :, :]) for i in range(vol.shape[0])]
        elif prefix == "coronal":
            slices = [(i, vol[:, i, :]) for i in range(vol.shape[1])]
        elif prefix == "sagittal":
            slices = [(i, vol[:, :, i]) for i in range(vol.shape[2])]
        else:
            raise ValueError(f"Unknown prefix {prefix}")

        for i, slice_2d in slices:
            out_path = os.path.join(out_dir, f"{prefix}_slice_{i:04d}.png")
            futures.append(executor.submit(save_slice, slice_2d, out_path))

        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"{prefix} slices"):
            pass

def extract_metadata(vol_path):
    """Try to read spacing and other useful metadata from TIFF."""
    metadata = {}
    try:
        with tifffile.TiffFile(vol_path) as tif:
            # Example: store shape and dtype
            metadata['shape'] = tif.series[0].shape
            metadata['dtype'] = str(tif.series[0].dtype)

            # TIFF resolution/spacing
            tags = tif.pages[0].tags
            xres = tags.get('XResolution')
            yres = tags.get('YResolution')
            resolution_unit = tags.get('ResolutionUnit')
            if xres and yres:
                metadata['spacing'] = {
                    'x': float(xres.value[1]) / float(xres.value[0]) if isinstance(xres.value, tuple) else float(xres.value),
                    'y': float(yres.value[1]) / float(yres.value[0]) if isinstance(yres.value, tuple) else float(yres.value),
                    'z': 1.0  # default if not available
                }
            else:
                metadata['spacing'] = {'x':1.0, 'y':1.0, 'z':1.0}
    except Exception as e:
        metadata['error'] = str(e)
    return metadata

def save_metadata(metadata, out_dir):
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, "metadata.json")
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=4)

def main():
    parser = argparse.ArgumentParser(description="Convert 3D TIFF to 2D PNG slices along three axes and save metadata.")
    parser.add_argument("--images_dir", type=str, default="./data/train_images")
    parser.add_argument("--labels_dir", type=str, default="./data/train_labels")
    parser.add_argument("--output_dir", type=str, default="./vespng")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_img_root = os.path.join(args.output_dir, "images")
    out_lbl_root = os.path.join(args.output_dir, "labels")
    ensure_dir(out_img_root)
    ensure_dir(out_lbl_root)

    image_files = sorted([f for f in os.listdir(args.images_dir) if f.endswith((".tiff", ".tif"))])
    print(f"Found {len(image_files)} volumes.")

    for fname in tqdm(image_files, desc="Processing volumes"):
        vol_id = os.path.splitext(fname)[0]

        # --- images ---
        img_path = os.path.join(args.images_dir, fname)
        img_vol = tifffile.imread(img_path)
        img_meta = extract_metadata(img_path)

        for prefix in ["axial", "coronal", "sagittal"]:
            out_dir = os.path.join(out_img_root, vol_id, prefix)
            export_slices_multithread(img_vol, out_dir, max_workers=args.workers, prefix=prefix)

        save_metadata(img_meta, os.path.join(out_img_root, vol_id))

        # --- labels ---
        lbl_path = os.path.join(args.labels_dir, fname)
        if os.path.exists(lbl_path):
            lbl_vol = tifffile.imread(lbl_path)
            for prefix in ["axial", "coronal", "sagittal"]:
                out_dir = os.path.join(out_lbl_root, vol_id, prefix)
                export_slices_multithread(lbl_vol, out_dir, max_workers=args.workers, prefix=prefix)
            # use same shape for labels
            lbl_meta = {'shape': lbl_vol.shape, 'dtype': str(lbl_vol.dtype)}
            save_metadata(lbl_meta, os.path.join(out_lbl_root, vol_id))

    print("All volumes processed!")

if __name__ == "__main__":
    main()
