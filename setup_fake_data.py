import os
import numpy as np
import nibabel as nib
import cv2
import argparse

def create_fake_nifti(path, shape=(64, 64, 64)):
    data = np.random.rand(*shape).astype(np.float32)
    img = nib.Nifti1Image(data, np.eye(4))
    nib.save(img, path)

def create_fake_label_nifti(path, shape=(64, 64, 64)):
    data = np.random.randint(0, 2, size=shape).astype(np.uint8)
    img = nib.Nifti1Image(data, np.eye(4))
    nib.save(img, path)

def create_fake_png(path, shape=(256, 256)):
    data = np.random.randint(0, 256, size=shape, dtype=np.uint8)
    cv2.imwrite(path, data)

def create_fake_label_png(path, shape=(256, 256)):
    # Binary mask 0 or 255 (or 1)
    data = np.random.randint(0, 2, size=shape).astype(np.uint8) * 255
    cv2.imwrite(path, data)

def create_fake_txt(path):
    # Random label 0 or 1
    with open(path, 'w') as f:
        f.write(str(np.random.randint(0, 2)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default="all", choices=["3d", "2d", "cls", "all"])
    args = parser.parse_args()

    # === 3D Data ===
    if args.type in ["3d", "all"]:
        base_dir = os.path.abspath("fake_data_3d")
        img_dir = os.path.join(base_dir, "images")
        lbl_dir = os.path.join(base_dir, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        print(f"Generating 3D fake data in {base_dir}...")
        for i in range(4):
            img_path = os.path.join(img_dir, f"sample_{i}.nii.gz")
            lbl_path = os.path.join(lbl_dir, f"sample_{i}.nii.gz")
            create_fake_nifti(img_path)
            create_fake_label_nifti(lbl_path)
            print(f"  Created 3D sample {i}")

    # === 2D Data ===
    if args.type in ["2d", "all"]:
        base_dir = os.path.abspath("fake_data_2d")
        img_dir = os.path.join(base_dir, "images")
        lbl_dir = os.path.join(base_dir, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        print(f"Generating 2D fake data in {base_dir}...")
        for i in range(4):
            img_path = os.path.join(img_dir, f"sample_{i}.png")
            lbl_path = os.path.join(lbl_dir, f"sample_{i}.png")
            create_fake_png(img_path)
            create_fake_label_png(lbl_path)
            print(f"  Created 2D sample {i}")

    # === Classification Data ===
    if args.type in ["cls", "all"]:
        base_dir = os.path.abspath("fake_data_cls")
        img_dir = os.path.join(base_dir, "images")
        lbl_dir = os.path.join(base_dir, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        print(f"Generating Classification fake data in {base_dir}...")
        for i in range(4):
            img_path = os.path.join(img_dir, f"sample_{i}.png")
            # Label as txt file
            lbl_path = os.path.join(lbl_dir, f"sample_{i}.txt")
            create_fake_png(img_path, shape=(224, 224))
            create_fake_txt(lbl_path)
            print(f"  Created Cls sample {i}")

    print("Done.")

if __name__ == "__main__":
    main()
