import os
import shutil
import json

print("=== Step 1: Set paths ===")

# 你的 NIfTI 转换结果
nii_root = "/mnt/raid/zanzhuheng/working/vesuvius/ves_nii/s1.0_1.0_1.0"

# nnUNet raw 数据集目录
nnunet_root = "/mnt/raid/zanzhuheng/working/vesuvius/code/nnUNet/nnunetv2/data"
out_raw = os.path.join(nnunet_root, "nnUNet_raw", "Dataset001_Vesuvius")
out_preprocess = os.path.join(nnunet_root, "nnUNet_preprocessed")
out_train_models = os.path.join(nnunet_root, "nnUNet_trained_models")

os.makedirs(nnunet_root, exist_ok=True)
os.makedirs(out_raw, exist_ok=True)
os.makedirs(out_preprocess, exist_ok=True)
os.makedirs(out_train_models, exist_ok=True)

print("NIfTI root:", nii_root)
print("Output dataset:", out_raw)

print("\n=== Step 2: Create target folders ===")
imagesTr_dir = os.path.join(out_raw, "imagesTr")
labelsTr_dir = os.path.join(out_raw, "labelsTr")
os.makedirs(imagesTr_dir, exist_ok=True)
os.makedirs(labelsTr_dir, exist_ok=True)
print("Created imagesTr and labelsTr")

print("\n=== Step 3: Gather NIfTI list ===")

img_dir = os.path.join(nii_root, "images")
images = sorted([
    f for f in os.listdir(img_dir)
    if f.endswith("_image.nii.gz")
])
print("Found image files:", len(images))

print("\n=== Step 4: Copy NIfTI images and labels ===")

for idx, fname in enumerate(images):
    case_id = fname.replace("_image.nii.gz", "")
    print(f"[{idx+1}/{len(images)}] Processing case: {case_id}")

    # --- Copy image ---
    src_img = os.path.join(nii_root, "images", fname)
    dst_img = os.path.join(imagesTr_dir, f"{case_id}_0000.nii.gz")
    shutil.copy(src_img, dst_img)
    print(f"  Copied image → {dst_img}")

    # --- Copy label ---
    src_lbl = os.path.join(nii_root, "labels", f"{case_id}_label.nii.gz")
    dst_lbl = os.path.join(labelsTr_dir, f"{case_id}.nii.gz")

    if os.path.exists(src_lbl):
        shutil.copy(src_lbl, dst_lbl)
        print(f"  Copied label → {dst_lbl}")
    else:
        print(f"  WARNING: Label not found for {case_id}, skipping")

print("\n=== Step 5: Write dataset.json ===")

dataset_json = {
    "labels": {
        "background": 0,
        "target": 1,
        "unlabel": 2
    },
    "channel_names": {
        "0": "image"
    },
    "numTraining": len(images),
    "file_ending": ".nii.gz"
}

dataset_json_path = os.path.join(out_raw, "dataset.json")
with open(dataset_json_path, "w") as f:
    json.dump(dataset_json, f, indent=4)

print("dataset.json written:", dataset_json_path)
print("\n=== All steps completed ===")
