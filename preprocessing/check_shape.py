import os
import nibabel as nib  # 支持 nii/nifti
import numpy as np

images_dir = "/mnt/raid/zanzhuheng/working/vesuvius/ves_nii/s1.0_1.0_1.0/images"
labels_dir = "/mnt/raid/zanzhuheng/working/vesuvius/ves_nii/s1.0_1.0_1.0/labels"

images_files = sorted(os.listdir(images_dir))
labels_files = sorted(os.listdir(labels_dir))

mismatch_list = []

for img_file in images_files:
    img_path = os.path.join(images_dir, img_file)
    label_path = os.path.join(labels_dir, img_file.replace("image", "label")) 
    
    if not os.path.exists(label_path):
        print(f"⚠️ Label missing for {img_file}")
        continue
    
    img = nib.load(img_path).get_fdata()
    lbl = nib.load(label_path).get_fdata()
    
    if img.shape != lbl.shape:
        mismatch_list.append((img_file, img.shape, lbl.shape))

if mismatch_list:
    print("❌ Found mismatched shapes:")
    for fname, ishape, lshape in mismatch_list:
        print(f"{fname}: image {ishape}, label {lshape}")
else:
    print("✅ All image and label shapes match!")
