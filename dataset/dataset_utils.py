import os
import pandas as pd
from sklearn.model_selection import KFold
from glob import glob
from typing import List, Optional

def create_dataset_df(
    images_dir: str, 
    labels_dir: str, 
    img_exts: Optional[List[str]] = None, 
    lbl_exts: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Scan directories for files and create a DataFrame matching images and labels.
    
    Args:
        images_dir: Path to images directory.
        labels_dir: Path to labels directory.
        img_exts: List of extensions to search for images (default: [.nii, .nii.gz, .png, .jpg, .tif]).
        lbl_exts: List of extensions to search for labels (default: same as img_exts).
    
    Returns:
        pd.DataFrame with "image_path" and "label_path".
    """
    if img_exts is None:
        img_exts = [".nii", ".nii.gz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy", ".npz"]
    if lbl_exts is None:
        lbl_exts = [".nii", ".nii.gz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy", ".npz", ".txt"]

    image_files = []
    for ext in img_exts:
        # Recursive search could be added if needed, but keeping flat for now to match original logic
        image_files.extend(glob(os.path.join(images_dir, f"*{ext}")))
    image_files = sorted(image_files)

    label_files = []
    for ext in lbl_exts:
        label_files.extend(glob(os.path.join(labels_dir, f"*{ext}")))
    label_files = sorted(label_files)

    # If file counts match, assume sorted order is correct pairing
    if len(image_files) != len(label_files):
        # Fallback: Try to match by filename (stem)
        # This is more robust for multi-extension scenarios
        img_dict = {os.path.splitext(os.path.basename(f))[0].split(".")[0]: f for f in image_files}
        lbl_dict = {os.path.splitext(os.path.basename(f))[0].split(".")[0]: f for f in label_files}
        
        common_keys = sorted(set(img_dict.keys()) & set(lbl_dict.keys()))
        
        if len(common_keys) == 0:
             raise ValueError(f"No matching files found between {len(image_files)} images and {len(label_files)} labels.")
        
        image_files = [img_dict[k] for k in common_keys]
        label_files = [lbl_dict[k] for k in common_keys]
        
        print(f"Warning: File count mismatch. Matched {len(image_files)} pairs by filename.")

    df = pd.DataFrame({
        "image_path": image_files,
        "label_path": label_files
    })
    return df

def create_folds(df: pd.DataFrame, n_fold: int, seed: int = 42) -> pd.DataFrame:
    """
    Add a 'fold' column to the DataFrame using K-Fold Cross Validation.
    """
    kf = KFold(n_splits=n_fold, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        df.loc[val_idx, "fold"] = fold
    return df
