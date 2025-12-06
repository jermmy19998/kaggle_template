import torch
import nibabel as nib
import numpy as np
import tifffile
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Dict, List, Union
import pandas as pd
import cv2
import os

# Reuse compute_stride logic
def compute_stride(patch_size: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return tuple([p // 2 for p in patch_size])

def load_volume_3d(path: str) -> np.ndarray:
    """
    Load 3D volume from various formats: .nii, .nii.gz, .tif, .tiff, .npy, .npz
    """
    path = str(path)
    if path.endswith((".nii", ".nii.gz")):
        return nib.load(path).get_fdata()
    elif path.endswith((".tif", ".tiff")):
        return tifffile.imread(path)
    elif path.endswith(".npy"):
        return np.load(path)
    elif path.endswith(".npz"):
        data = np.load(path)
        # Return the first array found in the archive
        return data[list(data.keys())[0]]
    else:
        # Fallback to nibabel for generic/unknown types (might fail)
        try:
            return nib.load(path).get_fdata()
        except:
            raise ValueError(f"Unsupported 3D volume format: {path}")

# ====================================================
# 3D Segmentation Dataset
# ====================================================
class SegmentationDataset3D(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        volume_size: Tuple[int, int, int],
        patch_size: Tuple[int, int, int],
        image_col: str = "image_path",
        label_col: str = "label_path",
    ) -> None:
        super().__init__()
        self.dataframe = dataframe.reset_index(drop=True)
        self.volume_size = volume_size
        self.patch_size = patch_size
        self.stride = compute_stride(patch_size)
        
        self.image_col = image_col
        self.label_col = label_col

        self.image_files = self.dataframe[self.image_col].tolist()
        self.label_files = self.dataframe[self.label_col].tolist()

        self.patches = []
        for img, lbl in zip(self.image_files, self.label_files):
            self._index_patches(img, lbl)

    def _index_patches(self, img_path: str, lbl_path: str) -> None:
        D, H, W = self.volume_size
        pd, ph, pw = self.patch_size
        sd, sh, sw = self.stride

        for z in range(0, D - pd + 1, sd):
            for y in range(0, H - ph + 1, sh):
                for x in range(0, W - pw + 1, sw):
                    self.patches.append((img_path, lbl_path, z, y, x))

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, lbl_path, z, y, x = self.patches[index]
        
        img = load_volume_3d(img_path)
        lbl = load_volume_3d(lbl_path)

        pd, ph, pw = self.patch_size
        img_patch = img[z:z+pd, y:y+ph, x:x+pw]
        lbl_patch = lbl[z:z+pd, y:y+ph, x:x+pw]

        img_tensor = torch.from_numpy(img_patch).float().unsqueeze(0)
        lbl_tensor = torch.from_numpy(lbl_patch).long()

        return img_tensor, lbl_tensor


# ====================================================
# 2D Segmentation Dataset
# ====================================================
class SegmentationDataset2D(Dataset):
    def __init__(
        self, 
        dataframe: pd.DataFrame, 
        img_size: Tuple[int, int] = (256, 256),
        image_col: str = "image_path",
        label_col: str = "label_path",
    ) -> None:
        super().__init__()
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_col = image_col
        self.label_col = label_col
        
        self.image_files = self.dataframe[self.image_col].tolist()
        self.label_files = self.dataframe[self.label_col].tolist()
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_files[index]
        lbl_path = self.label_files[index]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
             # Try reading as color then convert if failed
             img = cv2.imread(img_path)
             if img is not None:
                 img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
             else:
                 raise ValueError(f"Could not load image {img_path}")
        
        lbl = cv2.imread(lbl_path, cv2.IMREAD_GRAYSCALE)
        if lbl is None:
             raise ValueError(f"Could not load label {lbl_path}")

        if img.shape != self.img_size:
            img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_LINEAR)
        if lbl.shape != self.img_size:
            lbl = cv2.resize(lbl, self.img_size, interpolation=cv2.INTER_NEAREST)

        img_tensor = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        
        # Handle 0-255 masks -> 0-1
        if lbl.max() > 1:
            lbl = lbl // 255
            
        lbl_tensor = torch.from_numpy(lbl).long()

        return img_tensor, lbl_tensor


# ====================================================
# Classification Dataset
# ====================================================
class ClassificationDataset(Dataset):
    def __init__(
        self, 
        dataframe: pd.DataFrame, 
        img_size: Tuple[int, int] = (224, 224),
        image_col: str = "image_path",
        label_col: str = "label_path",
        class_map: Optional[Dict[Union[str, int], int]] = None,
    ) -> None:
        super().__init__()
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_col = image_col
        self.label_col = label_col
        self.class_map = class_map
        
        self.image_files = self.dataframe[self.image_col].tolist()
        self.label_files = self.dataframe[self.label_col].tolist()
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_files[index]
        lbl_entry = self.label_files[index]

        img = cv2.imread(img_path)
        if img is None:
             raise ValueError(f"Could not load image {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if img.shape[:2] != self.img_size:
            img = cv2.resize(img, self.img_size)

        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # Resolve Label
        label_val = None
        
        # 1. Try reading as file if string
        if isinstance(lbl_entry, str) and os.path.isfile(lbl_entry):
            try:
                with open(lbl_entry, 'r') as f:
                    content = f.read().strip()
                    # Try parsing content as int
                    if content.isdigit():
                        label_val = int(content)
                    else:
                        label_val = content # Keep as string for mapping
            except:
                pass
        
        # 2. Use entry itself if not file or read failed
        if label_val is None:
            label_val = lbl_entry

        # 3. Apply class_map if exists
        if self.class_map is not None:
            if label_val in self.class_map:
                label = self.class_map[label_val]
            else:
                # Try casting to string/int to match keys
                if str(label_val) in self.class_map:
                    label = self.class_map[str(label_val)]
                elif isinstance(label_val, str) and label_val.isdigit() and int(label_val) in self.class_map:
                    label = self.class_map[int(label_val)]
                else:
                    # Fallback or error? Let's default to 0 or error.
                    # raise ValueError(f"Label {label_val} not found in class_map: {self.class_map}")
                    label = 0
        else:
            # No map, try to cast to int directly
            try:
                label = int(label_val)
            except:
                label = 0 

        return img_tensor, torch.tensor(label, dtype=torch.long)


def create_dataloader(args, dataframe: pd.DataFrame, shuffle: bool = True, logger=None) -> DataLoader:
    """
    Create dataloader dispatching based on args.task
    """
    task = getattr(args, "task", "3d_segmentation")
    
    # Extract common config
    img_col = getattr(args.dataset, "image_col", "image_path")
    lbl_col = getattr(args.dataset, "label_col", "label_path")
    class_map = getattr(args.dataset, "class_map", None)
    
    # Ensure class_map is a dict (OmegaConf might return DictConfig)
    if class_map is not None:
        from omegaconf import DictConfig
        if isinstance(class_map, DictConfig):
            class_map = dict(class_map)

    if task == "3d_segmentation":
        ds = SegmentationDataset3D(
            dataframe=dataframe,
            volume_size=tuple(args.dataset.volume_size),
            patch_size=tuple(args.dataset.patch_size),
            image_col=img_col,
            label_col=lbl_col,
        )
    elif task == "2d_segmentation":
        size = getattr(args.dataset, "img_size", (256, 256))
        if isinstance(size, int): size = (size, size)
        if isinstance(size, list): size = tuple(size[:2])
        
        ds = SegmentationDataset2D(
            dataframe=dataframe, 
            img_size=size,
            image_col=img_col,
            label_col=lbl_col
        )
    elif task == "classification":
        size = getattr(args.dataset, "img_size", (224, 224))
        if isinstance(size, int): size = (size, size)
        if isinstance(size, list): size = tuple(size[:2])
        
        ds = ClassificationDataset(
            dataframe=dataframe, 
            img_size=size,
            image_col=img_col,
            label_col=lbl_col,
            class_map=class_map
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    loader = DataLoader(
        ds,
        batch_size=args.dataset.batch_size,
        shuffle=shuffle,
        num_workers=args.dataset.num_workers,
        pin_memory=args.dataset.pin_memory,
    )
    return loader
