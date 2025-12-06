import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert torch tensor to numpy array.

    Args:
        tensor (torch.Tensor): shape can be:
            - (B, C, D, H, W) or (B, D, H, W)
            - (C, D, H, W) or (D, H, W)

    Returns:
        np.ndarray: shape (D,H,W)
    """
    if tensor.ndim == 5:       # (B, C, D, H, W)
        return tensor[0,0].detach().cpu().numpy()  # (D,H,W)
    elif tensor.ndim == 4:     # (C, D, H, W)
        return tensor[0].detach().cpu().numpy()    # (D,H,W)
    else:
        return tensor.detach().cpu().numpy()       # (D,H,W) or (H,W)

def save_overlay_image(
    image: np.ndarray, 
    mask: np.ndarray, 
    save_path: str, 
    alpha: float = 0.5, 
    cmap: str = "Reds"
) -> None:
    """
    Save overlay of a single 2D slice from image and mask.

    Args:
        image (np.ndarray): (D,H,W) or (H,W)
        mask (np.ndarray): (D,H,W) or (H,W)
        save_path (str): Path to save PNG
        alpha (float): Mask transparency
        cmap (str): Color map for mask
    """
    if image.ndim == 3:
        z = image.shape[0] // 2
        image_slice = image[z]  # (H,W)
        mask_slice = mask[z]    # (H,W)
    else:
        image_slice = image
        mask_slice = mask

    plt.figure(figsize=(6,6))
    plt.imshow(image_slice, cmap="gray")
    plt.imshow(mask_slice, cmap=cmap, alpha=alpha)
    plt.axis("off")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close()

def save_batch_overlays(
    images: torch.Tensor,
    masks: torch.Tensor,
    save_dir: str,
    prefix: Optional[str] = None
) -> None:
    """
    Save batch of image-mask overlays.

    Args:
        images (torch.Tensor): (B,C,D,H,W) or (B,D,H,W)
        masks (torch.Tensor): same shape
        save_dir (str): Directory to save
        prefix (Optional[str]): Filename prefix

    Output:
        Saves PNG files for each batch item
    """
    B = images.shape[0]
    for i in range(B):
        img_np = tensor_to_numpy(images[i:i+1])
        mask_np = tensor_to_numpy(masks[i:i+1])

        filename = f"{prefix}_{i}.png" if prefix else f"{i}.png"
        save_path = os.path.join(save_dir, filename)
        save_overlay_image(img_np, mask_np, save_path)
