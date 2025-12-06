import torch
import torch.optim as optim
from monai.networks.nets import SwinUNETR

def get_model(args):
    """
    Create model based on config.
    Currently supports: SwinUNETR
    """
    model_name = args.model.name
    
    if model_name == "SwinUNETR":
        return SwinUNETR(
            # img_size=tuple(args.model.img_size),  <-- Removed as per inspection
            in_channels=args.model.in_channels,
            out_channels=args.model.out_channels,
            feature_size=args.model.feature_size,
            use_checkpoint=args.model.use_checkpoint,
            spatial_dims=3
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")