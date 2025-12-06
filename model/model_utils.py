from monai.networks.nets import SwinUNETR
import torchvision.models as models
import torch.nn as nn

def get_model(args):
    """
    Create model based on config.
    Currently supports: SwinUNETR, ResNet18
    """
    model_name = args.model.name
    
    if model_name == "SwinUNETR":
        # Get spatial_dims from config, default to 3
        spatial_dims = getattr(args.model, "spatial_dims", 3)
        
        return SwinUNETR(
            in_channels=args.model.in_channels,
            out_channels=args.model.out_channels,
            feature_size=args.model.feature_size,
            use_checkpoint=args.model.use_checkpoint,
            spatial_dims=spatial_dims
        )
    elif model_name == "ResNet18":
        # Basic ResNet18 for classification
        pretrained = getattr(args.model, "pretrained", False)
        # weights = 'DEFAULT' if pretrained else None # Newer torchvision uses weights param
        # For compatibility, let's use pretrained=pretrained (legacy) or updated way
        model = models.resnet18(pretrained=pretrained)
        
        # Modify input channel if not 3
        if args.model.in_channels != 3:
             model.conv1 = nn.Conv2d(
                args.model.in_channels, 
                64, 
                kernel_size=7, 
                stride=2, 
                padding=3, 
                bias=False
            )
        
        # Modify output layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, args.model.out_channels)
        
        return model
    else:
        raise ValueError(f"Unknown model name: {model_name}")
