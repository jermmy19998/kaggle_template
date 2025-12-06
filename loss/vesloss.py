import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss, TverskyLoss


class VesLoss(nn.Module):
    """
    Combined TverskyLoss + DiceCELoss for 2D/3D segmentation.
    Supports ignore_index masking and one-hot targets.
    """

    def __init__(
        self,
        out_channels: int = 2,
        ignore_index: int = 2,
        spatial_dims: int = 3,
        alpha: float = 0.7,
        beta: float = 0.3,
    ):
        super().__init__()

        self.out_channels = out_channels
        self.ignore_index = ignore_index
        self.spatial_dims = spatial_dims

        # --------------------------------------
        #      Define MONAI Loss Components
        # --------------------------------------
        self.criterion_tversky = TverskyLoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
            alpha=alpha,
            beta=beta,
        )

        self.criterion_dice_ce = DiceCELoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
        )

    # -------------------------------------------------------
    # Internal: prepare one-hot + mask ignore_index
    # -------------------------------------------------------
    def _prepare_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            targets: (B, 1, D, H, W)

        Returns:
            one-hot masked targets: (B, C, D, H, W)
        """
        # 1. mask
        mask = (targets != self.ignore_index)     # (B,1,D,H,W)

        # 2. squeeze channel
        targets_sq = targets.squeeze(1)           # (B,D,H,W)

        # 3. replace ignore_index → 0
        targets_clean = torch.where(
            mask.squeeze(1),
            targets_sq,
            torch.tensor(0, device=targets.device)
        )

        # 4. one-hot encode
        targets_onehot = F.one_hot(
            targets_clean.long(),
            num_classes=self.out_channels
        ).float()

        # 5. permute for 3D or 2D
        if self.spatial_dims == 3:
            # (B, D,H,W,C) → (B,C,D,H,W)
            targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3)
        else:
            # (B, H,W,C) → (B,C,H,W)
            targets_onehot = targets_onehot.permute(0, 3, 1, 2)

        # 6. mask ignored voxels
        targets_masked = targets_onehot * mask.float()

        return targets_masked

    # -------------------------------------------------------
    # Main Forward
    # -------------------------------------------------------
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C, D, H, W)
            targets: (B, 1, D, H, W)

        Returns:
            loss = TverskyLoss + DiceCELoss
        """
        targets_prepared = self._prepare_targets(targets)

        loss_tversky = self.criterion_tversky(logits, targets_prepared)
        loss_dice_ce = self.criterion_dice_ce(logits, targets_prepared)

        return loss_tversky + loss_dice_ce
