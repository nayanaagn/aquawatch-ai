import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class MultiClassUNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        # 4 classes: Water(0), Veg(1), Soil(2), Built(3)
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    def forward(self, x):
        return self.model(x)

def compute_transitions(mask_before, mask_after):
    """
    Computes transition metrics between two masks.
    Mask values: 0:Water, 1:Veg, 2:Soil, 3:Built
    """
    # Create a 2D transition map: (mask_before * 4) + mask_after
    # This gives unique IDs for every transition type (0-15)
    transition = (mask_before * 4) + mask_after

    # 0 -> 3 (Water to Built-up) = (0*4)+3 = 3
    # 0 -> 2 (Water to Soil)    = (0*4)+2 = 2
    # 0 -> 1 (Water to Veg)     = (0*4)+1 = 1
    # 0 -> 0 (Water to Water)   = (0*4)+0 = 0

    unique, counts = np.unique(transition, return_counts=True)
    stats = dict(zip(unique, counts))
    return stats
