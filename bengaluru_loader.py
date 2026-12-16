import albumentations as A
import numpy as np
from PIL import Image

class BengaluruDataLoader:
    def __init__(self, transform=None):
        self.transform = transform or A.Compose([
            A.Resize(256, 256),
            A.Normalize()
        ])

    def load_pair(self, img_path_before, img_path_after):
        img_b = np.array(Image.open(img_path_before).convert('RGB'))
        img_a = np.array(Image.open(img_path_after).convert('RGB'))
        return img_b, img_a

    def __call__(self, img_b, img_a, mask=None):
        if mask is not None:
            augmented = self.transform(image=img_b, image_after=img_a, mask=mask)
            return augmented['image'], augmented['image_after'], augmented['mask']
        else:
            augmented = self.transform(image=img_b, image_after=img_a)
            return augmented['image'], augmented['image_after']
