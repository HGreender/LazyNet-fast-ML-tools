"""Живой smoke-тест фасада: кастомная модель + train() + predict_image()."""
import numpy as np
import torch.nn as nn

import fast_ml_tools as fml


@fml.register_model("demo_tiny_unet")
def demo_tiny_unet(classes, activation=None):
    n = len(classes) if isinstance(classes, (list, tuple)) else classes
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.Conv2d(16, n, 1))


net = fml.train(task="segmentation", model="demo_tiny_unet", loss="dice_focal", image_size=(256, 256))
print("type:", type(net).__name__)
print("model:", type(net.model).__name__)
print("available models:", fml.available("model"))

img = (np.random.rand(300, 400, 3) * 255).astype("uint8")
mask = net.predict_image(img, threshold=0.5)
print("predict_image ->", mask.shape, mask.dtype, "values:", np.unique(mask))
print("SMOKE OK")
