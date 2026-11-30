import random
import numpy as np
from PIL import Image


class RandomBackground:

    def __init__(self, probability=0.8):
        self.probability = probability

    def __call__(self, image):

        if random.random() > self.probability:
            return image

        image = image.convert("RGB")
        pixels = np.asarray(image).astype(np.float32)

        height, width, _ = pixels.shape

        white = pixels.min(axis=2)
        spread = pixels.max(axis=2) - white

        mask = np.clip(
            (white - 220) / 30, 0, 1
        )

        mask *= np.clip(
            (30 - spread) / 30, 0, 1
        )

        color = np.array([
            random.randint(35, 230)
            for _ in range(3)
        ], dtype=np.float32)

        noise = np.random.normal(
            0, random.uniform(2, 15),
            (height, width, 1)
        )

        gradient = np.linspace(
            random.uniform(-25, 0),
            random.uniform(0, 25),
            height
        ).reshape(height, 1, 1)

        background = np.clip(
            color + noise + gradient,
            0, 255
        )

        mask = mask[:, :, None]

        output = (
            pixels * (1 - mask)
            + background * mask
        )

        return Image.fromarray(
            np.clip(output, 0, 255).astype(np.uint8)
        )
