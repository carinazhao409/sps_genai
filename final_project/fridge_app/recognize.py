from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .cnn import IngredientCNN

ROOT = Path(__file__).resolve().parents[1]


class IngredientRecognizer:

    def __init__(self, checkpoint=None):

        checkpoint = checkpoint or (
            ROOT / "models/ingredient_cnn_v2.pth"
        )

        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        self.classes = saved["classes"]

        self.model = IngredientCNN(
            len(self.classes)
        )

        self.model.load_state_dict(
            saved["model_state"]
        )

        self.model.eval()

        size = saved["image_size"]

        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5]
            )
        ])

    @torch.no_grad()
    def predict(self, image, k=3):

        if not isinstance(image, Image.Image):
            image = Image.open(image)

        image = image.convert("RGB")

        x = self.transform(image).unsqueeze(0)

        logits = self.model(x)

        scores = torch.softmax(logits, dim=1)[0]

        values, indices = torch.topk(
            scores, min(k, len(self.classes))
        )

        predictions = [
            {
                "ingredient": self.classes[index.item()],
                "confidence": round(value.item(), 4)
            }
            for value, index in zip(values, indices)
        ]

        return {
            "prediction": predictions[0]["ingredient"],
            "confidence": predictions[0]["confidence"],
            "alternatives": predictions,
            "low_confidence": (
                predictions[0]["confidence"] < 0.70
            ),
            "requires_confirmation": True
        }

