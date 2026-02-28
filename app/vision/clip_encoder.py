import torch
import clip
from PIL import Image

class CLIPEncoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

    def get_scene(self, image_path):
        image = self.preprocess(Image.open(image_path)).unsqueeze(0).to(self.device)

        labels = [
            "street",
            "parking lot",
            "office",
            "mall",
            "empty area"
        ]

        text = clip.tokenize(labels).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image)
            text_features = self.model.encode_text(text)

            logits = (image_features @ text_features.T).softmax(dim=-1)

        probs = logits.cpu().numpy()[0]

        best_index = probs.argmax()
        best_label = labels[best_index]

        return {
            "scene": best_label,
            "confidence": float(probs[best_index])
        }