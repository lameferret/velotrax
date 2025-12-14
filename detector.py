import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from PIL import Image
import numpy as np


class RTDETRDetector:
    def __init__(self):
        print("loading rt-detr from huggingface")
        self.processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_v2_r101vd")
        self.model = AutoModelForObjectDetection.from_pretrained(
            "PekingU/rtdetr_v2_r101vd"
        )

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model.to(self.device)

        print(f"device: {self.device}")

    def detect(self, frame_cv2):
        # cv2 bgr to pil rgb
        image = Image.fromarray(frame_cv2[:, :, ::-1])

        # prepare tensors
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # infrence
        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=0.5
        )[0]

        # formatting output
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results["labels"].cpu().numpy()

        # rt-detr use following numbers
        # 2: car, 3: motorcycle, 5: bus, 7: truck
        vechile_indices = np.isin(labels, [2, 3, 5, 7])

        return {
            "boxes": boxes[vechile_indices],
            "scores": scores[vechile_indices],
            "class_ids": labels[vechile_indices],
        }
