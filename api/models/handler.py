import io
import logging
import torch
from torchvision import transforms
from PIL import Image
from ts.torch_handler.base_handler import BaseHandler

# Set up logging for Software Engineering points
logger = logging.getLogger(__name__)

class DefectDetectionHandler(BaseHandler):
    def __init__(self):
        super(DefectDetectionHandler, self).__init__()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def preprocess(self, data):
        """Unpacks the HTTP payload and converts the image to a Tensor."""
        images = []
        for row in data:
            # TorchServe handles different payload formats (body or file upload)
            image_data = row.get("data") or row.get("body")
            if isinstance(image_data, (bytearray, bytes)):
                image = Image.open(io.BytesIO(image_data)).convert("RGB")
                image = self.transform(image)
                images.append(image)
            else:
                logger.error("Invalid image data received.")
        
        return torch.stack(images).to(self.device)

    def inference(self, data, *args, **kwargs):
        """Passes the tensor through the model."""
        with torch.no_grad():
            outputs = self.model(data)
            # Apply softmax to get confidence percentages
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        return probabilities

    def postprocess(self, inference_output):
        """Formats the output into a readable JSON format."""
        results = []
        for prob in inference_output:
            confidence, class_idx = torch.max(prob, dim=0)
            class_name = self.mapping[str(class_idx.item())]
            
            results.append({
                "prediction": class_name,
                "confidence": round(confidence.item(), 4)
            })
        return results