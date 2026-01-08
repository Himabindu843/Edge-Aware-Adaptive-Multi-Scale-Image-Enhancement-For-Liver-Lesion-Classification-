print("LIVER CLASSIFIER FILE STARTED")

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# -------------------------------
# CLASS LABELS
# -------------------------------
CLASS_NAMES = ["Benign", "Malignant (HCC)", "Metastatic"]

# -------------------------------
# LOAD EFFICIENTNET-B3 MODEL
# -------------------------------
def load_model():
    # Load pretrained EfficientNet-B3
    from torchvision.models import EfficientNet_B3_Weights
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)


    # Modify final classifier for 3 classes
    model.classifier[1] = nn.Linear(
        in_features=model.classifier[1].in_features,
        out_features=3
    )

    return model


# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # 1-channel → 3-channel
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("L")
    image = transform(image)

    # Add batch dimension (1, 3, 224, 224)
    image = image.unsqueeze(0)

    return image


# -------------------------------
# MAIN (INFERENCE)
# -------------------------------
if __name__ == "__main__":
    # Load model
    model = load_model()
    model.eval()

    # Load preprocessed image
    img_path = "outputs/stage5_guided.png"
    input_tensor = preprocess_image(img_path)

    # Run inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    # Display result
    print("Prediction Result")
    print("-----------------")
    print("Predicted Class:", CLASS_NAMES[predicted_class.item()])
    print("Confidence:", round(confidence.item(), 3))
