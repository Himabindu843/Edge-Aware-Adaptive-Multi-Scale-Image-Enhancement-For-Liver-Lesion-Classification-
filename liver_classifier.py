import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageFile

# Allow truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

CLASS = ["Benign", "Malignant (HCC)", "Metastatic"]

print("LIVER CLASSIFIER FILE STARTED")

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------
model = models.efficientnet_b3(weights=None)
model.classifier[1] = nn.Linear(1536, 3)
model.load_state_dict(torch.load("liver_classifier.pth", map_location="cpu"))
model.eval()

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

img_path = "dataset/val/Malignant/(71).PNG"  # any raw CT image
img = Image.open(img_path).convert("L")
x = transform(img).unsqueeze(0)



# -------------------------------
# PREDICTION
# -------------------------------
with torch.no_grad():
    out = torch.softmax(model(x), dim=1)
    conf, pred = torch.max(out, dim=1)

print("\nFINAL DIAGNOSIS RESULT")
print("=====================")
print("Detected Condition :", CLASS[pred.item()])
print("Model Confidence   :", round(conf.item() * 100, 2), "%")

print("\nClass-wise Probability Analysis:")
for i, cls in enumerate(CLASS):
    print(f"- {cls:<18}: {round(out[0][i].item() * 100, 2)} %")
