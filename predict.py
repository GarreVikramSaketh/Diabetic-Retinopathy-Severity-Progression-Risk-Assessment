import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from src.model import FusionModel

# =========================
# DEVICE
# =========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# =========================
# CLASS LABELS (ICDR)
# =========================
classes = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# =========================
# LOAD MODEL
# =========================
model = FusionModel("convnext_tiny").to(device)
model.load_state_dict(torch.load("outputs/models/convnext_best.pth", map_location=device))
model.eval()

# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# =========================
# LOAD IMAGE
# =========================
img_path = "MBREST/images/1.1.jpg"
image = Image.open(img_path).convert("RGB")
img_tensor = transform(image).unsqueeze(0).to(device)


clinical = torch.tensor(
    [[50,1,10,1,5,0,1,1,2,0,0,1,0,0,0,0]],  # ✅ 16 values only
    dtype=torch.float32
).to(device)

clinical.requires_grad = True

# =========================
# PREDICTION
# =========================
with torch.no_grad():
    output = model(img_tensor, clinical)
    probs = F.softmax(output, dim=1)

pred_class = torch.argmax(probs).item()

print("\n=== PREDICTION ===")
print("Predicted Class:", classes[pred_class])
confidence = probs[0][pred_class].item() * 100
print("Confidence:", f"{confidence:.2f}%")

# =========================
# GRAD-CAM
# =========================
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

target_layers = [model.backbone.stages[-1].blocks[-1]]

class Wrapper(torch.nn.Module):
    def __init__(self, model, clinical):
        super().__init__()
        self.model = model
        self.clinical = clinical

    def forward(self, x):
        return self.model(x, self.clinical)

wrapped_model = Wrapper(model, clinical)

cam = GradCAM(model=wrapped_model, target_layers=target_layers)

targets = [ClassifierOutputTarget(pred_class)]

grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

rgb_img = np.array(image.resize((224,224))) / 255.0
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

plt.figure(figsize=(6,6))
plt.imshow(visualization)
plt.title("Grad-CAM")
plt.axis('off')
plt.show()


probs_np = probs[0].cpu().numpy()

risk_score = (
    1*probs_np[1] +
    2*probs_np[2] +
    3*probs_np[3] +
    4*probs_np[4]
) / 4.0


if risk_score < 0.25:
    risk_level = "Low"
elif risk_score < 0.5:
    risk_level = "Moderate"
elif risk_score < 0.75:
    risk_level = "High"
else:
    risk_level = "Very High"

print("\n=== PROGRESSION RISK ===")
print("Risk Score:", round(risk_score,4))
print("Risk Level:", risk_level)


model.zero_grad()
output = model(img_tensor, clinical)
output[0, pred_class].backward()

grads = clinical.grad.cpu().numpy()[0]
importance = grads * clinical.detach().cpu().numpy()[0]


feature_names = [
    "age","sex","dm_time","insulin","insulin_time",
    "oral","hypertension","insurance","education",
    "alcohol","smoking","obesity","vascular",
    "ami","nephropathy","neuropathy"
]


importance_list = list(zip(feature_names, importance))
importance_list = sorted(importance_list, key=lambda x: abs(x[1]), reverse=True)

print("\n=== TOP CLINICAL FEATURES ===")
for feat, val in importance_list[:5]:
    print(f"{feat}: {round(val,4)}")