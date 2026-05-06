import torch
import numpy as np
import json
import torch.nn.functional as F
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

from src.model import FusionModel
from src.data_loader import DRDataset
from src.utils import load_data, split_data
from torch.utils.data import DataLoader

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# =========================
# MODELS
# =========================
models = {
    "convnext": "convnext_tiny",
    "efficientnet": "efficientnet_b0",
    "densenet": "densenet121"
}

# =========================
# LOAD DATA
# =========================
df = load_data("MBREST/labels_mbrset.csv")
_, val_df, _ = split_data(df)

val_loader = DataLoader(DRDataset(val_df, "MBREST/images"), batch_size=32)

results = {}

# =========================
# 🔥 DEEP MODELS
# =========================
for name, backbone in models.items():

    print(f"\n🔍 Evaluating {name}")

    model = FusionModel(backbone).to(device)
    model.load_state_dict(torch.load(f"outputs/models/{name}_best.pth", map_location=device))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for img, clin, label in val_loader:
            img, clin = img.to(device), clin.to(device)

            out = model(img, clin)
            probs = F.softmax(out, dim=1)
            preds = torch.argmax(out, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')
    cm = confusion_matrix(all_labels, all_preds)

    results[name] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "auc": auc,
        "per_class_f1": per_class_f1.tolist(),
        "confusion_matrix": cm.tolist()
    }

# =========================
# 🔥 HYBRID MODEL (SAFE VERSION)
# =========================
print("\n🔍 Evaluating Hybrid Model")

import os
os.environ["OMP_NUM_THREADS"] = "1"   # 🔥 FIX CRASH

import xgboost as xgb

xgb_model = xgb.XGBClassifier(
    n_jobs=1,              # 🔥 VERY IMPORTANT
    tree_method="hist"     # 🔥 stable
)
xgb_model.load_model("outputs/models/hybrid_xgb.json")

# Use ConvNeXt for feature extraction
model = FusionModel("convnext_tiny").to(device)
model.load_state_dict(torch.load("outputs/models/convnext_best.pth", map_location=device))
model.eval()

features, labels = [], []

with torch.no_grad():
    for img, clin, label in val_loader:
        img = img.to(device)
        clin = clin.to(device)

        img_feat = model.backbone(img)
        img_feat = model.img_fc(img_feat)
        clin_feat = model.clinical(clin)

        fused = img_feat + clin_feat

        features.append(fused.cpu().numpy())
        labels.append(label.numpy())

X_val = np.vstack(features)
y_val = np.hstack(labels)

# 🔥 SAFE PREDICTION (no crash)
preds = []
probs = []

for i in range(len(X_val)):
    p = xgb_model.predict(X_val[i].reshape(1, -1))
    pr = xgb_model.predict_proba(X_val[i].reshape(1, -1))

    preds.append(p[0])
    probs.append(pr[0])

preds = np.array(preds)
probs = np.array(probs)

acc = accuracy_score(y_val, preds)
macro_f1 = f1_score(y_val, preds, average='macro')
auc = roc_auc_score(y_val, probs, multi_class='ovr')
cm = confusion_matrix(y_val, preds)

results["hybrid"] = {
    "accuracy": acc,
    "macro_f1": macro_f1,
    "auc": auc,
    "confusion_matrix": cm.tolist()
}

print("Hybrid Accuracy:", acc)
# =========================
# SAVE
# =========================
with open("outputs/final_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n✅ ALL 4 MODELS SAVED!")