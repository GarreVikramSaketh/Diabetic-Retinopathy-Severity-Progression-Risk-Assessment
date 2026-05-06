import sys

import os
os.environ["OMP_NUM_THREADS"] = "1"   # 🔥 prevents crash

# 🔥 ADD THIS (FIX IMPORT ISSUE)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import xgboost as xgb

from torch.utils.data import DataLoader
from src.model import FusionModel
from src.data_loader import DRDataset
from src.utils import load_data, split_data

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch.nn.functional as F

# =========================
# DEVICE
# =========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# =========================
# LOAD DATA
# =========================
df = load_data("MBREST/labels_mbrset.csv")
train_df, val_df, _ = split_data(df)

train_loader = DataLoader(DRDataset(train_df, "MBREST/images"), batch_size=32)
val_loader = DataLoader(DRDataset(val_df, "MBREST/images"), batch_size=32)

# =========================
# LOAD BEST CONVNEXT MODEL
# =========================
model = FusionModel("convnext_tiny").to(device)
model.load_state_dict(torch.load("outputs/models/convnext_best.pth", map_location=device))
model.eval()

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(loader):
    features = []
    labels = []

    with torch.no_grad():
        for img, clin, label in loader:
            img = img.to(device)
            clin = clin.to(device)

            img_feat = model.backbone(img)
            img_feat = model.img_fc(img_feat)

            clin_feat = model.clinical(clin)

            fused = img_feat + clin_feat

            features.append(fused.cpu().numpy())
            labels.append(label.numpy())

    return np.vstack(features), np.hstack(labels)

print("🔄 Extracting features...")

X_train, y_train = extract_features(train_loader)
X_val, y_val = extract_features(val_loader)

# =========================
# XGBOOST TRAINING
# =========================
print("🚀 Training XGBoost...")

xgb_model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=5,
    n_estimators=200,        # 🔥 reduce from 300
    max_depth=5,             # 🔥 slightly smaller
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    n_jobs=1,                # 🔥 VERY IMPORTANT (fix crash)
    tree_method='hist'       # 🔥 stable on Mac
)

xgb_model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = xgb_model.predict(X_val)
y_prob = xgb_model.predict_proba(X_val)

acc = accuracy_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred, average='macro')
auc = roc_auc_score(y_val, y_prob, multi_class='ovr')

print("\n🔥 HYBRID MODEL RESULTS")
print("Accuracy:", round(acc,4))
print("Macro F1:", round(f1,4))
print("AUC:", round(auc,4))

# =========================
# SAVE MODEL
# =========================
os.makedirs("outputs/models", exist_ok=True)
xgb_model.save_model("outputs/models/hybrid_xgb.json")
print("✅ Hybrid model saved!")

# =========================
# SAVE PREDICTIONS (FIXED ✅)
# =========================
os.makedirs("outputs", exist_ok=True)

np.save("outputs/hybrid_preds.npy", y_pred)   # ✅ FIX
np.save("outputs/hybrid_labels.npy", y_val)  # ✅ FIX

print("✅ Hybrid predictions saved!")