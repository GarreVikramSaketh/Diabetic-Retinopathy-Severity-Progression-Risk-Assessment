import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

# =========================
# LOAD EXISTING RESULTS
# =========================
with open("outputs/final_metrics.json") as f:
    results = json.load(f)

# =========================
# LOAD HYBRID DATA
# =========================
preds = np.load("outputs/hybrid_preds.npy")
labels = np.load("outputs/hybrid_labels.npy")

# OPTIONAL: if you saved probs
# probs = np.load("outputs/hybrid_probs.npy")

# =========================
# COMPUTE METRICS
# =========================
acc = accuracy_score(labels, preds)
macro_f1 = f1_score(labels, preds, average='macro')

# ⚠️ AUC requires probabilities
# If not available, skip OR set dummy
try:
    probs = np.load("outputs/hybrid_probs.npy")
    auc = roc_auc_score(labels, probs, multi_class='ovr')
except:
    auc = 0.0  # fallback

cm = confusion_matrix(labels, preds)

# =========================
# ADD TO RESULTS
# =========================
results["hybrid"] = {
    "accuracy": float(acc),
    "macro_f1": float(macro_f1),
    "auc": float(auc),
    "confusion_matrix": cm.tolist()
}

# =========================
# SAVE BACK
# =========================
with open("outputs/final_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("✅ Hybrid added to final_metrics.json")