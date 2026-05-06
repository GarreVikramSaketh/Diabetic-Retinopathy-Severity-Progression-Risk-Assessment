import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# =========================
# LOAD RESULTS
# =========================
with open("outputs/final_metrics.json") as f:
    results = json.load(f)

models = ["convnext", "efficientnet", "densenet", "hybrid"]

titles = ["ConvNeXt", "EfficientNet", "DenseNet", "Hybrid"]

# =========================
# PLOT 4 MATRICES
# =========================
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for i, model in enumerate(models):
    if model not in results:
        continue

    cm = np.array(results[model]["confusion_matrix"])

    ax = axes[i//2, i%2]
    im = ax.imshow(cm, cmap="Blues")

    ax.set_title(titles[i])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # numbers inside
    for x in range(cm.shape[0]):
        for y in range(cm.shape[1]):
            ax.text(y, x, cm[x, y], ha='center', va='center', fontsize=8)

# colorbar
fig.colorbar(im, ax=axes.ravel().tolist())

plt.tight_layout()
plt.savefig("outputs/all_models_confusion.png", dpi=300)
plt.show()

print("✅ All model confusion matrices combined!")