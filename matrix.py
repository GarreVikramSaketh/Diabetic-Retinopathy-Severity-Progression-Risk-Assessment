import json
import numpy as np
import matplotlib.pyplot as plt

with open("outputs/final_metrics.json") as f:
    results = json.load(f)

models = ["convnext", "efficientnet", "densenet", "hybrid"]

for model in models:
    if model not in results:
        continue

    cm = np.array(results[model]["confusion_matrix"])

    plt.figure(figsize=(7,6))  # 🔥 bigger size

    plt.imshow(cm, cmap="Blues")

    plt.title(f"{model.upper()} Confusion Matrix", fontsize=14, fontweight='bold')
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    classes = ["0", "1", "2", "3", "4"]

    plt.xticks(np.arange(len(classes)), classes, fontsize=10)
    plt.yticks(np.arange(len(classes)), classes, fontsize=10)

    plt.colorbar(fraction=0.046, pad=0.04)

    # 🔥 FIX OVERLAP (smart text color + smaller font)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max()/2 else "black"
            plt.text(j, i, str(cm[i, j]),
                     ha='center', va='center',
                     fontsize=9, color=color)

    plt.tight_layout()

    plt.savefig(f"outputs/{model}_cm.png", dpi=300)
    plt.close()

print("✅ Clean confusion matrices generated!")