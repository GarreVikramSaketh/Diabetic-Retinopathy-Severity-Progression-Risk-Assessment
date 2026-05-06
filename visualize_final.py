import json
import numpy as np
import matplotlib.pyplot as plt
import os

# Load results
with open("outputs/final_metrics.json") as f:
    results = json.load(f)

models = list(results.keys())

# =========================
# 🎨 1. COLORED CONFUSION MATRIX (ALL 4)
# =========================
for model in models:
    cm = np.array(results[model]["confusion_matrix"])

    plt.figure(figsize=(6,5))
    plt.imshow(cm, cmap="Blues")

    plt.title(f"{model.upper()} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j],
                     ha='center', va='center',
                     color="black", fontsize=10)

    plt.tight_layout()
    plt.savefig(f"outputs/{model}_cm.png", dpi=300)
    plt.close()

# =========================
# 📉 2. LOSS + ACCURACY CURVES (ONLY DEEP MODELS)
# =========================
for model in models:

    history_path = f"outputs/history/{model}_history.json"

    # 🔥 skip hybrid (no history file)
    if not os.path.exists(history_path):
        print(f"Skipping curves for {model} (no history)")
        continue

    with open(history_path) as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    # LOSS
    plt.figure(figsize=(7,5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")

    plt.title(f"{model.upper()} Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"outputs/{model}_loss_curve.png", dpi=300)
    plt.close()

    # ACCURACY
    plt.figure(figsize=(7,5))
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")

    plt.title(f"{model.upper()} Accuracy Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"outputs/{model}_accuracy_curve.png", dpi=300)
    plt.close()

# =========================
# 📊 3. FINAL COMPARISON GRAPH (ALL 4)
# =========================
accuracy = [results[m]["accuracy"] for m in models]
f1 = [results[m]["macro_f1"] for m in models]
auc_scores = [results[m]["auc"] for m in models]

x = np.arange(len(models))

plt.figure(figsize=(8,5))

plt.plot(x, accuracy, marker='o', linewidth=2, label="Accuracy")
plt.plot(x, f1, marker='o', linewidth=2, label="Macro F1")
plt.plot(x, auc_scores, marker='o', linewidth=2, label="AUC")

plt.xticks(x, models)
plt.title("Final Model Comparison (All 4 Models)", fontsize=14, fontweight='bold')
plt.xlabel("Models")
plt.ylabel("Score")
plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/final_comparison.png", dpi=300)
plt.show()

print("✅ All final graphs generated (4 models included)")