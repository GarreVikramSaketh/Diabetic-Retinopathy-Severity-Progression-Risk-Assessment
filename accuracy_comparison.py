import json
import matplotlib.pyplot as plt
import numpy as np

# =========================
# LOAD RESULTS
# =========================
with open("outputs/final_metrics.json") as f:
    results = json.load(f)

print("Loaded models:", list(results.keys()))

# =========================
# FORCE INCLUDE AVAILABLE MODELS
# =========================
models = list(results.keys())
accuracy = [results[m]["accuracy"] for m in models]

# 🔥 DEBUG
print("Models used:", models)
print("Accuracies:", accuracy)

# =========================
# CHECK EMPTY
# =========================
if len(models) == 0:
    raise ValueError("❌ No models found!")

# =========================
# PLOT
# =========================
plt.figure(figsize=(8,5))

bars = plt.bar(models, accuracy)

# VALUE LABELS
for bar in bars:
    y = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             y + 0.002,
             f"{y:.3f}",
             ha='center')

plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Final Accuracy Comparison")

plt.tight_layout()
plt.savefig("outputs/final_accuracy_comparison.png", dpi=300)

print("✅ Graph saved at outputs/final_accuracy_comparison.png")

plt.show()