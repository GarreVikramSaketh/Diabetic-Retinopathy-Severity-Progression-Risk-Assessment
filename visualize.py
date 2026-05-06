import matplotlib.pyplot as plt
import numpy as np

# Data
models = ["ConvNeXt", "EfficientNet", "DenseNet"]
accuracy = [0.6189, 0.8345, 0.8317]

# ===============================
# 🎯 STYLE SETTINGS (IMPORTANT)
# ===============================
plt.style.use('ggplot')

# ===============================
# 📊 1. PROFESSIONAL BAR CHART
# ===============================
plt.figure(figsize=(8,6))

bars = plt.bar(models, accuracy)

# Add value labels on bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             f"{yval:.3f}", ha='center', fontsize=10)

plt.title("Performance Comparison of Models", fontsize=14, fontweight='bold')
plt.xlabel("Models", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.ylim(0.5, 0.9)

plt.tight_layout()
plt.savefig("outputs/bar_comparison.png", dpi=300)
plt.show()

# ===============================
# 📈 2. LINE GRAPH (SMOOTH)
# ===============================
plt.figure(figsize=(8,6))

plt.plot(models, accuracy, marker='o', linewidth=2)

# annotate points
for i, val in enumerate(accuracy):
    plt.text(i, val + 0.005, f"{val:.3f}", ha='center')

plt.title("Accuracy Trend Across Models", fontsize=14, fontweight='bold')
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0.5, 0.9)

plt.tight_layout()
plt.savefig("outputs/line_trend.png", dpi=300)
plt.show()

# ===============================
# 🏆 3. HIGHLIGHT BEST MODEL
# ===============================
best_idx = np.argmax(accuracy)

plt.figure(figsize=(8,6))

colors = ["gray", "green", "gray"]  # highlight best

bars = plt.bar(models, accuracy, color=colors)

plt.title("Best Model Highlight", fontsize=14, fontweight='bold')
plt.xlabel("Models")
plt.ylabel("Accuracy")

# label best model
plt.text(best_idx, accuracy[best_idx] + 0.01,
         "BEST", ha='center', color='green', fontweight='bold')

plt.ylim(0.5, 0.9)

plt.tight_layout()
plt.savefig("outputs/best_model.png", dpi=300)
plt.show()

print("✅ Research-level graphs saved!")