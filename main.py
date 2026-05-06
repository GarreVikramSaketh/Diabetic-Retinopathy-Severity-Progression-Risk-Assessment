from src.utils import *
from src.data_loader import *
from src.model import *
from src.train import *

import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# ✅ DEVICE
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

df = load_data("MBREST/labels_mbrset.csv")
train_df, val_df, _ = split_data(df)

train_loader = DataLoader(DRDataset(train_df,"MBREST/images"), batch_size=32, shuffle=True)
val_loader = DataLoader(DRDataset(val_df,"MBREST/images"), batch_size=32)

# ✅ CLASS WEIGHTS (FIXED)
labels = train_df['label'].values
weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)

weights = torch.tensor(np.sqrt(weights), dtype=torch.float32).to(device)   # 🔥 FIX HERE

criterion = torch.nn.CrossEntropyLoss(weight=weights)

models = {
    "convnext": "convnext_tiny",
    "efficientnet": "efficientnet_b0",
    "densenet": "densenet121"
}

results = {}

for name, backbone in models.items():

    print(f"\n🔥 Training {name}")

    model = FusionModel(backbone).to(device)   # 🔥 ensure model on device

    lr = 3e-5 if name == "convnext" else 5e-5

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    acc = train(model, train_loader, val_loader, name, 30, criterion, optimizer)

    results[name] = acc

print("\nFINAL RESULTS:", results)