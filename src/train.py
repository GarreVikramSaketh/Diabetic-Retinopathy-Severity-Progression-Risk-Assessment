import torch
from tqdm import tqdm
import json, os

def train(model, train_loader, val_loader, name, epochs, criterion, optimizer):

    # ✅ DEVICE (FIXED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    criterion.to(device)   # 🔥 IMPORTANT FIX (prevents MPS error)

    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs/history", exist_ok=True)

    best = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": []
    }

    for ep in range(epochs):
        print(f"\n{name.upper()} Epoch {ep+1}/{epochs}")

        # ================= TRAIN =================
        model.train()
        total_loss = 0

        for img, clin, label in tqdm(train_loader):
            img = img.to(device)
            clin = clin.to(device)
            label = label.to(device)

            optimizer.zero_grad()

            out = model(img, clin)
            loss = criterion(out, label)

            loss.backward()

            # ✅ stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for img, clin, label in val_loader:
                img = img.to(device)
                clin = clin.to(device)
                label = label.to(device)

                out = model(img, clin)
                loss = criterion(out, label)

                val_loss += loss.item()

                pred = out.argmax(1)
                correct += (pred == label).sum().item()
                total += label.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total

        # ================= LOG =================
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        # ================= SAVE BEST =================
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), f"outputs/models/{name}_best.pth")
            print("✅ Saved Best Model")

    # ================= SAVE HISTORY =================
    with open(f"outputs/history/{name}_history.json", "w") as f:
        json.dump(history, f)

    return best