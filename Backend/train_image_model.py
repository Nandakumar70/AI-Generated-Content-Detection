import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from Backend.models.clip_model import CLIPFakeDetector

LOCAL_DATASET_PATH = "Datasets/Images"
MODEL_SAVE_PATH = "Backend/models/clip_model.pt"


def get_inference_transform():
    """Exact transform used at inference in Backend/image_detector.py."""
    return transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ])


def collect_streaming_samples(target_per_class: int = 800):
    """Streams a balanced Real vs SOTA AI dataset from Hugging Face Defactify_Image_Dataset."""
    print(f"Streaming balanced dataset ({target_per_class} Real + {target_per_class} SOTA AI)...")
    ds = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
    tf = get_inference_transform()
    hflip_tf = transforms.Compose([transforms.RandomHorizontalFlip(p=1.0), tf])

    real_tensors = []
    real_flip_tensors = []
    ai_tensors = []
    ai_flip_tensors = []

    # Sample AI images evenly across generators (Label_B) by accepting ~1 AI per 4 seen or capping per Label_B
    ai_seen = 0
    for row in ds:
        if len(real_tensors) >= target_per_class and len(ai_tensors) >= target_per_class:
            break

        lbl_a = int(row["Label_A"])
        if lbl_a == 0 and len(real_tensors) >= target_per_class:
            continue
        if lbl_a == 1:
            ai_seen += 1
            if len(ai_tensors) >= target_per_class:
                continue
            # Subsample AI stream (roughly 1 in 4) so AI samples span diverse captions/prompts
            if ai_seen % 4 != 0:
                continue

        img = row["Image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        t = tf(img)
        t_flip = hflip_tf(img)

        if lbl_a == 0:
            real_tensors.append(t)
            real_flip_tensors.append(t_flip)
        else:
            ai_tensors.append(t)
            ai_flip_tensors.append(t_flip)

        total = len(real_tensors) + len(ai_tensors)
        if total % 200 == 0 and total > 0:
            print(f"  Collected {len(real_tensors)} Real / {len(ai_tensors)} AI images...")

    # Combine & split 80% train / 20% validation (0 = AI, 1 = REAL)
    n_real = len(real_tensors)
    n_ai = len(ai_tensors)
    n_val_real = max(1, int(n_real * 0.2))
    n_val_ai = max(1, int(n_ai * 0.2))

    val_imgs = real_tensors[:n_val_real] + ai_tensors[:n_val_ai]
    val_lbls = [1.0] * n_val_real + [0.0] * n_val_ai

    train_real = real_tensors[n_val_real:] + real_flip_tensors[n_val_real:]
    train_ai = ai_tensors[n_val_ai:] + ai_flip_tensors[n_val_ai:]
    train_imgs = train_real + train_ai
    train_lbls = [1.0] * len(train_real) + [0.0] * len(train_ai)

    return (
        torch.stack(train_imgs),
        torch.tensor(train_lbls, dtype=torch.float32),
        torch.stack(val_imgs),
        torch.tensor(val_lbls, dtype=torch.float32),
    )


def collect_local_samples():
    """Loads local Datasets/Images folder when available (0 = AI, 1 = REAL)."""
    tf = get_inference_transform()
    dataset = datasets.ImageFolder(root=LOCAL_DATASET_PATH, transform=tf)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    imgs, lbls = [], []
    for batch_x, batch_y in loader:
        imgs.append(batch_x)
        lbls.append(batch_y.float())
    all_x = torch.cat(imgs, dim=0)
    all_y = torch.cat(lbls, dim=0)
    split = int(0.8 * len(all_x))
    return all_x[:split], all_y[:split], all_x[split:], all_y[split:]


@torch.no_grad()
def extract_clip_features(model: CLIPFakeDetector, images: torch.Tensor, device: torch.device, batch_size: int = 32) -> torch.Tensor:
    model.eval()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size].to(device)
        outputs = model.clip(pixel_values=batch)
        feats.append(outputs.pooler_output.cpu())
        if (i // batch_size + 1) % 15 == 0:
            print(f"  Extracted CLIP features for {min(i + batch_size, len(images))}/{len(images)} samples...")
    return torch.cat(feats, dim=0)


def train_model():
    t0 = time.time()
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting CLIPFakeDetector training on {device.type.upper()}")

    if os.path.exists(LOCAL_DATASET_PATH) and len(os.listdir(LOCAL_DATASET_PATH)) >= 2:
        train_x, train_y, val_x, val_y = collect_local_samples()
    else:
        train_x, train_y, val_x, val_y = collect_streaming_samples(target_per_class=750)

    print(f"Dataset ready: train={len(train_x)}, val={len(val_x)}")

    model = CLIPFakeDetector().to(device)
    print("Extracting frozen CLIP ViT-B/32 embeddings...")
    train_feats = extract_clip_features(model, train_x, device)
    val_feats = extract_clip_features(model, val_x, device)

    train_loader = DataLoader(TensorDataset(train_feats, train_y.unsqueeze(1)), batch_size=64, shuffle=True)

    # Train classification head on frozen CLIP embeddings (prevents overfitting and preserves zero-shot generalization)
    for param in model.clip.parameters():
        param.requires_grad = False

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 45
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_head_state = None

    for epoch in range(epochs):
        model.classifier.train()
        for feats_b, labels_b in train_loader:
            feats_b, labels_b = feats_b.to(device), labels_b.to(device)
            optimizer.zero_grad()
            logits = model.classifier(feats_b)
            loss = criterion(logits, labels_b)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.classifier.eval()
        with torch.no_grad():
            val_logits = model.classifier(val_feats.to(device))
            val_loss = float(criterion(val_logits, val_y.unsqueeze(1).to(device)).item())
            val_preds = (torch.sigmoid(val_logits) > 0.5).float().cpu().squeeze(1)
            val_acc = float((val_preds == val_y).float().mean().item()) * 100.0

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_head_state = {k: v.cpu().clone() for k, v in model.classifier.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1:02d}/{epochs} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%")

    if best_head_state is not None:
        model.classifier.load_state_dict(best_head_state)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Saved trained weights to {MODEL_SAVE_PATH} (Best Val Acc: {best_val_acc:.2f}%, elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    train_model()
