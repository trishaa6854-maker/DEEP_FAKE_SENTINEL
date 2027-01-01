from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class VideoGRU(nn.Module):
    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class EmbeddingDataset(Dataset):
    def __init__(
        self,
        items: List[dict],
        data_dir: Path,
        max_seq_len: int = 32,
        augment: bool = False,
    ) -> None:
        self.items = items
        self.data_dir = data_dir
        self.max_seq_len = max_seq_len
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = self.items[idx]
        emb = np.load(self.data_dir / entry["file"]).astype(np.float32)  # (T, D)
        t, d = emb.shape

        if t >= self.max_seq_len:
            sel = np.linspace(0, t - 1, self.max_seq_len, dtype=int)
            emb = emb[sel]
        else:
            pad = np.zeros((self.max_seq_len - t, d), dtype=np.float32)
            emb = np.concatenate([emb, pad], axis=0)

        if self.augment:
            # Light Gaussian noise + occasional frame masking for stronger generalization
            if random.random() < 0.5:
                emb = emb + np.random.normal(0.0, 0.02, size=emb.shape).astype(np.float32)
            if random.random() < 0.3:
                mask = np.random.rand(emb.shape[0], 1) > 0.1
                emb = emb * mask.astype(np.float32)

        label = np.float32(entry["label"])
        return torch.from_numpy(emb), torch.tensor(label, dtype=torch.float32)


def compute_val_metrics(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float, float]:
    preds = (probs >= 0.5).astype(np.float32)
    acc = float((preds == labels).mean())
    pos = labels == 1
    neg = labels == 0
    tpr = float((preds[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((preds[neg] == 0).mean()) if neg.any() else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    return acc, bal_acc, tpr, tnr


def split_by_source_id(manifest: List[dict], val_split: float, seed: int) -> Tuple[List[dict], List[dict]]:
    """Leak-free split grouped by source_id so the same identity never appears in both train and val."""
    groups = defaultdict(list)
    for m in manifest:
        sid = m.get("source_id", m["file"])
        groups[sid].append(m)

    group_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_val = max(1, int(len(group_ids) * val_split))
    val_ids = set(group_ids[:n_val])

    train_items, val_items = [], []
    for sid, items in groups.items():
        if sid in val_ids:
            val_items.extend(items)
        else:
            train_items.extend(items)
    rng.shuffle(train_items)
    return train_items, val_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VideoGRU on dual-backbone embeddings.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\data\video_gru_embeddings_dual"),
    )
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\checkpoints\video_gru_best.pt"),
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-seq-len", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("manifest.json is empty.")

    train_items, val_items = split_by_source_id(manifest, args.val_split, args.seed)
    input_dim = int(manifest[0]["dim"])
    n_pos = sum(1 for m in train_items if m["label"] == 1)
    n_neg = sum(1 for m in train_items if m["label"] == 0)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

    print(
        f"Loaded {len(manifest)} videos (input_dim={input_dim}) | "
        f"Train: {len(train_items)} (real={n_neg}, fake={n_pos}) | Val: {len(val_items)}"
    )

    train_ds = EmbeddingDataset(train_items, args.data_dir, max_seq_len=args.max_seq_len, augment=True)
    val_ds = EmbeddingDataset(val_items, args.data_dir, max_seq_len=args.max_seq_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoGRU(input_dim=input_dim, hidden_dim=256, num_layers=2, dropout=0.45).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_bal_acc = -1.0
    no_improve = 0
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        scheduler.step()
        train_loss /= max(len(train_ds), 1)

        model.eval()
        all_probs, all_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_labels.append(y.cpu().numpy())
        val_loss /= max(len(val_ds), 1)

        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels)
        acc, bal_acc, tpr, tnr = compute_val_metrics(probs, labels)

        marker = ""
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            no_improve = 0
            torch.save(
                {
                    "input_dim": input_dim,
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": acc,
                    "val_bal_acc": bal_acc,
                    "val_tpr": tpr,
                    "val_tnr": tnr,
                },
                args.out_ckpt,
            )
            marker = "  <-- saved best"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={acc:.4f} | bal_acc={bal_acc:.4f} (TPR={tpr:.3f}, TNR={tnr:.3f}){marker}"
        )

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    print(f"Done! Best val_bal_acc={best_bal_acc:.4f} saved to {args.out_ckpt}")


if __name__ == "__main__":
    main()
