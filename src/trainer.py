import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.model import HybridQuantumIDS, create_model


# ─── Đường dẫn ───────────────────────────────────────────────────────────────
PROCESSED_DATA_PATH = os.path.join("data", "processed", "processed_ToN_IoT.parquet")
CHECKPOINT_DIR = os.path.join("results", "models")
LOGS_DIR = os.path.join("results", "logs")
RESULTS_DIR = "results"



#  1. LOAD & PREPARE DATA

def load_processed_data(path: str = PROCESSED_DATA_PATH):
    
    print(f"\nĐọc dữ liệu từ {path}")
    df = pd.read_parquet(path)
    print(f"Shape: {df.shape}")

    label_binary = df["Label"].values
    label_attack = df["Attack"].values

    feature_cols = [c for c in df.columns if c not in ("Label", "Attack")]
    features = df[feature_cols].values.astype(np.float32)

    print(f" Features: {features.shape}")
    print(f"Binary labels: {np.unique(label_binary, return_counts=True)}")

    return features, label_binary, label_attack


def prepare_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 64,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
):
    
    print(f"\n  Chia dữ liệu: test={test_size}, val={val_size}")

    # Train+Val / Test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        features, labels, test_size=test_size,
        random_state=random_state, stratify=labels,
    )

    # Train / Val
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=relative_val,
        random_state=random_state, stratify=y_trainval,
    )

    print(f"Train: {X_train.shape[0]:,} samples")
    print(f"Val:   {X_val.shape[0]:,} samples")
    print(f"Test:  {X_test.shape[0]:,} samples")

    # Chuyển sang Tensor
    def to_dataset(X, y, is_binary=True):
        X_t = torch.tensor(X, dtype=torch.float32)
        if is_binary:
            y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
        else:
            y_t = torch.tensor(y, dtype=torch.long)
        return TensorDataset(X_t, y_t)

    is_binary = len(np.unique(labels)) == 2 and set(np.unique(labels)).issubset({0, 1})

    train_ds = to_dataset(X_train, y_train, is_binary)
    val_ds = to_dataset(X_val, y_val, is_binary)
    test_ds = to_dataset(X_test, y_test, is_binary)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"      → Batch size: {batch_size}")
    print(f"      → Train batches: {len(train_loader)}")

    return train_loader, val_loader, test_loader



#  2. WEIGHTED LOSS

def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    classes, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    n_classes = len(classes)

    weights = n_samples / (n_classes * counts)
    weights_tensor = torch.tensor(weights, dtype=torch.float32)

    print(f"\n  Class Weights (xử lý imbalanced data):")
    for cls, cnt, w in zip(classes, counts, weights):
        pct = cnt / n_samples * 100
        print(f"      Class {cls}: {cnt:>8,} samples ({pct:5.1f}%) → weight = {w:.4f}")

    return weights_tensor


def create_weighted_loss(labels: np.ndarray, mode: str = "binary"):
    
    weights = compute_class_weights(labels)

    if mode == "binary":
        pos_weight = weights[1] / weights[0]
        print(f"pos_weight (attack/benign): {pos_weight:.4f}")
        # Tạo loss có weight: phóng đại loss của class thiểu số
        loss_fn = WeightedBCELoss(pos_weight=pos_weight)
    else:
        # CrossEntropyLoss hỗ trợ weight trực tiếp
        loss_fn = nn.CrossEntropyLoss(weight=weights)

    return loss_fn


class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Weight mỗi sample: positive → pos_weight, negative → 1.0
        weight = torch.where(target == 1.0, self.pos_weight, 1.0)
        bce = -(target * torch.log(pred + 1e-8) +
                (1 - target) * torch.log(1 - pred + 1e-8))
        return (weight * bce).mean()



#  3. EVALUATION

def evaluate(model: HybridQuantumIDS, data_loader: DataLoader, loss_fn, device: str = "cpu"):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = loss_fn(outputs, y_batch)
            total_loss += loss.item()
            n_batches += 1

            # Dự đoán nhãn
            if model.mode == "binary":
                preds = (outputs >= 0.5).long().squeeze(-1)
                labels = y_batch.long().squeeze(-1)
            else:
                preds = torch.argmax(outputs, dim=-1)
                labels = y_batch

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    avg_loss = total_loss / max(n_batches, 1)
    acc = accuracy_score(y_true, y_pred)

    # F1: binary → mặc định, multi → macro average
    f1_avg = "binary" if model.mode == "binary" else "macro"
    f1 = f1_score(y_true, y_pred, average=f1_avg, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_score": f1,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def print_evaluation(metrics: dict, dataset_name: str = "Test"):
    """In kết quả đánh giá """
    print(f"\n  {'─' * 60}")
    print(f"  Đánh giá trên tập {dataset_name}:")
    print(f"  {'─' * 60}")
    print(f"      → Loss:     {metrics['loss']:.6f}")
    print(f"      → Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"      → F1-score: {metrics['f1_score']:.4f}")

    # Confusion Matrix
    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>12}", end="")
    for j in range(cm.shape[1]):
        print(f"  Pred_{j:>2}", end="")
    print()
    for i in range(cm.shape[0]):
        print(f"  True_{i:>2}   ", end="")
        for j in range(cm.shape[1]):
            print(f"  {cm[i, j]:>6,}", end="")
        print()

    print(f"  {'─' * 60}")


def print_classification_report(metrics: dict, label_names: list = None):
    """In classification report chi tiết từ sklearn."""
    report = classification_report(
        metrics["y_true"], metrics["y_pred"],
        target_names=label_names, zero_division=0,
    )
    print(f"\n  Classification Report:")
    print(report)



#  4. CHECKPOINT

def save_checkpoint(
    model: HybridQuantumIDS,
    optimizer,
    epoch: int,
    metrics: dict,
    path: str,
):
    
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "accuracy": metrics["accuracy"],
        "f1_score": metrics["f1_score"],
        "loss": metrics["loss"],
        "config": {
            "n_qubits": model.n_qubits,
            "n_layers": model.n_layers,
            "mode": model.mode,
            "n_classes": model.n_classes,
        },
    }

    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {os.path.abspath(path)}")


def load_checkpoint(path: str, device: str = "cpu"):
    print(f"\n  Load checkpoint từ {path}")
    checkpoint = torch.load(path, map_location=device)

    config = checkpoint["config"]
    model = create_model(
        n_qubits=config["n_qubits"],
        n_layers=config["n_layers"],
        mode=config["mode"],
        n_classes=config.get("n_classes", 2),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    print(f"Epoch:    {checkpoint['epoch']}")
    print(f"Accuracy: {checkpoint['accuracy']:.4f}")
    print(f"F1-score: {checkpoint['f1_score']:.4f}")

    return model, checkpoint



#  5. TRAINING LOOP

def train(
    model: HybridQuantumIDS,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 20,
    lr: float = 0.001,
    device: str = "cpu",
    checkpoint_dir: str = CHECKPOINT_DIR,
    checkpoint_path: str = None,
    use_weighted_loss: bool = True,
    train_labels: np.ndarray = None,
):
    
    print(f"\n{'=' * 70}")
    print(f"  TRAINING — Hybrid Quantum IDS")
    print(f"{'=' * 70}")
    print(f"  Optimizer:  Adam (lr={lr})")
    print(f"  Epochs:     {n_epochs}")
    print(f"  Device:     {device}")
    print(f"  Mode:       {model.mode}")

    model = model.to(device)

    # ── Optimizer ──
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ── Loss Function ──
    if use_weighted_loss and train_labels is not None:
        loss_fn = create_weighted_loss(train_labels, mode=model.mode)
    else:
        loss_fn = model.get_loss_function()
        print(f"\n  Loss: {loss_fn.__class__.__name__} (không weighted)")

    # ── Training History ──
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": [],
    }

    best_accuracy = 0.0
    best_epoch = 0
    if checkpoint_path is None:
        checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")

    print(f"\n{'─' * 70}")
    print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>10} | "
          f"{'Val Acc':>8} | {'Val F1':>8} | {'Status':>10}")
    print(f"  {'─' * 64}")

    total_start = time.time()

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()

        # ── Train Phase ──
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = loss_fn(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            n_train_batches += 1

        avg_train_loss = train_loss_sum / max(n_train_batches, 1)

        # ── Validation Phase ──
        val_metrics = evaluate(model, val_loader, loss_fn, device)

        # ── Lưu history ──
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_score"])

        # ── Checkpoint: lưu model tốt nhất ──
        status = ""
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, val_metrics, checkpoint_path)
            status = "✓ BEST"

        epoch_time = time.time() - epoch_start

        print(f"  {epoch:>6} | {avg_train_loss:>11.6f} | {val_metrics['loss']:>10.6f} | "
              f"{val_metrics['accuracy']:>7.4f} | {val_metrics['f1_score']:>7.4f} | "
              f"{status:>10}  ({epoch_time:.1f}s)")

    total_time = time.time() - total_start

    print(f"\n{'─' * 70}")
    print(f"  Huấn luyện hoàn tất trong {total_time:.1f} giây")
    print(f"  Best accuracy: {best_accuracy:.4f} (epoch {best_epoch})")
    print(f"  Checkpoint: {os.path.abspath(checkpoint_path)}")
    print(f"{'=' * 70}")

    return history



#  6. FULL PIPELINE

def training_pipeline(
    data_path: str = PROCESSED_DATA_PATH,
    mode: str = "binary",
    n_qubits: int = 10,
    n_layers: int = 3,
    n_classes: int = 10,
    n_epochs: int = 20,
    batch_size: int = 64,
    lr: float = 0.001,
    test_size: float = 0.2,
    val_size: float = 0.1,
    sample_size: int = None,
    run_id: str = None,
):
    
    start = time.time()

    # 1. Load dữ liệu
    features, label_binary, label_attack = load_processed_data(data_path)

    # Subsampling nếu dataset quá lớn
    if sample_size is not None and sample_size < len(features):
        print(f"\n  Subsampling: {len(features):,} → {sample_size:,} mẫu (stratified)")
        from sklearn.model_selection import train_test_split as _split
        # Dùng label_binary để stratify (đảm bảo cân bằng tỉ lệ class)
        keep_ratio = sample_size / len(features)
        _, features, _, label_binary, _, label_attack = _split(
            features, label_binary, label_attack,
            test_size=keep_ratio, random_state=42, stratify=label_binary,
        )
        print(f"Samples sau subsampling: {len(features):,}")

    # Chọn nhãn theo mode
    if mode == "binary":
        labels = label_binary.astype(np.float32)
    else:
        # Encode label_attack thành số nguyên
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        labels = le.fit_transform(label_attack)
        n_classes = len(le.classes_)
        print(f"\nAttack classes ({n_classes}):")
        for i, name in enumerate(le.classes_):
            print(f"{i}: {name}")

    # 2. Tạo DataLoaders
    train_loader, val_loader, test_loader = prepare_dataloaders(
        features, labels, batch_size=batch_size,
        test_size=test_size, val_size=val_size,
    )

    # Lấy train labels để tính class weights
    train_labels = []
    for _, y_batch in train_loader:
        if mode == "binary":
            train_labels.extend(y_batch.squeeze(-1).numpy())
        else:
            train_labels.extend(y_batch.numpy())
    train_labels = np.array(train_labels)

    # 3. Tạo model
    model = create_model(
        n_qubits=n_qubits, n_layers=n_layers,
        mode=mode, n_classes=n_classes,
    )
    model.summary()

    # 4. Train
    # Đặt tên checkpoint theo run_id
    if run_id:
        ckpt_dir = CHECKPOINT_DIR
        ckpt_path = os.path.join(ckpt_dir, f"best_model_{run_id}.pth")
    else:
        ckpt_dir = CHECKPOINT_DIR
        ckpt_path = os.path.join(ckpt_dir, "best_model.pth")

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=n_epochs,
        lr=lr,
        use_weighted_loss=True,
        train_labels=train_labels,
        checkpoint_path=ckpt_path,
    )

    # 5. Evaluate trên test set bằng model tốt nhất
    print(f"\n{'=' * 70}")
    print(f"  ĐÁNH GIÁ TRÊN TẬP TEST (best model)")
    print(f"{'=' * 70}")

    best_model, _ = load_checkpoint(ckpt_path)

    # Cần tạo lại loss function cho evaluation
    if mode == "binary":
        eval_loss_fn = nn.BCELoss()
    else:
        eval_loss_fn = nn.CrossEntropyLoss()

    test_metrics = evaluate(best_model, test_loader, eval_loss_fn)
    print_evaluation(test_metrics, "Test")

    if mode == "multi":
        print_classification_report(test_metrics, label_names=list(le.classes_))
    else:
        print_classification_report(test_metrics, label_names=["Benign", "Attack"])

    # 6. Lưu run log vào results/logs/
    save_run_log(
        run_id=run_id,
        config={
            "mode": mode,
            "n_qubits": n_qubits,
            "n_layers": n_layers,
            "n_classes": n_classes,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "sample_size": sample_size,
            "data_path": data_path,
        },
        history=history,
        test_metrics=test_metrics,
        checkpoint_path=ckpt_path,
    )

    elapsed = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"  HOÀN TẤT trong {elapsed:.1f} giây")
    print(f"{'=' * 70}")

    return history, test_metrics


def save_run_log(
    run_id: str,
    config: dict,
    history: dict,
    test_metrics: dict,
    checkpoint_path: str,
):
    
    os.makedirs(LOGS_DIR, exist_ok=True)

    log_filename = f"run_{run_id}.json" if run_id else "run_latest.json"
    log_path = os.path.join(LOGS_DIR, log_filename)

    log_data = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "training_history": {
            "train_loss": [round(v, 6) for v in history["train_loss"]],
            "val_loss": [round(v, 6) for v in history["val_loss"]],
            "val_accuracy": [round(v, 4) for v in history["val_accuracy"]],
            "val_f1": [round(v, 4) for v in history["val_f1"]],
        },
        "test_results": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "f1_score": round(test_metrics["f1_score"], 4),
            "loss": round(test_metrics["loss"], 6),
            "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
        },
        "checkpoint_path": os.path.abspath(checkpoint_path),
    }

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)

    print(f"\nRun log saved: {os.path.abspath(log_path)}")


if __name__ == "__main__":
    training_pipeline(mode="binary", n_epochs=10)
