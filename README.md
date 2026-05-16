# ⚛ Quantum IDS — Hybrid Quantum-Classical Intrusion Detection System

Hệ thống phát hiện xâm nhập mạng (IDS) sử dụng mô hình **lai Quantum-Classical** xây dựng trên PennyLane + PyTorch. Mô hình kết hợp **Variational Quantum Circuit (VQC)** với mạng neural cổ điển để phân loại lưu lượng mạng thành Benign/Attack.

## 📁 Cấu trúc dự án

```
quantum_ids_project/
├── main.py                          # ← Pipeline chính (entry point)
├── configs/
│   └── config.yaml                  # File cấu hình YAML
├── data/
│   ├── raw/                         # Dữ liệu gốc (.parquet)
│   ├── interim/                     # Dữ liệu sau tiền xử lý
│   └── processed/                   # Dữ liệu sau PCA (sẵn sàng train)
├── src/
│   ├── preprocessing.py             # Tiền xử lý: Clean → Log → Robust → MinMax [0, π]
│   ├── feature_selection.py         # Giảm chiều bằng PCA
│   ├── quantum_circuit.py           # Mạch lượng tử VQC (PennyLane)
│   ├── model.py                     # Mô hình Hybrid Quantum-Classical
│   └── trainer.py                   # Huấn luyện + Đánh giá + Checkpoint
├── results/
│   ├── models/                      # Model checkpoints (.pth)
│   └── pca_cumulative_variance.png  # Biểu đồ PCA
└── notebooks/                       # Jupyter notebooks (thử nghiệm)
```

## 🔄 Pipeline hoạt động

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  STEP 1      │     │  STEP 2      │     │  STEP 3      │
│  Preprocess  │ ──→ │  PCA         │ ──→ │  Train &     │
│              │     │              │     │  Evaluate    │
│  data/raw    │     │  data/interim│     │  data/       │
│  → data/     │     │  → data/     │     │  processed   │
│    interim   │     │    processed │     │  → model     │
└──────────────┘     └──────────────┘     └──────────────┘
```

### Step 1: Preprocessing (`src/preprocessing.py`)
- Loại bỏ giá trị **Inf**, fill **NaN** bằng median
- **Log Transform**: `log1p(|x|) × sign(x)` — giảm skewness và outlier
- **Robust Scaler**: chuẩn hóa bằng median + IQR (kháng outlier)
- **MinMax Scaler**: đưa giá trị về **[0, π]** — phù hợp angle encoding trên mạch lượng tử

### Step 2: PCA Feature Selection (`src/feature_selection.py`)
- Giảm số features xuống **n thành phần chính** (mặc định: 10)
- Số PCA components = số qubits trên mạch lượng tử
- Vẽ biểu đồ **Cumulative Explained Variance** để đánh giá thông tin mất mát
- Kết quả lưu vào `data/processed/`

### Step 3: Training & Evaluation (`src/trainer.py`)

#### Mạch lượng tử (VQC):
```
Input x ∈ [0,π]ⁿ → AngleEmbedding(RX) → StronglyEntanglingLayers × L → ⟨Z₁⟩...⟨Zₙ⟩
```

#### Mô hình Hybrid:
```
Input(n) → QuantumLayer(TorchLayer) → Classical Head(Linear) → Output
```

- **Binary mode**: 1 output + Sigmoid → {Benign, Attack}
- **Multi-class mode**: K outputs + Softmax → {Attack types}
- **Weighted Cross Entropy Loss**: xử lý mất cân bằng dữ liệu
- **Model checkpoint**: tự động lưu model tốt nhất theo accuracy

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt thư viện

```bash
pip install pennylane torch scikit-learn pandas matplotlib pyyaml
```

### 2. Chuẩn bị dữ liệu

Đặt file dữ liệu CIC-ToN-IoT-V2 vào `data/raw/`:
```
data/raw/CIC-ToN-IoT-V2.parquet
```

### 3. Chạy pipeline

#### Cách 1: Cấu hình mặc định
```bash
python main.py
```

#### Cách 2: Tùy chỉnh từ dòng lệnh
```bash
# Tùy chỉnh qubits, learning rate, batch size
python main.py --n_qubits 8 --lr 0.005 --batch_size 128

# Chạy 50 epochs
python main.py --n_epochs 50

# Multi-class mode
python main.py --mode multi

# Tùy chỉnh số tầng quantum
python main.py --n_qubits 10 --n_layers 4 --lr 0.001
```

#### Cách 3: Sử dụng file YAML
```bash
# Sử dụng config YAML
python main.py --config configs/config.yaml

# YAML + ghi đè learning rate từ dòng lệnh
python main.py --config configs/config.yaml --lr 0.01
```

#### Cách 4: Bỏ qua bước đã chạy
```bash
# Chỉ train (data đã processed sẵn)
python main.py --skip_preprocess --skip_pca

# Chỉ chạy PCA + train (data đã preprocess sẵn)
python main.py --skip_preprocess
```

### 4. Xem help
```bash
python main.py --help
```

## ⚙️ Tham số cấu hình

| Tham số | Mặc định | Mô tả |
|---|---|---|
| `--n_qubits` | 10 | Số qubits = số PCA components |
| `--n_layers` | 3 | Số tầng StronglyEntanglingLayers |
| `--lr` | 0.001 | Learning rate (Adam optimizer) |
| `--batch_size` | 64 | Kích thước batch |
| `--n_epochs` | 20 | Số epochs huấn luyện |
| `--mode` | binary | Chế độ: `binary` hoặc `multi` |
| `--n_classes` | 10 | Số lớp (khi mode=multi) |
| `--test_size` | 0.2 | Tỉ lệ tập test |
| `--val_size` | 0.1 | Tỉ lệ tập validation |
| `--config` | — | Đường dẫn file YAML config |
| `--skip_preprocess` | false | Bỏ qua preprocessing |
| `--skip_pca` | false | Bỏ qua PCA |

## 📊 Kết quả đầu ra

| File | Mô tả |
|---|---|
| `data/interim/interim_ToN_IoT_v2.parquet` | Dữ liệu sau preprocessing |
| `data/processed/processed_ToN_IoT.parquet` | Dữ liệu sau PCA |
| `results/models/best_model.pth` | Model checkpoint tốt nhất |
| `results/pca_cumulative_variance.png` | Biểu đồ PCA variance |

## 🧪 Chạy từng module riêng lẻ

```bash
# Chỉ preprocessing
python -m src.preprocessing

# Chỉ PCA
python -m src.feature_selection

# Chỉ test mạch lượng tử
python -m src.quantum_circuit

# Chỉ test mô hình
python -m src.model

# Chỉ training
python -m src.trainer
```

## 📐 Kiến trúc mô hình

```
                    HYBRID QUANTUM IDS
    ┌─────────────────────────────────────────────┐
    │                                             │
    │   Input: x ∈ [0, π]ⁿ (PCA features)        │
    │     │                                       │
    │     ▼                                       │
    │   ┌───────────────────────────────┐         │
    │   │  Quantum Layer (TorchLayer)   │         │
    │   │                               │         │
    │   │  AngleEmbedding (RX gates)    │         │
    │   │       ↓                       │         │
    │   │  StronglyEntanglingLayers     │         │
    │   │  (Rot + CNOT) × n_layers     │         │
    │   │       ↓                       │         │
    │   │  ⟨Z₁⟩, ⟨Z₂⟩, ..., ⟨Zₙ⟩      │         │
    │   └───────────────────────────────┘         │
    │     │                                       │
    │     ▼                                       │
    │   ┌───────────────────────────────┐         │
    │   │  Classical Head               │         │
    │   │                               │         │
    │   │  Binary:  Linear(n→1)+Sigmoid │         │
    │   │  Multi:   Linear(n→K)         │         │
    │   └───────────────────────────────┘         │
    │     │                                       │
    │     ▼                                       │
    │   Output: Benign / Attack                   │
    │                                             │
    └─────────────────────────────────────────────┘
```

## 📝 Ghi chú

- **Số qubits = số PCA components**: khi thay đổi `n_qubits`, `n_components` sẽ tự động đồng bộ
- **Weighted Loss**: tự động tính class weight từ phân phối nhãn → xử lý imbalanced data
- **Checkpoint**: chỉ lưu model có **accuracy cao nhất** trên tập validation
- **Config priority**: Mặc định < YAML < Dòng lệnh (dòng lệnh luôn ghi đè)
