"""
main.py - Pipeline chính cho Quantum Intrusion Detection System

Chạy toàn bộ pipeline:
    Load Data → Preprocess → PCA → Init Model → Train → Evaluate

Hỗ trợ 2 cách cấu hình:
    1. Dòng lệnh (argparse):
       python main.py --n_qubits 10 --lr 0.001 --batch_size 64

    2. File YAML (configs/config.yaml):
       python main.py --config configs/config.yaml

Tham số dòng lệnh sẽ ghi đè lên config YAML nếu cả hai được cung cấp.
"""

import os
import sys
import argparse
import time
from datetime import datetime

# Đảm bảo import từ thư mục gốc dự án
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def generate_run_id() -> str:
    """Tạo run_id duy nhất từ timestamp hiện tại. Ví dụ: 20260514_225639"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ─── Cấu hình mặc định ───────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    # Đường dẫn
    "raw_data_path": os.path.join("data", "raw", "CIC-ToN-IoT-V2.parquet"),
    "interim_data_path": os.path.join("data", "interim", "interim_ToN_IoT.parquet"),
    "processed_data_path": os.path.join("data", "processed", "processed_ToN_IoT.parquet"),

    # PCA
    "n_components": 10,       # Số thành phần PCA = số qubits

    # Model
    "n_qubits": 10,           # Số qubits (phải = n_components)
    "n_layers": 3,            # Số tầng quantum
    "mode": "binary",         # "binary" hoặc "multi"
    "n_classes": 10,          # Số lớp (chỉ dùng khi mode="multi")

    # Training
    "n_epochs": 20,           # Số epochs
    "batch_size": 64,         # Kích thước batch
    "lr": 0.001,              # Learning rate (Adam)
    "test_size": 0.2,         # Tỉ lệ test
    "val_size": 0.1,          # Tỉ lệ validation
    "sample_size": None,      # Số mẫu lấy từ dataset (None = toàn bộ)

    # Pipeline steps (cho phép bỏ qua bước đã chạy)
    "skip_preprocess": False,
    "skip_pca": False,
}


def load_yaml_config(path: str) -> dict:
    """Đọc cấu hình từ file YAML."""
    try:
        import yaml
    except ImportError:
        print("  ⚠ PyYAML chưa cài. Chạy: pip install pyyaml")
        print("  → Sử dụng cấu hình mặc định.\n")
        return {}

    if not os.path.exists(path):
        print(f"  ⚠ File config không tồn tại: {path}")
        print(f"  → Sử dụng cấu hình mặc định.\n")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print(f"  ✓ Đã đọc config từ {path}")
    return config or {}


def create_default_yaml():
    """Tạo file config YAML mặc định nếu chưa có."""
    config_dir = "configs"
    config_path = os.path.join(config_dir, "config.yaml")

    if os.path.exists(config_path):
        return

    os.makedirs(config_dir, exist_ok=True)

    yaml_content = """# ═══════════════════════════════════════════════════════════════
# Quantum IDS Configuration
# ═══════════════════════════════════════════════════════════════

# Đường dẫn dữ liệu
paths:
  raw_data_path: "data/raw/CIC-ToN-IoT-V2.parquet"
  interim_data_path: "data/interim/interim_ToN_IoT.parquet"
  processed_data_path: "data/processed/processed_ToN_IoT.parquet"

# PCA - Giảm chiều
pca:
  n_components: 10          # Số thành phần PCA (= số qubits)

# Quantum Model
model:
  n_qubits: 10              # Số qubits
  n_layers: 3               # Số tầng StronglyEntanglingLayers
  mode: "binary"            # "binary" hoặc "multi"
  n_classes: 10             # Số lớp (chỉ dùng khi mode="multi")

# Huấn luyện
training:
  n_epochs: 20              # Số epochs
  batch_size: 64            # Kích thước batch
  lr: 0.001                 # Learning rate (Adam optimizer)
  test_size: 0.2            # Tỉ lệ test split
  val_size: 0.1             # Tỉ lệ validation split

# Pipeline control
pipeline:
  skip_preprocess: false    # Bỏ qua bước tiền xử lý
  skip_pca: false           # Bỏ qua bước PCA
"""

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"  ✓ Tạo file config mặc định: {config_path}")


def parse_yaml_to_flat(yaml_config: dict) -> dict:
    """Chuyển nested YAML config thành flat dict."""
    flat = {}
    for section_key, section_val in yaml_config.items():
        if isinstance(section_val, dict):
            flat.update(section_val)
        else:
            flat[section_key] = section_val
    return flat


def parse_args():
    """Parse tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Quantum IDS — Hybrid Quantum-Classical Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  # Chạy toàn bộ pipeline với cấu hình mặc định
  python main.py

  # Tùy chỉnh từ dòng lệnh
  python main.py --n_qubits 8 --lr 0.005 --batch_size 128 --n_epochs 30

  # Sử dụng file config YAML
  python main.py --config configs/config.yaml

  # YAML + ghi đè một vài tham số
  python main.py --config configs/config.yaml --lr 0.01 --n_epochs 50

  # Chế độ multi-class
  python main.py --mode multi --n_classes 10

  # Bỏ qua bước đã chạy trước đó
  python main.py --skip_preprocess --skip_pca

  # Chỉ định file processed data để train
  python main.py --processed_data_path data/processed/my_data.parquet --skip_preprocess --skip_pca

  # Chỉ định file interim data để skip preprocess
  python main.py --interim_data_path data/interim/my_interim.parquet --skip_preprocess
        """,
    )

    # Config file
    parser.add_argument("--config", type=str, default=None,
                        help="Đường dẫn file YAML config (mặc định: không dùng)")

    # Quantum / PCA
    parser.add_argument("--n_qubits", type=int, default=None,
                        help=f"Số qubits = n_components PCA (mặc định: {DEFAULT_CONFIG['n_qubits']})")
    parser.add_argument("--n_layers", type=int, default=None,
                        help=f"Số tầng quantum (mặc định: {DEFAULT_CONFIG['n_layers']})")
    parser.add_argument("--n_components", type=int, default=None,
                        help="Số thành phần PCA (mặc định: bằng n_qubits)")

    # Model
    parser.add_argument("--mode", type=str, default=None, choices=["binary", "multi"],
                        help="Chế độ phân loại (mặc định: binary)")
    parser.add_argument("--n_classes", type=int, default=None,
                        help="Số lớp cho multi-class (mặc định: 10)")

    # Training
    parser.add_argument("--lr", type=float, default=None,
                        help=f"Learning rate (mặc định: {DEFAULT_CONFIG['lr']})")
    parser.add_argument("--batch_size", type=int, default=None,
                        help=f"Batch size (mặc định: {DEFAULT_CONFIG['batch_size']})")
    parser.add_argument("--n_epochs", type=int, default=None,
                        help=f"Số epochs (mặc định: {DEFAULT_CONFIG['n_epochs']})")

    # Data split
    parser.add_argument("--test_size", type=float, default=None,
                        help="Tỉ lệ test (mặc định: 0.2)")
    parser.add_argument("--val_size", type=float, default=None,
                        help="Tỉ lệ validation (mặc định: 0.1)")
    parser.add_argument("--sample_size", type=int, default=None,
                        help="Số mẫu lấy từ dataset (mặc định: toàn bộ). Dùng để demo nhanh.")

    # Pipeline control
    parser.add_argument("--skip_preprocess", action="store_true",
                        help="Bỏ qua bước tiền xử lý (dùng data/interim sẵn có)")
    parser.add_argument("--skip_pca", action="store_true",
                        help="Bỏ qua bước PCA (dùng data/processed sẵn có)")

    # Data paths
    parser.add_argument("--interim_data_path", type=str, default=None,
                        help="Đường dẫn file interim data (mặc định: data/interim/interim_ToN_IoT.parquet)")
    parser.add_argument("--processed_data_path", type=str, default=None,
                        help="Đường dẫn file processed data để train (mặc định: data/processed/processed_ToN_IoT.parquet)")

    return parser.parse_args()


def build_config(args) -> dict:
    """
    Xây dựng config cuối cùng theo thứ tự ưu tiên:
        Mặc định < YAML < Dòng lệnh
    """
    config = DEFAULT_CONFIG.copy()

    # 1. Đọc YAML (nếu có)
    if args.config:
        yaml_config = load_yaml_config(args.config)
        flat_yaml = parse_yaml_to_flat(yaml_config)
        for key, val in flat_yaml.items():
            if key in config and val is not None:
                config[key] = val

    # 2. Ghi đè bằng dòng lệnh
    cli_overrides = vars(args)
    for key, val in cli_overrides.items():
        if key == "config":
            continue
        if val is not None and key in config:
            config[key] = val

    # Handle skip flags từ argparse (store_true)
    if args.skip_preprocess:
        config["skip_preprocess"] = True
    if args.skip_pca:
        config["skip_pca"] = True

    # Handle data paths từ command line
    if args.interim_data_path is not None:
        config["interim_data_path"] = args.interim_data_path
    if args.processed_data_path is not None:
        config["processed_data_path"] = args.processed_data_path

    # Đồng bộ n_qubits và n_components
    if args.n_qubits is not None and args.n_components is None:
        config["n_components"] = config["n_qubits"]
    elif args.n_components is not None and args.n_qubits is None:
        config["n_qubits"] = config["n_components"]

    return config


def print_config(config: dict):
    """In cấu hình hiện tại."""
    print(f"\n  {'─' * 60}")
    print(f"  CẤU HÌNH PIPELINE")
    print(f"  {'─' * 60}")
    print(f"  Quantum:")
    print(f"      n_qubits    = {config['n_qubits']}")
    print(f"      n_layers    = {config['n_layers']}")
    print(f"      n_components = {config['n_components']} (PCA)")
    print(f"  Model:")
    print(f"      mode        = {config['mode']}")
    if config["mode"] == "multi":
        print(f"      n_classes   = {config['n_classes']}")
    print(f"  Training:")
    print(f"      lr          = {config['lr']}")
    print(f"      batch_size  = {config['batch_size']}")
    print(f"      n_epochs    = {config['n_epochs']}")
    print(f"      test_size   = {config['test_size']}")
    print(f"      val_size    = {config['val_size']}")
    print(f"  Pipeline:")
    print(f"      skip_preprocess = {config['skip_preprocess']}")
    print(f"      skip_pca        = {config['skip_pca']}")
    sample_str = f"{config['sample_size']:,}" if config['sample_size'] else "toàn bộ"
    print(f"      sample_size     = {sample_str}")
    print(f"  {'─' * 60}\n")


def main():
    """
    Pipeline chính:
        1. Preprocessing  — data/raw → data/interim (scale [0, π])
        2. PCA            — data/interim → data/processed (giảm chiều)
        3. Training       — Init model → Train → Evaluate → Checkpoint
    """
    # ═══ Banner ═══
    try:
        print()
        print("╔" + "═" * 68 + "╗")
        print("║" + " " * 68 + "║")
        print("║   ⚛  QUANTUM INTRUSION DETECTION SYSTEM (Quantum IDS)           ║")
        print("║   Hybrid Quantum-Classical Model for Network Security            ║")
        print("║" + " " * 68 + "║")
        print("╚" + "═" * 68 + "╝")
    except UnicodeEncodeError:
        print("\n=== QUANTUM INTRUSION DETECTION SYSTEM (Quantum IDS) ===\n")

    total_start = time.time()

    # ═══ Parse config ═══
    args = parse_args()
    create_default_yaml()
    config = build_config(args)

    #Tạo run_id và cập nhật đường dẫn
    run_id = generate_run_id()
    print(f"\n  Run ID: {run_id}")

    # Gắn run_id vào tên file để mỗi lần chạy sinh tệp mới
    # Trừ khi skip_preprocess/skip_pca, khi đó dùng file mặc định có sẵn
    if not config["skip_preprocess"] and args.interim_data_path is None:
        config["interim_data_path"] = os.path.join(
            "data", "interim", f"interim_ToN_IoT_{run_id}.parquet"
        )
    if not config["skip_pca"] and args.processed_data_path is None:
        config["processed_data_path"] = os.path.join(
            "data", "processed", f"processed_ToN_IoT_{run_id}.parquet"
        )
    config["run_id"] = run_id

    print_config(config)

    
    #  STEP 1: PREPROCESSING
    
    if not config["skip_preprocess"]:
        print("  STEP 1/3 — PREPROCESSING")
        
        from src.preprocessing import preprocess_pipeline
        preprocess_pipeline(
            raw_path=config["raw_data_path"],
            output_path=config["interim_data_path"],
        )
    else:
        print("\nSTEP 1 — PREPROCESSING: skipped")
        print(f"Sử dụng dữ liệu có sẵn: {config['interim_data_path']}")

    
    #  STEP 2: PCA (FEATURE SELECTION)
    
    if not config["skip_pca"]:
        print(f"  STEP 2/3 — PCA FEATURE SELECTION")
        print(f"  data/interim → data/processed ({config['n_components']} components)")

        from src.feature_selection import feature_selection_pipeline
        feature_selection_pipeline(
            interim_path=config["interim_data_path"],
            output_path=config["processed_data_path"],
            n_components=config["n_components"],
            plot_variance=True,
        )
    else:
        print("\nSTEP 2 — PCA: skipped")
        print(f"Sử dụng dữ liệu có sẵn: {config['processed_data_path']}")


    #  STEP 3: TRAINING & EVALUATION
    
    print(f"  STEP 3/3 — TRAINING & EVALUATION")
    print(f"  Mode: {config['mode']} | Qubits: {config['n_qubits']} | "
          f"Layers: {config['n_layers']} | LR: {config['lr']}")

    from src.trainer import training_pipeline
    history, test_metrics = training_pipeline(
        data_path=config["processed_data_path"],
        mode=config["mode"],
        n_qubits=config["n_qubits"],
        n_layers=config["n_layers"],
        n_classes=config["n_classes"],
        n_epochs=config["n_epochs"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        test_size=config["test_size"],
        val_size=config["val_size"],
        sample_size=config["sample_size"],
        run_id=run_id,
    )

    # ═══ Kết thúc ═══
    total_elapsed = time.time() - total_start

    checkpoint_name = f"best_model_{run_id}.pth"
    log_name = f"run_{run_id}.json"

    print()
    print(f"PIPELINE HOÀN TẤT trong {total_elapsed:.1f} giây"
          + " " * max(0, 39 - len(f"{total_elapsed:.1f}")) )
    print(f"Run ID:       {run_id}" + " " * (51 - len(run_id)) )
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}" + " " )
    print(f"Test F1-score: {test_metrics['f1_score']:.4f}" + " " )
    print(" " )
    print(f"Checkpoint: results/models/{checkpoint_name}" + " " * max(0, 39 - len(checkpoint_name)) )
    print(f"Log:        results/logs/{log_name}" + " " * max(0, 42 - len(log_name)) )
    print()


if __name__ == "__main__":
    main()
