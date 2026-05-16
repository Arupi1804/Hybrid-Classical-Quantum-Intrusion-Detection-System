import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, MinMaxScaler


# Đường dẫn
RAW_DATA_PATH = os.path.join("data", "raw", "CIC-ToN-IoT-V2.parquet")
INTERIM_DIR = os.path.join("data", "interim")
INTERIM_DATA_PATH = os.path.join(INTERIM_DIR, "interim_ToN_IoT_v2.parquet")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    print(f"      → Shape: {df.shape}")
    print(f"      → Columns: {len(df.columns)}")
    return df


def separate_features_labels(df: pd.DataFrame):
    
    label_binary = df["Label"].copy()
    label_attack = df["Attack"].copy()

    # Loại bỏ cột nhãn, chỉ giữ features numeric
    feature_cols = [c for c in df.columns if c not in ("Label", "Attack")]
    features = df[feature_cols].copy()

    # Chuyển tất cả về float64 để tránh lỗi khi tính toán
    features = features.astype(np.float64)

    print(f"Features: {features.shape[1]} cột")
    print(f"Label (binary): {label_binary.value_counts().to_dict()}")
    print(f"Attack types: {label_attack.nunique()} loại")

    return features, label_binary, label_attack


def clean_data(features: pd.DataFrame) -> pd.DataFrame:

    # Thay thế inf bằng NaN
    inf_count = np.isinf(features).sum().sum()
    features.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Đếm NaN sau khi thay thế
    nan_count = features.isnull().sum().sum()
    print(f"Inf values thay thế: {inf_count}")
    print(f"NaN values tổng: {nan_count}")

    # Điền NaN bằng median (robust với outlier)
    if nan_count > 0:
        features.fillna(features.median(), inplace=True)
    return features


def log_transform(features: pd.DataFrame) -> pd.DataFrame:
    transformed = np.sign(features) * np.log1p(np.abs(features))
    return pd.DataFrame(transformed, columns=features.columns, index=features.index)


def robust_scale(features: pd.DataFrame) -> pd.DataFrame:
    scaler = RobustScaler()
    scaled = scaler.fit_transform(features)

    print(f"Median range: [{np.min(scaler.center_):.4f}, {np.max(scaler.center_):.4f}]")
    print(f"IQR range: [{np.min(scaler.scale_):.4f}, {np.max(scaler.scale_):.4f}]")

    return pd.DataFrame(scaled, columns=features.columns, index=features.index)


def rescale_minmax(features: pd.DataFrame) -> pd.DataFrame:
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    scaled = scaler.fit_transform(features)

    print(f"Min sau rescale: {np.min(scaled):.4f}")
    print(f"Max sau rescale: {np.max(scaled):.4f}")
    print(f"Range: [0, π] ≈ [0, {np.pi:.4f}]")

    return pd.DataFrame(scaled, columns=features.columns, index=features.index)


def print_samples(features: pd.DataFrame, label_binary: pd.Series, label_attack: pd.Series, n: int = 5):
    print(f"\n{'─' * 70}")
    print(f"({n} mẫu đầu tiên)")
    print(f"{'─' * 70}")

    sample_features = features.head(n)
    sample_labels = label_binary.head(n)
    sample_attacks = label_attack.head(n)

    # In thống kê tổng quan
    print(f"\n  Thống kê features (toàn bộ dataset):")
    print(f"Min:  {features.min().min():.4f}")
    print(f"Max:  {features.max().max():.4f}")
    print(f"Mean: {features.mean().mean():.4f}")

    # In từng mẫu
    for i in range(n):
        row = sample_features.iloc[i]
        label = sample_labels.iloc[i]
        attack = sample_attacks.iloc[i]
        # Chỉ hiển thị 6 features đầu tiên để dễ đọc
        first_cols = row.index[:6].tolist()
        vals = ", ".join([f"{col}={row[col]:.4f}" for col in first_cols])
        print(f"\n  Mẫu {i+1} | Label={label} | Attack={attack}")
        print(f"      [{vals}, ...]")

    print(f"\n{'─' * 70}")


def save_processed_data(
    features: pd.DataFrame,
    label_binary: pd.Series,
    label_attack: pd.Series,
    output_path: str,
):
    print(f"\nĐang lưu dữ liệu đã xử lý vào {output_path}...")

    # Tạo thư mục nếu chưa có
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Ghép lại
    result = features.copy()
    result["Label"] = label_binary.values
    result["Attack"] = label_attack.values

    result.to_parquet(output_path, index=False)

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"      → Shape: {result.shape}")
    print(f"      → File size: {file_size_mb:.1f} MB")
    print(f"      → Saved to: {os.path.abspath(output_path)}")
    print(f"      → Lưu thành công!")

    return result


def preprocess_pipeline(
    raw_path: str = RAW_DATA_PATH,
    output_path: str = INTERIM_DATA_PATH,
) -> pd.DataFrame:

    start = time.time()

    # 1. Load
    df = load_data(raw_path)

    # 2. Tách features và labels
    features, label_binary, label_attack = separate_features_labels(df)

    # 3. Clean (inf, NaN)
    features = clean_data(features)

    # 4. Log Transform
    features = log_transform(features)

    # 5. Robust Scaler
    features = robust_scale(features)

    # 6. Rescale (Min-Max) → [0, π] cho quantum angle encoding
    features = rescale_minmax(features)

    # 7. In mẫu dữ liệu sau tiền xử lý
    print_samples(features, label_binary, label_attack, n=5)

    # 8. Lưu kết quả vào data/interim
    result = save_processed_data(features, label_binary, label_attack, output_path)

    elapsed = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"  HOÀN TẤT trong {elapsed:.1f} giây")
    print(f"{'=' * 70}")

    return result


if __name__ == "__main__":
    preprocess_pipeline()
