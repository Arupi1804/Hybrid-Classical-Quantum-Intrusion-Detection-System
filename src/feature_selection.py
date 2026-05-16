import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Đường dẫn
INTERIM_DATA_PATH = os.path.join("data", "interim", "interim_ToN_IoT_v2.parquet")
PROCESSED_DIR = os.path.join("data", "processed")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DIR, "processed_ToN_IoT.parquet")
RESULTS_DIR = "results"

# Số thành phần PCA mặc định (có thể cấu hình khi gọi hàm)
DEFAULT_N_COMPONENTS = 10


def load_interim_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu đã tiền xử lý từ data/interim."""
    print(f"\n[1] Đọc dữ liệu từ {path}")
    df = pd.read_parquet(path)
    print(f"      → Shape: {df.shape}")
    return df


def separate_features_labels(df: pd.DataFrame):
    """Tách features và labels từ DataFrame."""
    print(f"\n[2] Tách features và labels")

    label_binary = df["Label"].copy()
    label_attack = df["Attack"].copy()

    feature_cols = [c for c in df.columns if c not in ("Label", "Attack")]
    features = df[feature_cols].copy()

    print(f"Features: {features.shape[1]} cột")
    print(f"Samples:  {features.shape[0]} mẫu")
    print(f"Label distribution: {label_binary.value_counts().to_dict()}")

    return features, label_binary, label_attack


def apply_pca(features: pd.DataFrame, n_components: int) -> tuple:
    print(f"\n[3] Áp dụng PCA (n_components={n_components})")

    if n_components > features.shape[1]:
        print(f"n_components ({n_components}) > số features ({features.shape[1]})")
        print(f"Tự động giảm n_components = {features.shape[1]}")
        n_components = features.shape[1]

    pca = PCA(n_components=n_components, random_state=42)
    transformed = pca.fit_transform(features)

    # Tạo DataFrame với tên cột PC1, PC2, ...
    col_names = [f"PC{i+1}" for i in range(n_components)]
    features_pca = pd.DataFrame(transformed, columns=col_names, index=features.index)

    # Thống kê
    total_variance = np.sum(pca.explained_variance_ratio_) * 100
    print(f"Giảm từ {features.shape[1]} → {n_components} features")
    print(f"Tổng variance giữ lại: {total_variance:.2f}%")
    print(f"Variance mất mát: {100 - total_variance:.2f}%")
    print(f"Top-5 variance ratio: {pca.explained_variance_ratio_[:5].round(4).tolist()}")

    return features_pca, pca


def plot_cumulative_variance(pca: PCA, save_path: str = None):
    individual = pca.explained_variance_ratio_
    cumulative = np.cumsum(individual)
    n = len(individual)
    x = np.arange(1, n + 1)

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Bar chart: Individual Variance
    color_bar = "#6366f1"
    bars = ax1.bar(x, individual * 100, alpha=0.7, color=color_bar,
                   edgecolor="white", linewidth=0.5, label="Individual Variance")
    ax1.set_xlabel("Principal Component", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Individual Explained Variance (%)", fontsize=12,
                   fontweight="bold", color=color_bar)
    ax1.tick_params(axis="y", labelcolor=color_bar)
    ax1.set_xticks(x)
    ax1.set_xlim(0.3, n + 0.7)

    # ── Line chart: Cumulative Variance ──
    ax2 = ax1.twinx()
    color_line = "#ef4444"
    ax2.plot(x, cumulative * 100, color=color_line, marker="o", markersize=6,
             linewidth=2.5, label="Cumulative Variance", zorder=5)
    ax2.set_ylabel("Cumulative Explained Variance (%)", fontsize=12,
                   fontweight="bold", color=color_line)
    ax2.tick_params(axis="y", labelcolor=color_line)
    ax2.set_ylim(0, 105)

    # ── Đường tham chiếu 95% ──
    ax2.axhline(y=95, color="#22c55e", linestyle="--", linewidth=1.5, alpha=0.8)
    ax2.text(n * 0.85, 96, "95% threshold", color="#22c55e", fontsize=10,
             fontweight="bold", ha="center")

    # ── Annotate cumulative % trên mỗi điểm ──
    for i, (xi, yi) in enumerate(zip(x, cumulative * 100)):
        if i < 5 or i == n - 1:  # Chỉ label 5 cái đầu + cái cuối
            ax2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points",
                         xytext=(0, 12), ha="center", fontsize=8,
                         fontweight="bold", color=color_line)

    # ── Title và layout ──
    plt.title("PCA — Cumulative Explained Variance\n(Quantum IDS Feature Selection)",
              fontsize=14, fontweight="bold", pad=15)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)

    fig.tight_layout()

    # ── Lưu biểu đồ ──
    if save_path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(RESULTS_DIR, "pca_cumulative_variance.png")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"      → Biểu đồ đã lưu: {os.path.abspath(save_path)}")
    print(f"      → Tổng variance ({n} PCs): {cumulative[-1]*100:.2f}%")

    # Tìm số PC cần để đạt 95%
    n_95 = np.argmax(cumulative >= 0.95) + 1
    print(f"      → Số PC cần cho ≥95% variance: {n_95}")


def save_processed_data(
    features_pca: pd.DataFrame,
    label_binary: pd.Series,
    label_attack: pd.Series,
    output_path: str,
):

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = features_pca.copy()
    result["Label"] = label_binary.values
    result["Attack"] = label_attack.values

    result.to_parquet(output_path, index=False)

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Shape: {result.shape}")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Saved to: {os.path.abspath(output_path)}")
    print(f"DONE!")

    return result


def print_samples(features_pca: pd.DataFrame, label_binary: pd.Series,
                  label_attack: pd.Series, n: int = 5):
    print(f"\n{'─' * 70}")
    print(f"MẪU DỮ LIỆU SAU PCA ({n} mẫu đầu tiên)")
    print(f"{'─' * 70}")

    print(f"Thống kê PCA features:")
    print(f"Min:  {features_pca.min().min():.4f}")
    print(f"Max:  {features_pca.max().max():.4f}")
    print(f"Mean: {features_pca.mean().mean():.4f}")
    print(f"Std:  {features_pca.std().mean():.4f}")

    for i in range(min(n, len(features_pca))):
        row = features_pca.iloc[i]
        label = label_binary.iloc[i]
        attack = label_attack.iloc[i]
        # Hiển thị tối đa 6 PCs
        show_cols = row.index[:6].tolist()
        vals = ", ".join([f"{col}={row[col]:.4f}" for col in show_cols])
        suffix = ", ..." if len(row) > 6 else ""
        print(f"\n  Mẫu {i+1} | Label={label} | Attack={attack}")
        print(f"      [{vals}{suffix}]")

    print(f"\n{'─' * 70}")


def feature_selection_pipeline(
    interim_path: str = INTERIM_DATA_PATH,
    output_path: str = PROCESSED_DATA_PATH,
    n_components: int = DEFAULT_N_COMPONENTS,
    plot_variance: bool = True,
    plot_save_path: str = None,
) -> pd.DataFrame:


    start = time.time()

    # 1. Đọc dữ liệu
    df = load_interim_data(interim_path)

    # 2. Tách features & labels
    features, label_binary, label_attack = separate_features_labels(df)

    # 3. PCA
    features_pca, pca = apply_pca(features, n_components)

    # 4. Vẽ biểu đồ
    if plot_variance:
        plot_cumulative_variance(pca, save_path=plot_save_path)

    # 5. In mẫu
    print_samples(features_pca, label_binary, label_attack, n=5)

    # 6. Lưu kết quả
    result = save_processed_data(features_pca, label_binary, label_attack, output_path)

    elapsed = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"  HOÀN TẤT trong {elapsed:.1f} giây")
    print(f"  {features.shape[1]} features → {n_components} PCs")
    print(f"{'=' * 70}")

    return result


if __name__ == "__main__":
    feature_selection_pipeline(n_components=DEFAULT_N_COMPONENTS)
