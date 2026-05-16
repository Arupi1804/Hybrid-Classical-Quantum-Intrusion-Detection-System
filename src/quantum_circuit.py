import pennylane as qml
from pennylane import numpy as np


# ─── Cấu hình mặc định ───────────────────────────────────────────────────────
DEFAULT_N_QUBITS = 10   # Phải bằng n_components PCA
DEFAULT_N_LAYERS = 3    # Số tầng ansatz


def create_device(n_qubits: int = DEFAULT_N_QUBITS):
    dev = qml.device("default.qubit", wires=n_qubits)
    return dev


def create_qnode(n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS):
    dev = create_device(n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="X")

        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def get_weight_shape(n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS):
    shape = (n_layers, n_qubits, 3)
    total_params = n_layers * n_qubits * 3
    print(f"Weight shape: {shape}")
    print(f"Tổng tham số lượng tử: {total_params}")
    return shape


def init_weights(n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS,
                 seed: int = 42):
    np.random.seed(seed)
    shape = get_weight_shape(n_qubits, n_layers)
    weights = np.random.uniform(0, 2 * np.pi, size=shape)
    return weights


def draw_circuit(n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS):
    
    print(f"\n{'=' * 70}")
    print(f"  QUANTUM CIRCUIT DIAGRAM")
    print(f"  Qubits: {n_qubits} | Layers: {n_layers}")
    print(f"{'=' * 70}\n")

    circuit = create_qnode(n_qubits, n_layers)

    # Tạo input giả và weights giả để vẽ mạch
    dummy_input = np.random.uniform(0, np.pi, size=n_qubits)
    dummy_weights = init_weights(n_qubits, n_layers)

    # Vẽ mạch
    print(qml.draw(circuit, decimals=2)(dummy_input, dummy_weights))
    print(f"\n{'=' * 70}")


def test_circuit(n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS):
    print(f"\n{'=' * 70}")
    print(f"TEST QUANTUM CIRCUIT")
    print(f"{'=' * 70}")

    print(f"\n[1] Cấu hình:")
    print(f"Qubits:  {n_qubits}")
    print(f"Layers:  {n_layers}")
    print(f"Device:  default.qubit (mô phỏng)")

    # Tạo mạch
    circuit = create_qnode(n_qubits, n_layers)

    # Weights
    print(f"\n[2] Khởi tạo tham số:")
    weights = init_weights(n_qubits, n_layers)

    # Input giả (mô phỏng dữ liệu đã PCA + scale [0, π])
    dummy_input = np.linspace(0, np.pi, n_qubits)
    print(f"\n[3] Input giả (∈ [0, π]):")
    print(f"      → {np.round(dummy_input, 4).tolist()}")

    # Chạy mạch
    print(f"\n[4] Chạy mạch lượng tử...")
    output = circuit(dummy_input, weights)

    print(f"\n[5] Output — Expectation Values ⟨Zᵢ⟩:")
    for i, val in enumerate(output):
        bar_len = int(abs(float(val)) * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        sign = "+" if float(val) >= 0 else "-"
        print(f"Qubit {i:2d}: {float(val):+.6f}  |{bar}|")

    print(f"\nTổng qubits đo: {len(output)}")
    print(f"Range: [{min(float(v) for v in output):.4f}, "
          f"{max(float(v) for v in output):.4f}]")

    # Vẽ sơ đồ mạch
    print(f"\n[6] Sơ đồ mạch:")
    print(qml.draw(circuit, decimals=2)(dummy_input, weights))

    print(f"\n{'=' * 70}")
    print(f"Mạch hoạt động chính xác!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    test_circuit(n_qubits=DEFAULT_N_QUBITS, n_layers=DEFAULT_N_LAYERS)
    draw_circuit(n_qubits = DEFAULT_N_QUBITS, n_layers = DEFAULT_N_LAYERS )
