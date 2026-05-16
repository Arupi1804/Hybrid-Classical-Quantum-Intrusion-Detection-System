import torch
import torch.nn as nn
import pennylane as qml

from src.quantum_circuit import (
    create_qnode,
    get_weight_shape,
    DEFAULT_N_QUBITS,
    DEFAULT_N_LAYERS,
)


class HybridQuantumIDS(nn.Module):
    def __init__(
        self,
        n_qubits: int = DEFAULT_N_QUBITS,
        n_layers: int = DEFAULT_N_LAYERS,
        mode: str = "binary",
        n_classes: int = 10,
    ):
        super().__init__()

        #Lưu cấu hình 
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.mode = mode
        self.n_classes = n_classes

        #Validate 
        assert mode in ("binary", "multi"), \
            f"mode phải là 'binary' hoặc 'multi', nhận được '{mode}'"
        if mode == "multi":
            assert n_classes >= 2, \
                f"n_classes phải >= 2 cho multi-class, nhận được {n_classes}"

        #1. Quantum Layer
        # Tạo QNode từ quantum_circuit.py
        qnode = create_qnode(n_qubits, n_layers)

        # Định nghĩa weight shapes cho TorchLayer
        # StronglyEntanglingLayers cần weights shape (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        # Bọc QNode thành PyTorch layer
        # TorchLayer tự động tạo nn.Parameter cho weights
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

        #2. Classical Head 
        if mode == "binary":
            # Binary: n_qubits → 1, Sigmoid để ra xác suất [0, 1]
            self.classical_head = nn.Sequential(
                nn.Linear(n_qubits, 1),
                nn.Sigmoid(),
            )
        else:
            # Multi-class: n_qubits → n_classes
            # KHÔNG dùng Softmax ở đây vì CrossEntropyLoss đã bao gồm LogSoftmax
            self.classical_head = nn.Sequential(
                nn.Linear(n_qubits, n_classes),
            )

        #Khởi tạo weights classical layer 
        self._init_classical_weights()

    def _init_classical_weights(self):
        #Khởi tạo weights cho các lớp Linear bằng Xavier Uniform.
        for module in self.classical_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Quantum layer: (batch, n_qubits) → (batch, n_qubits)
        # Mỗi sample trong batch được chạy qua mạch lượng tử
        # Output là expectation values ⟨Zᵢ⟩ ∈ [-1, 1]
        q_out = self.quantum_layer(x)

        # Classical head: (batch, n_qubits) → (batch, 1) hoặc (batch, n_classes)
        out = self.classical_head(q_out)

        return out

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
            if self.mode == "binary":
                return (out >= 0.5).long().squeeze(-1)
            else:
                return torch.argmax(out, dim=-1)

    def get_loss_function(self):
        if self.mode == "binary":
            return nn.BCELoss()
        else:
            return nn.CrossEntropyLoss()

    def count_parameters(self) -> dict:
        quantum_params = 0
        classical_params = 0

        for name, param in self.named_parameters():
            n = param.numel()
            if "quantum_layer" in name:
                quantum_params += n
            else:
                classical_params += n

        total = quantum_params + classical_params

        return {
            "quantum": quantum_params,
            "classical": classical_params,
            "total": total,
        }

    def summary(self):
        #In tóm tắt kiến trúc mô hình
        params = self.count_parameters()

        print(f"\n{'=' * 70}")
        print(f"  HYBRID QUANTUM IDS — MODEL SUMMARY")
        print(f"{'=' * 70}")
        print(f"\n  Cấu hình:")
        print(f"Mode:       {self.mode}")
        print(f"Qubits:     {self.n_qubits}")
        print(f"Layers:     {self.n_layers}")
        if self.mode == "multi":
            print(f"Classes:    {self.n_classes}")


        print(f"\n  Tham số:")
        print(f"Quantum:    {params['quantum']:,}"
              f"  ({self.n_layers}×{self.n_qubits}×3)")
        print(f"Classical:  {params['classical']:,}")
        print(f"Tổng:       {params['total']:,}")

        print(f"\n  Loss function: {self.get_loss_function().__class__.__name__}")
        print(f"{'=' * 70}")

    def switch_mode(self, new_mode: str, n_classes: int = None):
        assert new_mode in ("binary", "multi"), \
            f"mode phải là 'binary' hoặc 'multi', nhận được '{new_mode}'"

        if new_mode == "multi":
            if n_classes is None:
                n_classes = self.n_classes
            assert n_classes >= 2, f"n_classes phải >= 2, nhận được {n_classes}"
            self.n_classes = n_classes

        old_mode = self.mode
        self.mode = new_mode

        # Tạo lại classical head
        if new_mode == "binary":
            self.classical_head = nn.Sequential(
                nn.Linear(self.n_qubits, 1),
                nn.Sigmoid(),
            )
        else:
            self.classical_head = nn.Sequential(
                nn.Linear(self.n_qubits, self.n_classes),
            )

        self._init_classical_weights()

        print(f"Đã chuyển mode: {old_mode} → {new_mode}")
        if new_mode == "multi":
            print(f"Output: {self.n_classes} classes")
        else:
            print(f"Output: 1 (binary)")


def create_model(
    n_qubits: int = DEFAULT_N_QUBITS,
    n_layers: int = DEFAULT_N_LAYERS,
    mode: str = "binary",
    n_classes: int = 10,
) -> HybridQuantumIDS:
    model = HybridQuantumIDS(
        n_qubits=n_qubits,
        n_layers=n_layers,
        mode=mode,
        n_classes=n_classes,
    )
    return model


def test_model():
    """Test mô hình với dữ liệu giả cho cả hai chế độ."""
    import numpy as np

    n_qubits = 4   # Dùng ít qubits để test nhanh
    n_layers = 2
    batch_size = 8

    # Dữ liệu giả: (batch_size, n_qubits) ∈ [0, π]
    x = torch.rand(batch_size, n_qubits) * torch.pi

    # ── Test Binary Mode ──
    print("\n" + "=" * 70)
    print("TEST 1: BINARY MODE")
    print("=" * 70)

    model_bin = create_model(n_qubits=n_qubits, n_layers=n_layers, mode="binary")
    model_bin.summary()

    print(f"\nInput shape:  {x.shape}")
    out_bin = model_bin(x)
    print(f"Output shape: {out_bin.shape}")
    print(f"Output (P(attack)):")
    for i in range(min(3, batch_size)):
        print(f"Mẫu {i+1}: {out_bin[i].item():.6f}")

    pred_bin = model_bin.predict(x)
    print(f"Predictions: {pred_bin.tolist()}")

    # ── Test Multi-class Mode ──
    print("\n" + "=" * 70)
    print("TEST 2: MULTI-CLASS MODE")
    print("=" * 70)

    n_classes = 5
    model_multi = create_model(
        n_qubits=n_qubits, n_layers=n_layers,
        mode="multi", n_classes=n_classes,
    )
    model_multi.summary()

    print(f"\n  Input shape:  {x.shape}")
    out_multi = model_multi(x)
    print(f"  Output shape: {out_multi.shape}")
    print(f"  Output (logits) — 3 mẫu đầu:")
    for i in range(min(3, batch_size)):
        logits = out_multi[i].detach().numpy().round(4).tolist()
        print(f"      Mẫu {i+1}: {logits}")

    pred_multi = model_multi.predict(x)
    print(f"  Predictions: {pred_multi.tolist()}")

    # ── Test Switch Mode ──
    print("\n" + "=" * 70)
    print("  TEST 3: SWITCH MODE (binary → multi)")
    print("=" * 70)

    model_switch = create_model(n_qubits=n_qubits, n_layers=n_layers, mode="binary")
    print(f"\n  Trước khi switch:")
    out_before = model_switch(x)
    print(f"      Mode: {model_switch.mode}, Output shape: {out_before.shape}")

    model_switch.switch_mode("multi", n_classes=5)
    print(f"\n  Sau khi switch:")
    out_after = model_switch(x)
    print(f"      Mode: {model_switch.mode}, Output shape: {out_after.shape}")

    # ── Tham số ──
    print("\n" + "=" * 70)
    print("  TỔNG KẾT")
    print("=" * 70)
    params = model_switch.count_parameters()
    print(f"  Quantum params:   {params['quantum']}")
    print(f"  Classical params: {params['classical']}")
    print(f"  Total params:     {params['total']}")
    print(f"\nTất cả tests PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    test_model()
