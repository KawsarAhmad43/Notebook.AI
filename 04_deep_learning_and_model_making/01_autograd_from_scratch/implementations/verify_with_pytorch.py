"""
Cross-checks our from-scratch Value and Tensor autograd engines against PyTorch.
If PyTorch is not installed, prints a clear message instead of crashing.
"""

from scalar_autograd import Value
from tensor_autograd import Tensor


def main() -> None:
    try:
        import torch
    except ImportError:
        print("PyTorch not installed in this environment; skipping torch cross-check.")
        return

    # 1. Scalar expression check
    x_v = Value(-4.0)
    z_v = 2 * x_v + 2 + x_v
    q_v = z_v.relu() + z_v * x_v
    h_v = (z_v * z_v).relu()
    y_v = h_v + q_v + q_v * x_v
    y_v.backward()

    x_t = torch.tensor([-4.0], dtype=torch.float64, requires_grad=True)
    z_t = 2 * x_t + 2 + x_t
    q_t = z_t.relu() + z_t * x_t
    h_t = (z_t * z_t).relu()
    y_t = h_t + q_t + q_t * x_t
    y_t.backward()

    assert abs(y_v.data - y_t.item()) < 1e-6
    assert abs(x_v.grad - x_t.grad.item()) < 1e-6
    print(f"Scalar match: val={y_v.data:.4f}, grad={x_v.grad:.4f}")

    # 2. 2D MatMul + Broadcast Bias + Tanh + MSE check
    x_data = [[1.0, -2.0], [0.5, 3.0]]
    w_data = [[0.2, -0.4, 0.1], [0.5, 0.3, -0.2]]
    b_data = [[0.1, -0.1, 0.2]]
    y_data = [[0.5, 0.0, -0.5], [1.0, -1.0, 0.0]]

    xt = Tensor(x_data)
    wt = Tensor(w_data)
    bt = Tensor(b_data)
    yt = Tensor(y_data)
    loss_custom = ((xt @ wt + bt).tanh()).mse_loss(yt)
    loss_custom.backward()

    xp = torch.tensor(x_data, dtype=torch.float64)
    wp = torch.tensor(w_data, dtype=torch.float64, requires_grad=True)
    bp = torch.tensor(b_data, dtype=torch.float64, requires_grad=True)
    yp = torch.tensor(y_data, dtype=torch.float64)
    loss_torch = torch.nn.functional.mse_loss(torch.tanh(xp @ wp + bp), yp)
    loss_torch.backward()

    for i in range(2):
        for j in range(3):
            assert abs(wt.grad[i][j] - wp.grad[i, j].item()) < 1e-6
    for j in range(3):
        assert abs(bt.grad[0][j] - bp.grad[0, j].item()) < 1e-6
    print("Tensor MatMul + Broadcast Bias gradients match PyTorch to < 1e-6!")


if __name__ == "__main__":
    main()
