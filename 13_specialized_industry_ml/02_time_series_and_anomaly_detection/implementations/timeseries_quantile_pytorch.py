"""
Production-Pattern PyTorch Multi-Horizon Quantile Forecaster & Autoencoder Anomaly Detector
===========================================================================================
Covers:
1. Direct Multi-Horizon Quantile Forecaster (outputs P10, P50, P90 simultaneously
   for horizon H without recursive error accumulation).
2. Vectorized Pinball (Quantile) Loss in PyTorch.
3. Reconstruction-Error Autoencoder for Multivariate Time-Series Anomaly Detection.
"""

from typing import Sequence
import torch
import torch.nn as nn


def torch_pinball_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> torch.Tensor:
    """
    y_true: (B, H)
    y_pred: (B, H, Q)
    Returns mean pinball loss across batch, horizon, and quantiles.
    """
    q_tensor = torch.tensor(quantiles, device=y_pred.device, dtype=y_pred.dtype).view(
        1, 1, -1
    )
    err = y_true.unsqueeze(-1) - y_pred  # (B, H, Q)
    loss = torch.maximum(q_tensor * err, (q_tensor - 1.0) * err)
    return loss.mean()


class DirectMultiHorizonQuantileNet(nn.Module):
    """
    Takes a historical lookback window (B, L) and known future calendar features
    (B, H, C_fut), and directly predicts (B, H, Q) quantiles for all H future steps.
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        future_feat_dim: int,
        num_quantiles: int = 3,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.horizon = horizon
        self.num_quantiles = num_quantiles
        self.hist_encoder = nn.Sequential(
            nn.Linear(lookback, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + future_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_quantiles),
        )

    def forward(
        self, hist_x: torch.Tensor, future_feats: torch.Tensor
    ) -> torch.Tensor:
        # hist_x: (B, L), future_feats: (B, H, C_fut)
        ctx = self.hist_encoder(hist_x)  # (B, hidden_dim)
        ctx_expanded = ctx.unsqueeze(1).expand(-1, self.horizon, -1)  # (B, H, hidden)
        combined = torch.cat([ctx_expanded, future_feats], dim=-1)
        return self.head(combined)  # (B, H, Q)


class TimeSeriesAutoencoder(nn.Module):
    """
    Multivariate sliding-window Autoencoder for Anomaly Detection.
    Trains on normal windows; high MSE reconstruction error flags anomalies.
    """

    def __init__(self, window_len: int, n_channels: int, latent_dim: int = 8):
        super().__init__()
        flat_dim = window_len * n_channels
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, flat_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, window_len, n_channels)
        bsz, w, c = x.shape
        z = self.encoder(x.reshape(bsz, w * c))
        recon = self.decoder(z)
        return recon.reshape(bsz, w, c)

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=(1, 2))  # (B,)


if __name__ == "__main__":
    torch.manual_seed(0)
    bsz, lookback, horizon, c_fut = 32, 28, 7, 2
    hist = torch.randn(bsz, lookback)
    fut = torch.randn(bsz, horizon, c_fut)
    target = torch.randn(bsz, horizon)

    model = DirectMultiHorizonQuantileNet(lookback, horizon, c_fut)
    preds = model(hist, fut)
    loss = torch_pinball_loss(target, preds)
    print(f"Pred shape: {tuple(preds.shape)}, Pinball loss: {loss.item():.4f}")

    ae = TimeSeriesAutoencoder(window_len=14, n_channels=3)
    win = torch.randn(16, 14, 3)
    scores = ae.anomaly_score(win)
    print(f"Autoencoder anomaly score shape: {tuple(scores.shape)}")
