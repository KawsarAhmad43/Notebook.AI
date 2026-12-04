"""Production PyTorch Seq2Seq GRU: Demonstrating the Fixed-Vector Bottleneck.

Trains a standard Encoder-Decoder GRU (no attention) to reverse random integer
sequences at lengths T = 10, 30, 80.
Shows:
1. Why compressing T tokens into a single final hidden vector h_T fails as T grows.
2. Mandatory `torch.nn.utils.clip_grad_norm_` in recurrent training loops.

Requires PyTorch (`pip install torch`).
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class Seq2SeqGRU(nn.Module):
        def __init__(self, vocab_size: int = 20, emb_dim: int = 32, hidden_dim: int = 64) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim)
            self.encoder = nn.GRU(emb_dim, hidden_dim, batch_first=True)
            self.decoder = nn.GRU(emb_dim, hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, vocab_size)

        def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
            # src: (B, T) -> encoder outputs final hidden state h_T: (1, B, H)
            _, h_T = self.encoder(self.emb(src))
            # Bottleneck: decoder ONLY sees h_T (a single fixed-size vector!)
            dec_out, _ = self.decoder(self.emb(tgt_in), h_T)
            return self.head(dec_out)


def run_bottleneck_experiment(seq_len: int, steps: int = 300) -> float:
    if torch is None:
        raise RuntimeError("PyTorch is required to run seq2seq_bottleneck_pytorch.py")

    torch.manual_seed(42)
    vocab_size = 20
    bos_id = 0
    model = Seq2SeqGRU(vocab_size=vocab_size, emb_dim=32, hidden_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(steps):
        src = torch.randint(1, vocab_size, (64, seq_len))
        tgt = torch.flip(src, dims=[1])
        bos = torch.full((64, 1), bos_id, dtype=torch.long)
        tgt_in = torch.cat([bos, tgt[:, :-1]], dim=1)

        logits = model(src, tgt_in)  # (B, T, V)
        loss = loss_fn(logits.reshape(-1, vocab_size), tgt.reshape(-1))

        opt.zero_grad()
        loss.backward()
        # Critical in RNN/GRU/LSTM training to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

    # Evaluate exact token accuracy
    with torch.no_grad():
        src = torch.randint(1, vocab_size, (256, seq_len))
        tgt = torch.flip(src, dims=[1])
        bos = torch.full((256, 1), bos_id, dtype=torch.long)
        tgt_in = torch.cat([bos, tgt[:, :-1]], dim=1)
        preds = model(src, tgt_in).argmax(dim=-1)
        acc = (preds == tgt).float().mean().item()
    return acc


if __name__ == "__main__":
    if torch is None:
        print("PyTorch not installed in this environment. Install torch to run GPU/CPU Seq2Seq benchmark.")
    else:
        for length in [10, 30, 80]:
            acc = run_bottleneck_experiment(seq_len=length, steps=300)
            print(f"Seq2Seq GRU Reversal (T={length:2d}): token_acc={acc * 100:.1f}%")
