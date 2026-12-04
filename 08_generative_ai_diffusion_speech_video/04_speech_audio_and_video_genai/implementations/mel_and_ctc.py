"""
From-scratch Log-Mel Spectrogram Extractor & CTC Greedy / Beam Decoder in PyTorch.

Demonstrates:
1. Hann-windowed STFT -> Power Spectrum -> Triangular Mel Filterbank -> Log-Mel.
2. Exact CTC greedy decoding (collapse consecutive repeats FIRST, then drop blank=0).
3. CTC prefix beam search over log-probability matrices.
"""

import math
import torch
import torch.nn.functional as F


def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000, n_fft: int = 400, n_mels: int = 80
) -> torch.Tensor:
    """Build triangular Mel filterbank matrix of shape [n_mels, n_fft // 2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = hz_to_mel(torch.tensor(0.0))
    mel_max = hz_to_mel(torch.tensor(sample_rate / 2.0))
    mel_pts = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)

    fb = torch.zeros(n_mels, n_freqs)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / (f_center - f_left + 1e-8)
        down = (f_right - fft_freqs) / (f_right - f_center + 1e-8)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def compute_log_mel(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
) -> torch.Tensor:
    """
    Convert waveform [B, T_samples] into log-mel spectrogram [B, n_mels, T_frames].
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # Frame signal: [B, T_frames, n_fft]
    frames = waveform.unfold(dimension=1, size=n_fft, step=hop_length)
    window = torch.hann_window(n_fft, device=waveform.device).view(1, 1, n_fft)
    windowed = frames * window

    # Real FFT -> power spectrum [B, T_frames, n_fft // 2 + 1]
    spec = torch.fft.rfft(windowed, n=n_fft, dim=-1)
    power = spec.real.pow(2) + spec.imag.pow(2)

    fb = build_mel_filterbank(sample_rate, n_fft, n_mels).to(waveform.device)
    mel = torch.matmul(power, fb.T)  # [B, T_frames, n_mels]
    log_mel = torch.log(torch.clamp(mel, min=1e-10))
    return log_mel.transpose(1, 2)  # [B, n_mels, T_frames]


def ctc_greedy_decode(token_ids: list[int], blank_id: int = 0) -> list[int]:
    """
    Exact CTC greedy decode:
      1. Collapse consecutive identical tokens.
      2. Remove blank_id tokens.
    """
    collapsed: list[int] = []
    prev = None
    for tok in token_ids:
        if tok != prev:
            collapsed.append(tok)
            prev = tok
    return [tok for tok in collapsed if tok != blank_id]


def _log_sum_exp(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_prefix_beam_search(
    log_probs: torch.Tensor, beam_width: int = 4, blank_id: int = 0
) -> list[int]:
    """
    CTC prefix beam search on log_probs of shape [T, V].
    Tracks (p_blank, p_non_blank) in log-space for each prefix.
    """
    T, V = log_probs.shape
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, float("-inf"))}

    for t in range(T):
        next_beam: dict[tuple[int, ...], tuple[float, float]] = {}

        def update(prefix: tuple[int, ...], pb_add: float, pnb_add: float) -> None:
            pb_cur, pnb_cur = next_beam.get(prefix, (float("-inf"), float("-inf")))
            next_beam[prefix] = (
                _log_sum_exp(pb_cur, pb_add),
                _log_sum_exp(pnb_cur, pnb_add),
            )

        for prefix, (pb, pnb) in beam.items():
            p_total = _log_sum_exp(pb, pnb)
            # Extend with blank
            p_b_t = float(log_probs[t, blank_id])
            update(prefix, p_total + p_b_t, float("-inf"))

            # Extend with non-blank tokens
            for c in range(V):
                if c == blank_id:
                    continue
                p_c_t = float(log_probs[t, c])
                if len(prefix) > 0 and prefix[-1] == c:
                    # Repeat same token only allowed after blank; staying on same token extends pnb
                    update(prefix, float("-inf"), pnb + p_c_t)
                    update(prefix + (c,), float("-inf"), pb + p_c_t)
                else:
                    update(prefix + (c,), float("-inf"), p_total + p_c_t)

        # Prune to top beam_width
        ranked = sorted(
            next_beam.items(),
            key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
            reverse=True,
        )
        beam = dict(ranked[:beam_width])

    best_prefix = max(
        beam.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1])
    )[0]
    return list(best_prefix)


def main() -> None:
    torch.manual_seed(0)
    # 1. Log-Mel demo on 1.0 second of 440 Hz sine wave at 16 kHz
    sr = 16000
    t = torch.linspace(0, 1.0, sr)
    wave = torch.sin(2.0 * math.pi * 440.0 * t).unsqueeze(0)  # [1, 16000]
    log_mel = compute_log_mel(wave, sample_rate=sr, n_fft=400, hop_length=160, n_mels=80)
    print(f"Waveform {tuple(wave.shape)} -> Log-Mel {tuple(log_mel.shape)}")

    # 2. CTC Greedy vs Prefix Beam Search demo
    # Vocab: 0=<b>, 1='l', 2='o' -> target "llo" = [1, 1, 2]
    raw_greedy = [1, 1, 0, 1, 2, 2]
    print(f"CTC greedy decode {raw_greedy} -> {ctc_greedy_decode(raw_greedy)} (expected [1, 1, 2])")

    logits = torch.tensor([
        [0.1, 3.0, 0.1],
        [0.1, 3.0, 0.1],
        [3.0, 0.1, 0.1],  # blank separates double 'l'
        [0.1, 3.0, 0.1],
        [0.1, 0.1, 3.0],
        [0.1, 0.1, 3.0],
    ])
    log_probs = F.log_softmax(logits, dim=-1)
    print(f"CTC beam decode -> {ctc_prefix_beam_search(log_probs, beam_width=4)}")


if __name__ == "__main__":
    main()
