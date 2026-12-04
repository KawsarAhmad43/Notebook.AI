# 08.04 — Speech/Audio AI (Whisper, Codecs, Streaming TTS) & Video DiT

## 1. What You Will Learn & Real ML Problem

Two hard problems separate text/image AI from **voice and video AI**:
1. **Real-Time Voice Latency (< 500 ms):** Suppose you build a voice assistant by chaining Whisper (ASR) -> LLM -> TTS. If you wait for the user to finish, wait for the LLM to generate a 40-word paragraph (1.8 seconds), and then run blocking full-sentence TTS (1.2 seconds), the user stares at silence for **3+ seconds** before hearing a single word. Humans interrupt or hang up after ~700 ms.
2. **Temporal Continuity in Audio & Video:** Running a 2D image VAE frame-by-frame on a 24 fps video creates distracting "boiling" flicker because each frame is quantized independently without temporal context. Similarly, raw 24 kHz audio is `24,000` samples per second — far too long for an autoregressive Transformer unless compressed into discrete acoustic tokens.

This lesson covers the full stack of modern speech, audio, and video generative systems: Log-Mel spectrograms, CTC alignment, Neural Audio Codecs (RVQ), Full-Duplex Voice Agent latency budgets, and 3D Causal VAE + Video DiT architectures.

---

## 2. Watch It Break (Minimal Example)

Here are two classic bugs in Speech/Audio engineering: blocking TTS on the full LLM response, and stripping CTC blanks *before* collapsing repeats.

```python
# BROKEN 1: Blocking full-sentence TTS destroys voice agent latency
# llm_text = llm.generate_full_response(prompt)  # waits 1,800 ms!
# audio = tts.synthesize_full(llm_text)          # waits 1,200 ms! -> 3,000 ms TTFA!

# BROKEN 2: Stripping CTC blank (0) BEFORE collapsing repeats merges double letters!
raw_ids = [1, 1, 0, 1, 2, 2]  # Intended: "h e l l o" -> e.g. [l, l, <b>, l, o, o] -> [l, l, o]
wrong = [x for x in raw_ids if x != 0]  # [1, 1, 1, 2, 2] -> collapses to [1, 2] ("lo" instead of "llo"!)
print("Wrong CTC decode:", wrong)
```

**Why it breaks:**
In CTC, the blank token `<b>` (`0`) is specifically what separates two identical consecutive characters (like `"ll"` in `"hello"`). If you remove `0` *before* deduplicating adjacent repeats, `"l l <b> l"` collapses into a single `"l"`. You must **collapse consecutive duplicates first, then remove blanks**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Log-Mel Spectrograms & Whisper / Conformer ASR

Raw audio is a 1D waveform `x` of shape `[B, T_samples]` (at `16,000 Hz`, 3 seconds = `48,000` floats). Feeding 48,000 raw samples into attention is `O(T^2)` and ignores human hearing physics.

Instead, we convert waveforms to **Log-Mel Spectrograms**:
1. **Windowed STFT:** Slice audio with a `25 ms` Hann window (`n_fft = 400` at 16 kHz) sliding every `10 ms` (`hop_length = 160`). Result: complex spectrum `[B, 201, T_frames]` where `1` second = `100` frames.
2. **Power Spectrum:** `P = |STFT|^2` -> `[B, 201, T_frames]`.
3. **Mel Filterbank:** Multiply by `80` (or `128`) triangular filters spaced on the **Mel scale** (logarithmic in frequency, matching human ear pitch sensitivity): `[B, 80, T_frames]`.
4. **Log Compression:** `log(clamp(mel, min=1e-10))` -> `[B, 80, T_frames]`.

Whisper's encoder runs two `stride=1, stride=2` 1D convolutions over the `100 Hz` Mel spectrogram (downsampling to `50 Hz`, i.e., 20 ms per token) followed by Transformer encoder blocks, and a cross-attention decoder predicts text tokens.

---

### B. CTC Alignment Loss & Decoding

In streaming ASR, an encoder outputs one frame every 20–40 ms (`T_frames` ~ 50–150), which is much longer than the spoken text (`L_text` ~ 10 tokens). **CTC (Connectionist Temporal Classification)** aligns them without frame-level labels by adding a special `<blank>` token `0` and summing probabilities over all valid monotonic paths.

**Exact CTC Greedy Decoding Rule (2 steps in strict order):**
```
Input frame argmax:   [ 1,  1,  0,  1,  2,  2,  0,  3 ]
Step 1 (Collapse):    [ 1,      0,  1,  2,      0,  3 ]
Step 2 (Drop blank):  [ 1,          1,  2,          3 ]   (keeps separated repeat "1, 1"!)
```

---

### C. Neural Audio Codecs (RVQ / EnCodec) & Streaming TTS

To generate speech with a Transformer or Flow model, we compress `24 kHz` waveforms into discrete tokens using **Residual Vector Quantization (RVQ)**:

```
Waveform [B, 1, 24000] (1 sec)
   |
[Strided Conv Encoder] (320x downsample -> 75 Hz latent frames)
   v
Continuous Latent z_e [B, 75, D]
   |
   +--> VQ_1(z_e)       = q_1   (coarse semantics / pitch)   --> residual r_1 = z_e - q_1
   +--> VQ_2(r_1)       = q_2   (timbre / prosody)           --> residual r_2 = r_1 - q_2
   ...
   +--> VQ_8(r_7)       = q_8   (fine high-freq acoustics)
   |
   v
Quantized z_q = q_1 + q_2 + ... + q_8   ---> [Conv Decoder] ---> Reconstructed Waveform
```

- **Why RVQ instead of 1 giant codebook?** To get `2^80` combinations with 1 codebook is impossible; stacking `Q = 8` codebooks of size `1024` each gives `(1024)^8` expressive capacity at `75 * 8 = 600` tokens/sec (`~6 kbps`).
- **Straight-Through Estimator (STE):** `argmin` has zero gradient, so during backprop we pass gradients straight through: `z_q_ste = z_e + (z_q - z_e).detach()`.

---

### D. Full-Duplex Voice Agent Latency Budget (< 500 ms TTFA)

Users judge responsiveness by **Time-To-First-Audio (TTFA)** — the gap between when the user stops speaking and when the agent's first audio chunk plays:

```
User stops speaking
  |-- [VAD: 40ms] --> [Streaming ASR: 100ms] --> [LLM 1st clause: 180ms] --> [Streaming TTS 1st chunk: 120ms] --> Audio plays!
  |<---------------------------------------- Total TTFA = 440 ms (< 500 ms!) -------------------------------------->|
```

```
TTFA_voice = T_VAD + T_ASR + T_LLM_first_clause + T_TTS_first_chunk
```

How top voice agents hit `< 500 ms`:
- **Streaming ASR** (transcribes continuously as audio arrives, not after silence).
- **Clause-level LLM -> TTS pipelining:** As soon as the LLM emits the first clause (`"Sure, let me check..."` ending in `,` or `.`), send it immediately to TTS while the LLM streams the rest.
- **Chunked TTS + Barge-in:** TTS yields 20–40 ms PCM chunks immediately; if VAD detects user speech mid-reply, flush the audio buffer instantly (full-duplex barge-in).

---

### E. Video Generation: 3D Causal VAE + Video DiT

Extending image diffusion to video `[B, 3, T, H, W]` faces two challenges: temporal flicker and `O((T * H * W)^2)` attention cost.

1. **3D Causal VAE:** Compresses both space and time:
   ```
   Video:  [B, 3, 49, 512, 512]
     |  (4x temporal causal conv + 8x spatial conv)
     v
   Latent: [B, 16, 13, 64, 64]    (note: frame 0 is kept independent so images = 1-frame videos!)
   ```
   Why **causal** temporal convolutions? Frame `t` only depends on frames `<= t`, never future frames, allowing unified image + video training and autoregressive chunked decoding.

2. **Video DiT (Sora, Veo, Wan, CogVideoX):**
   Patchifies the 3D latent into spacetime tokens (`[B, (T' * H' * W') / p^3, D]`), applies **3D RoPE** (splitting head dimensions across `(t, y, x)` coordinates), and runs either:
   - **Full 3D Spatio-Temporal Attention:** Every patch attends to every patch across all frames (`O((T' H' W')^2)` — highest quality, heavy VRAM).
   - **Factorized Attention:** Alternates Spatial Attention (`T'` batches of `H'*W'` tokens) and Temporal Attention (`H'*W'` batches of `T'` tokens) (`O(T' (H'W')^2 + H'W' T'^2)` — much cheaper, slightly weaker fast motion).

---

## 4. Code Walkthrough

1. **`implementations/mel_and_ctc.py`**:
   - `hz_to_mel` / `mel_to_hz` / `build_mel_filterbank`: Builds a `[n_mels, n_fft // 2 + 1]` triangular filterbank matrix from scratch.
   - `compute_log_mel`: Applies Hann-windowed `torch.fft.rfft` over framed audio, computes power `|X|^2`, projects through the Mel filterbank, and takes `torch.log(clamp(mel, min=1e-10))`.
   - `ctc_greedy_decode`: Implements the exact collapse-then-strip-blank rule (`[1, 1, 0, 1, 2, 2]` -> `[1, 1, 2]`).
   - `ctc_prefix_beam_search`: Maintains `(p_blank, p_non_blank)` log-probabilities per prefix for higher accuracy than greedy decoding.

2. **`implementations/rvq_and_video_dit.py`**:
   - `VectorQuantizer` & `ResidualVQ`: Implements `Q`-stage residual quantization with straight-through gradient estimation (`z_e + (z_q - z_e).detach()`) and demonstrates reconstruction MSE dropping at each codebook stage.
   - `VideoDiTBlock`: Patchifies a 3D video latent `[B, C, T, H, W]` into spacetime tokens and compares token counts and FLOP scaling between factorized vs. full 3D attention.
   - `simulate_voice_ttfa`: Computes `TTFA_voice` for blocking vs. streaming clause-pipelined voice agents.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs at a Glance

| Component | Option A | Option B | Production Winner |
| :--- | :--- | :--- | :--- |
| **Streaming ASR** | Whisper (AED, 30s chunks) | Conformer-CTC / RNN-T | **RNN-T / Streaming CTC** for `<150ms` live voice; Whisper for offline batch |
| **Audio Codec** | Single VQ (large codebook) | RVQ (`Q=8` small codebooks) | **RVQ** (EnCodec / Mimi / DAC) |
| **Video Attention** | Factorized Spatial + Temporal | Full 3D Attention + FlashAttn | **Full 3D Attention** (Sora/Wan/Veo) with Sequence Parallelism |

### Common Interview Traps
1. **Running full-sentence TTS blocking:** Destroys TTFA (`>2.5s`). Always stream LLM tokens into a clause splitter and stream TTS audio chunks as they synthesize.
2. **Stripping CTC blanks before collapsing repeats:** Turns `"hello"` (`h e l l <b> l o`) into `"helo"`. Always collapse consecutive duplicates first, then drop blanks.
3. **Forgetting Straight-Through Estimator (STE) in VQ/RVQ:** `argmin` is piecewise constant (`grad = 0`). Without `z_e + (z_q - z_e).detach()`, the audio/image encoder never learns.

### Practice Plan
1. Run the reference implementations:
   ```bash
   python 08_generative_ai_diffusion_speech_video/04_speech_audio_and_video_genai/implementations/mel_and_ctc.py
   python 08_generative_ai_diffusion_speech_video/04_speech_audio_and_video_genai/implementations/rvq_and_video_dit.py
   ```
2. Complete the TODOs in `exercises/ex_01_mel_ctc_and_rvq.py` and verify with:
   ```bash
   python 08_generative_ai_diffusion_speech_video/04_speech_audio_and_video_genai/exercises/verify_ex_01.py
   ```
