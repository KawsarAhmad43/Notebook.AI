# 08.04 — Speech/Audio AI (Whisper, Codecs, Streaming TTS) & Video DiT

## First-Principles Intuition
Voice and video require temporal continuity, acoustic token compression, and ultra-low-latency streaming.

## Core Internals
- Mel-spectrograms, CTC alignment loss, Conformer/Whisper encoder-decoder ASR.
- Neural Audio Codecs (Residual Vector Quantization / EnCodec) + AR/Flow Streaming TTS & Voice Cloning.
- Full-duplex voice agent latency budgets (VAD -> ASR -> LLM -> TTS < 500ms).
- Video Generation: 3D VAE + Spatio-Temporal Attention in Video DiT.

## Key Equations & Mental Checks
- `TTFA_voice = T_VAD + T_ASR + T_LLM_first_clause + T_TTS_first_chunk`

## Industry Context
Powers real-time voice agents, dubbing, meeting assistants, and generative video.

## Common Interview Traps
- Running full-sentence TTS blocking instead of streaming sentence-by-sentence chunks.

## Implementation Targets
- Mel-spectrogram feature extractor + CTC loss or streaming audio chunker.

## Exercises
- Ex 08.4.1: Compute log-mel spectrograms and implement CTC greedy/beam decoding in Python/PyTorch.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
