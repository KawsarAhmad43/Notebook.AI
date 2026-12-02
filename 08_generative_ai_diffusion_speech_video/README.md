# Phase 08: Generative AI Beyond Text (Diffusion, Flow, Speech, Video & VLMs)

> Master VAEs & GANs, DDPM/DDIM/Latent Diffusion/Flow Matching, CLIP & Multimodal VLMs, Speech ASR/TTS/Codecs, and Video DiT.

## Topics / Chapters

### [08.01 — Variational Autoencoders (ELBO) & GANs (WGAN-GP)](./01_vaes_and_gans/index.html)
- **Intuition:** VAEs learn smooth latent manifolds via variational inference; GANs learn sharp distributions via adversarial discriminators.
- **Industry:** Every latent image and video generator starts by compressing pixels through a VAE/VQ-VAE.
- **Exercises:** 1 tasks in `./01_vaes_and_gans/exercises/`

### [08.02 — Diffusion Models (DDPM, DDIM, LDM, CFG & Flow Matching)](./02_diffusion_and_flow_matching/index.html)
- **Intuition:** Iterative denoising converts pure Gaussian noise into high-resolution media; Flow Matching straightens trajectories for 4-20 step generation.
- **Industry:** Core engine behind Stable Diffusion, Flux, Midjourney, Imagen, and Veo/Sora.
- **Exercises:** 1 tasks in `./02_diffusion_and_flow_matching/exercises/`

### [08.03 — Multimodal Alignment (CLIP) & Vision-Language Models (VLMs)](./03_multimodal_clip_and_vlms/index.html)
- **Intuition:** VLMs fuse visual encoders with LLM reasoning by aligning vision-text spaces contrastively or projecting patch tokens into the LLM stream.
- **Industry:** Powers multimodal assistants, OCR/document parsing, and GUI/computer-use agents.
- **Exercises:** 1 tasks in `./03_multimodal_clip_and_vlms/exercises/`

### [08.04 — Speech/Audio AI (Whisper, Codecs, Streaming TTS) & Video DiT](./04_speech_audio_and_video_genai/index.html)
- **Intuition:** Voice and video require temporal continuity, acoustic token compression, and ultra-low-latency streaming.
- **Industry:** Powers real-time voice agents, dubbing, meeting assistants, and generative video.
- **Exercises:** 1 tasks in `./04_speech_audio_and_video_genai/exercises/`
