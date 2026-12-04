# 08.03 — Multimodal Alignment (CLIP) & Vision-Language Models (VLMs)

## 1. What You Will Learn & Real ML Problem

Suppose you are building an AI assistant that reads scanned financial PDFs, dense UI screenshots, or engineering charts. You wire up a Vision Transformer (ViT) encoder that expects `224 x 224` images, resize a `2000 x 2000` screenshot down to `224 x 224`, and pass it to the model. Suddenly, every 10-pixel number in the spreadsheet shrinks to less than `1.1` pixels — an unreadable blur.

And even before reading documents, how do we teach a model that a photo of a golden retriever and the sentence *"a dog playing in grass"* belong in the **same embedding space**? If you train with MSE (`||img_emb - txt_emb||^2`), both encoders collapse to outputting the constant zero vector `0`!

This lesson covers the two pillars of modern multimodal AI:
1. **CLIP (Contrastive Language-Image Pretraining):** Aligning images and text in a shared unit-hypersphere using symmetric InfoNCE loss.
2. **Modern VLMs (LLaVA / Qwen-VL / Gemini):** Projecting visual patch tokens directly into an LLM's token stream, and using **AnyRes dynamic high-resolution tiling** so fine text and UI elements stay razor-sharp.

---

## 2. Watch It Break (Minimal Example)

Here is what happens when you naively align image and text embeddings with MSE, or forget L2 normalization before computing cosine similarity:

```python
import torch
import torch.nn.functional as F

img_emb = torch.randn(4, 128, requires_grad=True)
txt_emb = torch.randn(4, 128, requires_grad=True)

# BROKEN 1: MSE between positive pairs has a trivial collapsed solution:
# both encoders can output all zeros (loss = 0.0) and carry zero information!
collapsed_loss = F.mse_loss(img_emb * 0.0, txt_emb * 0.0)  # 0.0!

# BROKEN 2: Unnormalized dot product rewards huge vector norms instead of angle
logits = img_emb @ txt_emb.T  # dominated by ||img_emb||, not semantic alignment
```

**Why it breaks:**
Without **negative pairs** pushing mismatched images and texts apart, minimizing distance between matching pairs collapses all embeddings to a single point. And without **L2 normalization** (`emb / ||emb||_2`), the model can inflate embedding norms arbitrarily instead of learning angular alignment.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. CLIP Dual Encoder & Symmetric InfoNCE Loss

CLIP takes a batch of `B` paired `(image_i, text_i)` examples:

1. Encode images: `I_raw = VisionEncoder(images)` -> `[B, D_v]`, project & L2-normalize -> `I_e` `[B, D]` (`||I_e[i]||_2 = 1`).
2. Encode texts: `T_raw = TextEncoder(texts)` -> `[B, D_t]`, project & L2-normalize -> `T_e` `[B, D]` (`||T_e[i]||_2 = 1`).
3. Compute the `B x B` cosine similarity matrix scaled by learnable temperature `tau = exp(logit_scale)`:

```
logits = (I_e @ T_e.T) * exp(logit_scale)    # shape: [B, B]
```

Look at the `4 x 4` similarity matrix for `B = 4`:

```
              T_0    T_1    T_2    T_3
       I_0 [ +8.2   -1.1   -0.4   -2.0 ]  --> Row 0 CE: target = 0 (Image 0 -> Text 0)
       I_1 [ -0.9   +7.5   -1.8   -0.3 ]  --> Row 1 CE: target = 1 (Image 1 -> Text 1)
       I_2 [ -1.4   -0.7   +9.1   -1.2 ]  --> Row 2 CE: target = 2 (Image 2 -> Text 2)
       I_3 [ -2.1   -0.5   -1.0   +6.8 ]  --> Row 3 CE: target = 3 (Image 3 -> Text 3)
               |      |      |      |
             Col 0  Col 1  Col 2  Col 3
             (Text 0 -> Image 0, ..., Text 3 -> Image 3)
```

- **Row-wise Cross-Entropy (`CE(logits, [0..B-1])`):** Given image `i`, pick the matching text `i` out of `B` candidates.
- **Column-wise Cross-Entropy (`CE(logits.T, [0..B-1])`):** Given text `i`, pick the matching image `i` out of `B` candidates.
- **Symmetric InfoNCE Loss:**
  ```
  L_CLIP = 0.5 * (CE(logits, labels) + CE(logits.T, labels))
  ```
- **Temperature Clamping:** `logit_scale` is initialized to `ln(1 / 0.07) ~ 2.659` and **clamped to `<= ln(100) ~ 4.605`** after every optimizer step so logits don't explode and cause NaNs.

---

### B. VLM Architecture: Vision Encoder -> Projector -> LLM

CLIP gives a single pooled vector per image — great for retrieval, bad for reasoning about spatial layout ("what is to the left of the red mug?"). Modern VLMs (LLaVA, Qwen-VL, Gemini) keep **all spatial patch tokens** from the ViT:

```
Image [B, 3, 336, 336]
   |
[Frozen/Tuned ViT] (patch_size = 14 -> 24x24 = 576 patches)
   v
Visual Patch Tokens: [B, 576, 1024]
   |
[Projector: 2-Layer MLP or 2x2 PixelShuffle + MLP]
   v
Projected Visual Tokens: [B, 144 or 576, D_llm]
   |
   +--- Concatenate with Text Embeddings [B, L_txt, D_llm] ---> [B, N_vis + L_txt, D_llm]
                                                                       |
                                                                [Causal LLM] ---> Answer Tokens
```

**Two-Stage Training Recipe (LLaVA-style):**
1. **Stage 1 (Alignment Pretraining):** Freeze both the ViT and the LLM; train *only* the Projector (`~20M` params) on image-caption pairs so visual tokens speak the LLM's embedding language.
2. **Stage 2 (Visual Instruction Tuning):** Unfreeze Projector + LLM (and optionally ViT with a 10x smaller LR) on VQA, OCR, and multi-turn conversation data.

**Token Compression with PixelShuffle (2x2 Spatial Merge):**
576 tokens per tile is expensive in LLM KV-cache. Grouping `2 x 2` adjacent patches along the channel dimension (`[B, 24, 24, D] -> [B, 12, 12, 4*D]`) and projecting `4*D -> D_llm` cuts visual tokens by **4x** (`576 -> 144`) while preserving local spatial order!

---

### C. Dynamic High-Resolution AnyRes Tiling

If a screenshot is `1344 x 672` (aspect ratio `2:1`), squashing it into `336 x 336` distorts aspect ratio and destroys small text.

**AnyRes (used in LLaVA-NeXT, Qwen2-VL, InternVL):**
1. Define candidate grids `(grid_h, grid_w)` whose total tiles `grid_h * grid_w <= max_tiles` (e.g., `(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)`).
2. Pick the grid `(gh, gw)` that best matches the image's aspect ratio `W / H` and maximizes effective resolution without wasting padding.
3. Resize the image to `(gh * tile_size, gw * tile_size)` and slice it into `gh * gw` tiles of `[3, 336, 336]`.
4. **Always append 1 global thumbnail** resized to `[3, 336, 336]` so the LLM sees both the full-page layout and every crisp local crop!

Example for `1344 x 672` with `tile_size = 336`:
- Best grid: `(1, 2)` -> `2` local tiles (`672 x 336`? Wait: `gh=1, gw=2` -> `H=336, W=672`, or `(2, 4)` if `max_tiles=8`).
- Total ViT passes: `(gh * gw) + 1` tiles batched together as `[B * (N_tiles + 1), 3, 336, 336]`.

---

## 4. Code Walkthrough

1. **`implementations/clip_infonce.py`**:
   - `CLIPDualEncoder`: Projects image and text features into `embed_dim=128`, applies `F.normalize(..., dim=-1)`, and stores `logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))`.
   - `clip_infonce_loss(logits)`: Computes `0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))`.
   - Trains on synthetic correlated `(image, text)` pairs and reports Top-1 Image->Text and Text->Image retrieval accuracy before and after training, clamping `logit_scale` at `math.log(100.0)`.

2. **`implementations/vlm_anyres_projector.py`**:
   - `select_best_grid(img_h, img_w, tile_size, max_tiles)`: Scores candidate `(gh, gw)` grids by aspect-ratio fit and resolution utilization.
   - `tile_image_anyres(image, tile_size, max_tiles)`: Slices `[C, H, W]` into `(gh * gw)` local tiles plus `1` global thumbnail -> `[N_tiles + 1, C, tile_size, tile_size]`.
   - `PixelShuffleProjector`: Reshapes `[N, H_p * W_p, D_vis]` into `[N, (H_p/2)*(W_p/2), 4*D_vis]` and projects to `D_llm`, cutting token count 4x.
   - `ToyVLM`: Concatenates `[visual_tokens, text_tokens]` and runs a causal Transformer block.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs at a Glance

| Design Choice | Pros | Cons | Used In |
| :--- | :--- | :--- | :--- |
| **CLIP (Softmax InfoNCE)** | Strong zero-shot & retrieval | Needs global AllGather of `B x B` matrix across GPUs | OpenAI CLIP, EVA-CLIP |
| **SigLIP (Sigmoid Loss)** | No global softmax; scales to huge batches cleanly | Slightly more tuning of bias/temp | **SigLIP, PaliGemma, Gemma 3** |
| **Fixed 224x224 ViT** | Fast, constant 256 tokens | Destroys OCR & small UI text | Early CLIP-VLMs |
| **AnyRes + PixelShuffle** | Crisp OCR/GUI understanding, preserves aspect ratio | Variable token count (`(N+1)*144` tokens) | **LLaVA-NeXT, InternVL, Qwen-VL** |

### Common Interview Traps
1. **Downsampling `2000x2000` documents to `224x224`:** Destroys small text and table borders completely. Always use AnyRes tiling or native-resolution ViT (NaViT / Qwen2-VL).
2. **Forgetting to clamp `logit_scale` in CLIP:** Unclamped `exp(logit_scale)` can grow past `100`, causing softmax saturation and gradient NaNs.
3. **Forgetting the global thumbnail in AnyRes:** Local crops alone lose global spatial context ("which column is this number in?"). Always prepend or append the downsampled full-image thumbnail.

### Practice Plan
1. Run the reference implementations:
   ```bash
   python 08_generative_ai_diffusion_speech_video/03_multimodal_clip_and_vlms/implementations/clip_infonce.py
   python 08_generative_ai_diffusion_speech_video/03_multimodal_clip_and_vlms/implementations/vlm_anyres_projector.py
   ```
2. Complete the TODOs in `exercises/ex_01_clip_and_anyres.py` and verify with:
   ```bash
   python 08_generative_ai_diffusion_speech_video/03_multimodal_clip_and_vlms/exercises/verify_ex_01.py
   ```
