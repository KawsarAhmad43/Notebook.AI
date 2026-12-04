# 10.01 — SFT Chat Templates, `-100` Loss Masking & Sequence Packing

## 1. What You Will Learn & Real ML Problem

You take a strong pretrained base model (like Llama-3-8B) and fine-tune it on 50,000 customer-support conversations so it answers questions concisely. Training finishes with a nice, low loss curve. Then you deploy it—and two things go wrong immediately:

1. **It never stops talking.** After answering the user's question, the model invents a fake `User:` turn, answers itself, and keeps generating until it hits `max_new_tokens`.
2. **Training took 3x longer and cost 3x more GPU hours than expected.** Your sequences have a median length of 280 tokens, your context window is `2048`, and 86% of every GPU batch is spent multiplying `<pad>` zeros.

Both failures come from bugs in the **Supervised Fine-Tuning (SFT) data pipeline**, not the model architecture. In this lesson you will master:
- How chat templates (ChatML, Llama-3, Gemma) delimit turns and where `<eos>` must sit.
- Why setting `labels[prompt] = -100` restricts gradient updates to assistant tokens only.
- How **sequence packing** eliminates padding waste while using **block-diagonal causal masks** and reset `position_ids` to prevent one conversation from leaking into another.

---

## 2. Watch It Break (Minimal Example)

Here is the classic SFT bug: passing `labels = input_ids.clone()` without masking the prompt, or accidentally masking out the final `<eos>` token when slicing off the assistant turn.

```python
# BROKEN SFT LABEL PREPARATION
input_ids = tokenizer.encode("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|><eos>")
labels = input_ids.clone()

# Bug 1: No -100 masking on user prompt -> model wastes capacity memorizing user questions
# Bug 2: Suppose someone masks the last token thinking it's padding:
labels[-1] = -100  # <-- Masked out <eos>!

# At inference, after generating "4<|im_end|>", the model has zero probability mass
# trained on stopping. It hallucinates "<|im_start|>user\n..." and rambles forever.
```

**Exact failure:**
1. Without `-100` on the user turn, cross-entropy computes gradients on `"user\n2+2?"`. In long-prompt tasks (RAG, coding, system prompts of 1,500 tokens with a 20-token answer), **98% of your gradient signal** is wasted trying to predict the user's input instead of the assistant's answer.
2. When `<eos>` (or `<|im_end|>`) is masked to `-100`, the model never receives a gradient pushing up `P(<eos> | context)` at the end of an answer. At inference time, it literally does not know how to stop.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Chat Templates & Turn Delimiters

Pretrained LLMs only see a flat 1D stream of token IDs. Chat templates wrap roles in special control tokens so the model can tell who is speaking:

| Family | Turn Start | Turn End / Stop Token |
| :--- | :--- | :--- |
| **ChatML (Qwen, OpenAI)** | `<|im_start|>role\n` | `<|im_end|>` |
| **Llama-3** | `<|start_header_id|>role<|end_header_id|>\n\n` | `<|eot_id|>` |
| **Gemma** | `<start_of_turn>role\n` | `<end_of_turn>` |

Notice the rule: **Every assistant turn must end with the model's stop token (`<|im_end|>`, `<|eot_id|>`, or `<eos>`), and that stop token must NOT be masked.**

### B. Next-Token Shift & `-100` Loss Masking

In PyTorch `F.cross_entropy(logits, targets, ignore_index=-100)`, any target equal to `-100` is skipped completely: it contributes `0` to the loss sum, `0` to the denominator `|A|`, and `0.0` to `logits.grad`.

Watch the **off-by-one shift** carefully! In causal language modeling, hidden state at position `t` predicts token `t + 1`:

```
Position t:      0            1      2     3          4            5         6     7          8
input_ids:   [<|im_start|>, user,  2+2?, <|im_end|>, <|im_start|>, assistant, 4,   <|im_end|>, <eos>]
labels:      [   -100,      -100,  -100,   -100,        -100,        -100,    4,   <|im_end|>, <eos>]
                  ^                                                           ^
                  |--- logits[5] ("assistant") predicts labels[6] ("4") ------|
```

Because `shift_logits = logits[:, :-1, :]` aligns with `shift_labels = labels[:, 1:]`:
- `logits[0..4]` predict `labels[1..5]` (all `-100`) -> **gradient = 0.0**.
- `logits[5]` (the `"assistant"` header token) predicts `labels[6]` (`"4"`) -> **first active gradient!**
- `logits[6]` (`"4"`) predicts `labels[7]` (`"<|im_end|>"`) -> **active gradient!**
- `logits[7]` (`"<|im_end|>"`) predicts `labels[8]` (`"<eos>"`) -> **active gradient!**

The exact SFT loss over the set of active assistant tokens $A$ is:

$$L_{\text{SFT}} = -\frac{1}{|A|} \sum_{t \in A} \log P(y_t \mid x, y_{<t})$$

Concrete check with numbers: if a conversation has 12 prompt tokens and 3 assistant tokens (`"4"`, `<|im_end|>`, `<eos>`), then $|A| = 3$. Even though the sequence length is 15, the loss averages only over those 3 predictions.

### C. Sequence Packing & Block-Diagonal Causal Masks

If you pad short sequences to `max_seq_len = 2048`:

```
Naive Padding (Batch = 2, L = 8):
Row 0: [Doc A (3 tokens)] [PAD] [PAD] [PAD] [PAD] [PAD]   -> 62.5% wasted FLOPs
Row 1: [Doc B (2 tokens)] [PAD] [PAD] [PAD] [PAD] [PAD] [PAD] -> 75.0% wasted FLOPs
```

**Sequence packing** concatenates multiple independent conversations into one long row up to `max_seq_len`:

```
Packed Row (L = 8):
input_ids:    [Doc A: t0, t1, t2] [Doc B: t0, t1] [Doc C: t0, t1] [PAD]
doc_ids:      [  0,   0,   0,       1,   1,        2,   2,        -1  ]
position_ids: [  0,   1,   2,       0,   1,        0,   1,         0  ]   <-- RoPE resets!
```

Two things are mandatory when packing:
1. **Reset `position_ids` at every document boundary.** If Doc B started at `position_id = 3`, Rotary Position Embeddings (RoPE) would treat Doc B's first token as if it were 3 tokens into a conversation instead of position 0.
2. **Block-diagonal causal mask.** Without a document-aware mask, Doc B would attend to Doc A's tokens, hallucinating context from an unrelated user.

```
Block-Diagonal Causal Mask (1 = attend, 0 = blocked):
          A0  A1  A2  B0  B1  C0  C1  PAD
    A0  [  1   0   0   0   0   0   0   0 ]
    A1  [  1   1   0   0   0   0   0   0 ]
    A2  [  1   1   1   0   0   0   0   0 ]
    B0  [  0   0   0   1   0   0   0   0 ]   <-- B0 cannot see A0..A2!
    B1  [  0   0   0   1   1   0   0   0 ]
    C0  [  0   0   0   0   0   1   0   0 ]   <-- C0 cannot see A or B!
    C1  [  0   0   0   0   0   1   1   0 ]
   PAD  [  0   0   0   0   0   0   0   0 ]
```

In production (FlashAttention-2), you do **not** allocate this `[L, L]` matrix in VRAM (which would be $O(L^2)$). Instead, you pass `cu_seqlens = [0, 3, 5, 7]` to `flash_attn_varlen_func`, which enforces the block-diagonal boundary in SRAM in $O(L)$ memory.

---

## 4. Code Walkthrough

We provide two files inside `implementations/`:

1. **`implementations/sft_masking_and_packing.py`** (pure Python, zero dependencies):
   - `SimpleWordTokenizer`: deterministic whitespace tokenizer with `<pad>`, `<bos>`, `<eos>`, `<|im_start|>`, `<|im_end|>`.
   - `format_and_mask_chatml(messages, tokenizer)`: loops over multi-turn messages. Every header (`<|im_start|> role`) gets `IGNORE_INDEX (-100)`. Non-assistant turns get `-100`. Assistant turns keep `content_ids + [im_end, eos_id]` unmasked.
   - `cross_entropy_loss_and_grad(logits, labels)`: implements the causal shift `t` -> `t + 1`, skips `labels[t + 1] == -100`, computes softmax probabilities, and returns exact analytical gradients `dL/d(logit) = (p - y) / |A|`. The `demo()` asserts `0.0` gradient on every prompt token.
   - `pack_sequences(examples, max_seq_len)`: sorts examples longest-first (First-Fit Decreasing), packs them into buckets of `max_seq_len`, resets `position_ids` per document, and builds the `[L, L]` block-diagonal causal `attention_mask`.

2. **`implementations/sft_trl_pytorch.py`** (production PyTorch pattern):
   - `mask_before_response_template`: mirrors TRL's `DataCollatorForCompletionOnlyLM` by scanning for `response_template_ids` and setting earlier tokens to `-100`.
   - `build_flash_attn_packing_metadata`: builds `cu_seqlens` (`int32`) and reset `position_ids` (`[1, total_tokens]`) for FlashAttention-2 `varlen` kernels without materializing a 4D mask.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Masking `<eos>` / `<|eot_id|>`.** Causes infinite generation at inference. Always inspect decoded `(token, label)` pairs on 5 training samples before launching a GPU run.
- **Trap 2: Tokenizer BPE boundary mismatch in `DataCollatorForCompletionOnlyLM`.** In Llama/Qwen BPE tokenizers, `"assistant\n"` inside a full string can tokenize differently than `"assistant\n"` alone because of leading spaces or preceding newlines. Always tokenize the full chat template and match token IDs carefully, or mask turn-by-turn during formatting (as shown in `format_and_mask_chatml`).
- **Trap 3: Packing without `cu_seqlens` / `position_ids` reset.** Simply concatenating examples with `<eos>` between them leaks cross-document attention and corrupts RoPE positions.
- **Trap 4: Loss normalization bias in packed batches.** If one GPU micro-batch has 50 assistant tokens and another has 800, averaging loss per-sequence weights short answers 16x higher per token than long answers. Top stacks normalize by total active assistant tokens across the global gradient-accumulation step.

### Practice Plan
1. Run the pure-Python reference and inspect the per-token mask table:
   ```bash
   python 10_llm_finetuning_and_alignment/01_sft_masking_and_packing/implementations/sft_masking_and_packing.py
   ```
2. Complete the 3 TODOs in `exercises/ex_01_sft_masker.py`:
   - Mask headers with `-100`.
   - Preserve assistant tokens + `<|im_end|>` + `<eos>`.
   - Build the block-diagonal causal attention mask.
3. Run the automated verification suite:
   ```bash
   python 10_llm_finetuning_and_alignment/01_sft_masking_and_packing/exercises/verify_ex_01.py
   ```
