"""
Production SFT Pattern: PyTorch + HuggingFace / TRL Completion Masking & Packing
------------------------------------------------------------------------------
Shows how production training stacks (TRL, Axolotl, Torchtune) implement:
1. Assistant-only loss masking via `response_template` token matching.
2. FlashAttention-2 varlen packing using `cu_seqlens` and reset `position_ids`
   instead of materializing an O(L^2) 4D attention mask.

Run in an environment with `torch` and `transformers` (and optionally `trl`):
    python sft_trl_pytorch.py
"""

from __future__ import annotations

from typing import List, Tuple

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # Allows syntax checks without PyTorch installed


def mask_before_response_template(
    input_ids: "torch.Tensor",
    response_template_ids: List[int],
    ignore_index: int = -100,
) -> "torch.Tensor":
    """
    Production equivalent of TRL's `DataCollatorForCompletionOnlyLM`.
    Scans each sequence in [B, L] for `response_template_ids` (e.g.,
    `<|im_start|>assistant\n`) and masks everything up to and including the
    template with -100.

    Warning: In multi-turn conversations, iterate over ALL occurrences of
    `response_template_ids` and also mask subsequent `<|im_start|>user` turns!
    """
    labels = input_ids.clone()
    tmpl_len = len(response_template_ids)

    for row_idx in range(input_ids.size(0)):
        seq = input_ids[row_idx].tolist()
        found = False
        for i in range(len(seq) - tmpl_len + 1):
            if seq[i : i + tmpl_len] == response_template_ids:
                labels[row_idx, : i + tmpl_len] = ignore_index
                found = True
                break
        if not found:
            # Fail safe: if template is missing (e.g. truncated prompt), mask entire row
            labels[row_idx, :] = ignore_index
    return labels


def build_flash_attn_packing_metadata(
    doc_lengths: List[int],
    device: str = "cpu",
) -> Tuple["torch.Tensor", "torch.Tensor", int]:
    """
    Builds FlashAttention-2 `flash_attn_varlen_func` metadata for packed sequences:
      - `cu_seqlens`: cumulative sequence lengths [0, L1, L1+L2, ...], shape [N+1], int32
      - `position_ids`: reset to 0 at every document start, shape [1, sum(doc_lengths)]
      - `max_seqlen`: maximum single document length in the packed batch
    No O(L^2) 4D mask tensor is ever allocated!
    """
    cu = [0]
    pos_ids: List[int] = []
    for length in doc_lengths:
        cu.append(cu[-1] + length)
        pos_ids.extend(range(length))

    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    position_ids = torch.tensor(pos_ids, dtype=torch.long, device=device).unsqueeze(0)
    return cu_seqlens, position_ids, max(doc_lengths)


def pytorch_sft_loss_example() -> None:
    if torch is None:
        print("PyTorch not installed in this environment. Install `torch` to run this demo.")
        return

    torch.manual_seed(0)
    # Example batch: B=2, L=8, Vocab=16
    # Suppose tokens [10, 11] represent `<|im_start|> assistant` and token 2 is `<eos>`
    input_ids = torch.tensor(
        [
            [3, 4, 5, 10, 11, 7, 8, 2],
            [3, 6, 10, 11, 9, 2, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = mask_before_response_template(input_ids, response_template_ids=[10, 11])
    # Also mask padding tokens (0)
    labels[input_ids == 0] = -100

    logits = torch.randn(2, 8, 16, requires_grad=True)
    # Standard causal LM shift
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    loss.backward()

    # Verify zero gradient at positions predicting masked prompt tokens
    # Row 0: labels = [-100, -100, -100, -100, -100, 7, 8, 2]
    # Position 0..3 predict labels[1..4] which are all -100 -> grad must be 0
    prompt_grad_norm = logits.grad[0, :4, :].abs().sum().item()
    assert prompt_grad_norm == 0.0, f"Expected 0.0, got {prompt_grad_norm}"
    print(f"PyTorch SFT loss={loss.item():.4f}, prompt grad norm={prompt_grad_norm:.1f}")

    cu_seqlens, pos_ids, max_len = build_flash_attn_packing_metadata([5, 3])
    print("cu_seqlens:", cu_seqlens.tolist(), "position_ids:", pos_ids.tolist(), "max_len:", max_len)


if __name__ == "__main__":
    pytorch_sft_loss_example()
