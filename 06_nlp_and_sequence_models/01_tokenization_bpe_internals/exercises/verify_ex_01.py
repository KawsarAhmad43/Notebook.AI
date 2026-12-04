"""Automated verification for Exercise 06.1.1 (Byte-Level BPE)."""

from ex_01_byte_level_bpe import MiniByteBPE, apply_merge, count_pairs


def run_tests() -> None:
    # 1. Unit test count_pairs
    counts = count_pairs([[1, 2, 1, 2], [2, 3]])
    assert counts[(1, 2)] == 2, f"Expected (1,2): 2, got {counts[(1, 2)]}"
    assert counts[(2, 1)] == 1, f"Expected (2,1): 1, got {counts[(2, 1)]}"
    assert counts[(2, 3)] == 1, f"Expected (2,3): 1, got {counts[(2, 3)]}"

    # 2. Unit test apply_merge (non-overlapping left-to-right)
    merged = apply_merge([[1, 1, 1, 2]], (1, 1), 256)
    assert merged == [[256, 1, 2]], f"Expected [[256, 1, 2]], got {merged}"

    # 3. Train and verify compression + lossless UTF-8 round-trip
    corpus = (
        "def attention(q, k, v): return softmax(q @ k.T) @ v\n"
        "def feed_forward(x): return relu(x @ w1) @ w2\n"
    ) * 10
    tok = MiniByteBPE()
    tok.train(corpus, target_vocab_size=285)
    assert len(tok.vocab) > 256, "Tokenizer did not learn any merges."

    test_strings = [
        "def attention(q, k, v): return q @ k.T",
        "Emojis: 🚀🔥🤖🧠",
        "Bengali: বাংলা ভাষা ও এআই",
        "Empty & spaces:    \n\t  ",
        "",
    ]
    for s in test_strings:
        ids = tok.encode(s)
        out = tok.decode(ids)
        assert out == s, f"Round-trip failed for {s!r}: got {out!r}"

    # 4. Verify compression on repeated code
    code_sample = "def attention(q, k, v): return softmax(q @ k.T) @ v"
    code_ids = tok.encode(code_sample)
    assert len(code_ids) < len(code_sample.encode("utf-8")), (
        "Expected trained BPE to compress repeated code below raw byte length."
    )

    print("ALL TESTS PASSED: Byte-Level BPE round-trips & compression verified!")


if __name__ == "__main__":
    run_tests()
