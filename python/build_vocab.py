
# python/build_vocab.py
#
# Train a deterministic byte-level BPE tokenizer.
# Run from the project root:
#   python python/build_vocab.py

from pathlib import Path

from tokenizers import ByteLevelBPETokenizer

CORPUS = Path("model/data/dolly13.5k.txt")
OUTPUT_DIR = Path("model/tokenizer")

VOCAB_SIZE = 4096
SPECIAL_TOKENS = [
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
]


def main():
    if not CORPUS.is_file():
        raise FileNotFoundError(f"Corpus not found: {CORPUS}")

    text = CORPUS.read_text(encoding="utf-8")
    corpus_bytes = len(text.encode("utf-8"))

    tokenizer = ByteLevelBPETokenizer(
        add_prefix_space=False,
        lowercase=False,
    )

    tokenizer.train(
        files=[str(CORPUS)],
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_model(str(OUTPUT_DIR))

    token_count = len(tokenizer.encode(text).ids)
    bytes_per_token = corpus_bytes / token_count
    reduction = (1 - token_count / corpus_bytes) * 100

    print(f"Corpus: {CORPUS}")
    print(f"Corpus bytes: {corpus_bytes:,}")
    print(f"Vocabulary target: {VOCAB_SIZE}")
    print(f"Vocabulary produced: {tokenizer.get_vocab_size()}")
    print(f"BPE tokens: {token_count:,}")
    print(f"Bytes per token: {bytes_per_token:.3f}")
    print(f"Sequence reduction: {reduction:.2f}%")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
