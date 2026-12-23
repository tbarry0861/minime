
# python/test_tokenizer.py
#
# Verify deterministic byte-level BPE training.
# Run from the project root:
#   python python/test_tokenizer.py

from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import ByteLevelBPETokenizer

CORPUS = Path("model/data/dolly13.5k.txt")

VOCAB_SIZE = 4096
SPECIAL_TOKENS = [
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
]

TEST_CASES = [
    "Hello world!",
    "Who, what, when, where, why, and how?",
    "The quick brown fox jumps over the lazy dog.",
    "Don't forget punctuation, whitespace, and 12345.",
    "Café, naïve, résumé — Unicode matters.",
    "Anunseenwordwithunusualfragments",
]


def train_tokenizer(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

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

    tokenizer.save_model(str(output_dir))

    return tokenizer


def main():
    if not CORPUS.is_file():
        raise FileNotFoundError(CORPUS)

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        first = train_tokenizer(root / "first")
        second = train_tokenizer(root / "second")

        assert first.get_vocab() == second.get_vocab(), \
            "Vocabulary mismatch: FAIL"

        assert first.encode(" ".join(TEST_CASES)).ids == \
               second.encode(" ".join(TEST_CASES)).ids, \
            "Encoded token IDs mismatch: FAIL"

        first_merges = (root / "first" / "merges.txt").read_bytes()
        second_merges = (root / "second" / "merges.txt").read_bytes()

        assert first_merges == second_merges, \
            "Merge rules mismatch: FAIL"

        print("Vocabulary comparison: PASS")
        print("Merge rules comparison: PASS")
        print("Encoded token IDs comparison: PASS")
        print("Tokenizer repeatability: PASS")


if __name__ == "__main__":
    main()
