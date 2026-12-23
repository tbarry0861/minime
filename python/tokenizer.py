
# python/tokenizer.py
#
# Load and use the trained byte-level BPE tokenizer.
#
# Run from the project root:
#   python python/tokenizer.py

from pathlib import Path

from tokenizers import ByteLevelBPETokenizer


TOKENIZER_DIR = Path("model/tokenizer")


class BPETokenizer:
    def __init__(self, tokenizer_dir=TOKENIZER_DIR):
        tokenizer_dir = Path(tokenizer_dir)

        vocab_file = tokenizer_dir / "vocab.json"
        merges_file = tokenizer_dir / "merges.txt"

        if not vocab_file.is_file():
            raise FileNotFoundError(vocab_file)

        if not merges_file.is_file():
            raise FileNotFoundError(merges_file)

        self.tokenizer = ByteLevelBPETokenizer(
            str(vocab_file),
            str(merges_file),
            add_prefix_space=False,
        )

    def encode(self, text):
        """Encode text into a list of token IDs."""
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids):
        """Decode token IDs into text."""
        return self.tokenizer.decode(token_ids)

    def vocab_size(self):
        """Return the vocabulary size."""
        return self.tokenizer.get_vocab_size()


def main():
    tokenizer = BPETokenizer()

    test_cases = [
        "Hello world!",
        "Who, what, when, where, why, and how?",
        "The quick brown fox jumps over the lazy dog.",
        "Don't forget punctuation, whitespace, and 12345.",
        "Café, naïve, résumé — Unicode matters.",
        "Anunseenwordwithunusualfragments",
    ]

    print(f"Vocabulary size: {tokenizer.vocab_size()}")

    for original in test_cases:
        token_ids = tokenizer.encode(original)
        decoded = tokenizer.decode(token_ids)

        print()
        print(f"Original: {original}")
        print(f"Token IDs: {token_ids}")
        print(f"Token count: {len(token_ids)}")
        print(f"Decoded: {decoded}")
        print(f"Round trip: {'PASS' if decoded == original else 'FAIL'}")

        if decoded != original:
            raise AssertionError("Tokenizer round trip failed")


if __name__ == "__main__":
    main()
