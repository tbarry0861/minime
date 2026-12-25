# python/compare_prompt_tokens.py
#
# Compare the original component-wise prompt encoding
# against the current whole-prompt encoding.
#
# Run from the project root:
#   python python/compare_prompt_tokens.py

from tokenizer import BPETokenizer
from prompt import encode_prompt

CORPUS = "model/data/dolly13.5k.txt"
NUM_CASES = 10

tokenizer = BPETokenizer()


def load_cases():
    with open(CORPUS, "r", encoding="utf-8") as file:
        content = file.read()

    cases = []

    for record in content.split("\n---\n"):
        if not record.strip():
            continue

        fields = {}
        section = None

        for line in record.splitlines():
            if line == "Instruction:":
                section = "instruction"
                fields[section] = ""
            elif line == "Context:":
                section = "context"
                fields[section] = ""
            elif line == "Response:":
                section = "response"
                fields[section] = ""
            elif section:
                fields[section] += line + "\n"

        fields = {
            key: value.strip()
            for key, value in fields.items()
        }

        if fields.get("instruction") and fields.get("response"):
            cases.append(fields)

        if len(cases) == NUM_CASES:
            break

    if len(cases) != NUM_CASES:
        raise ValueError(f"Expected {NUM_CASES} cases")

    return cases


def old_encode(instruction, context):
    # Original component-wise encoding.

    instruction_ids = tokenizer.encode(
        f"Instruction:\n{instruction}\n\n"
    )

    context_ids = []

    if context:
        context_ids = (
            tokenizer.encode("Context:\n")
            + tokenizer.encode(context + "\n\n")
        )

    response_header_ids = tokenizer.encode("Response:\n")

    return (
        instruction_ids
        + context_ids
        + response_header_ids
    )


def compare(old_ids, new_ids):
    common_prefix = 0

    for old, new in zip(old_ids, new_ids):
        if old != new:
            break
        common_prefix += 1

    identical = old_ids == new_ids

    print(f"  Old token count:       {len(old_ids)}")
    print(f"  New token count:       {len(new_ids)}")
    print(f"  Identical IDs:         {identical}")
    print(f"  Common prefix tokens:  {common_prefix}")

    if not identical:
        print(
            f"  First difference at:   token {common_prefix}"
        )

        print(
            "  Old tokens: ",
            old_ids[common_prefix:common_prefix + 10]
        )

        print(
            "  New tokens: ",
            new_ids[common_prefix:common_prefix + 10]
        )


def main():
    cases = load_cases()

    identical_count = 0
    old_total = 0
    new_total = 0

    print(f"Vocabulary size: {tokenizer.vocab_size()}")
    print(f"Comparing {len(cases)} prompt prefixes")

    for index, case in enumerate(cases, 1):
        instruction = case["instruction"]
        context = case.get("context", "")

        old_ids = old_encode(instruction, context)

        new_ids = encode_prompt(
            tokenizer,
            instruction,
            context
        )

        print("\n" + "=" * 60)
        print(f"CASE {index}")
        print("=" * 60)

        print(f"Instruction: {instruction[:80]}")
        print(f"Has context: {bool(context)}")

        compare(old_ids, new_ids)

        if old_ids == new_ids:
            identical_count += 1

        old_total += len(old_ids)
        new_total += len(new_ids)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"Identical cases: {identical_count}/{len(cases)}")
    print(f"Old total tokens: {old_total}")
    print(f"New total tokens: {new_total}")
    print(f"Token count difference: {new_total - old_total}")


if __name__ == "__main__":
    main()