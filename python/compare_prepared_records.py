
from pathlib import Path
import re

from tokenizer import BPETokenizer
from prompt import encode_prompt


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

TRAIN_PATH = Path("model/data/dolly13.5k.txt")
BLOCK_SIZE = 512
IGNORE_INDEX = -100
NUM_RECORDS = 10

FIELD_PATTERN = re.compile(
    r"(?m)^(Instruction|Context|Response):[ \t]*$"
)


# ------------------------------------------------------------
# Record parsing
# ------------------------------------------------------------

def parse_record(record):
    matches = list(FIELD_PATTERN.finditer(record))
    names = [match.group(1) for match in matches]

    if names not in (
        ["Instruction", "Response"],
        ["Instruction", "Context", "Response"],
    ):
        raise ValueError(f"Unexpected record structure: {names}")

    fields = {}

    for i, match in enumerate(matches):
        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(record)
        )
        fields[match.group(1)] = record[match.end():end].strip()

    return fields


# ------------------------------------------------------------
# Original preparation logic
# ------------------------------------------------------------

def prepare_record_old(fields, tokenizer):
    instruction = fields["Instruction"]
    context = fields.get("Context", "")
    response = fields["Response"]

    instruction_ids = tokenizer.encode(
        f"Instruction:\n{instruction}\n\n"
    )

    response_header_ids = tokenizer.encode("Response:\n")
    response_ids = tokenizer.encode(response)

    if not response_ids:
        return None, False

    mandatory_length = (
        len(instruction_ids)
        + len(response_header_ids)
        + len(response_ids)
    )

    if mandatory_length > BLOCK_SIZE:
        return None, False

    context_header_ids = []
    context_ids = []
    context_truncated = False

    if context:
        context_header_ids = tokenizer.encode("Context:\n")
        context_body_ids = tokenizer.encode(context + "\n\n")

        available_context = (
            BLOCK_SIZE
            - mandatory_length
            - len(context_header_ids)
        )

        if available_context < 0:
            context_header_ids = []
            context_truncated = True
        else:
            context_ids = context_body_ids[:available_context]
            context_truncated = (
                len(context_ids) < len(context_body_ids)
            )

    prefix_ids = (
        instruction_ids
        + context_header_ids
        + context_ids
        + response_header_ids
    )

    input_ids = prefix_ids + response_ids

    targets = input_ids[1:].copy()
    response_target_start = len(prefix_ids) - 1

    targets[:response_target_start] = (
        [IGNORE_INDEX] * response_target_start
    )

    x = input_ids[:-1]
    y = targets

    return (x, y), context_truncated


# ------------------------------------------------------------
# Current preparation logic
# ------------------------------------------------------------

def prepare_record_current(fields, tokenizer):
    instruction = fields["Instruction"]
    context = fields.get("Context", "")
    response = fields["Response"]

    response_ids = tokenizer.encode(response)

    if not response_ids:
        return None, False

    # Instruction and response must fit without context.
    prefix_ids = encode_prompt(tokenizer, instruction)
    mandatory_length = len(prefix_ids) + len(response_ids)

    if mandatory_length > BLOCK_SIZE:
        return None, False

    context_truncated = False

    if context:
        # Obtain token boundaries in the original context text.
        context_encoding = tokenizer.tokenizer.encode(context)
        offsets = context_encoding.offsets

        context_header_length = len(
            tokenizer.encode("Context:\n")
        )

        available_context = (
            BLOCK_SIZE
            - mandatory_length
            - context_header_length
        )

        keep = min(
            len(offsets),
            max(0, available_context)
        )

        # Retain a prefix of the context at token boundaries.
        while keep > 0:
            context_end = offsets[keep - 1][1]
            truncated_context = context[:context_end]

            prefix_ids = encode_prompt(
                tokenizer,
                instruction,
                truncated_context
            )

            if len(prefix_ids) + len(response_ids) <= BLOCK_SIZE:
                break

            keep -= 1

        if keep == 0:
            prefix_ids = encode_prompt(tokenizer, instruction)

        context_truncated = keep < len(offsets)

    input_ids = prefix_ids + response_ids

    if len(input_ids) > BLOCK_SIZE:
        raise AssertionError(
            f"Prepared sequence exceeds BLOCK_SIZE: {len(input_ids)}"
        )

    targets = input_ids[1:].copy()
    response_target_start = len(prefix_ids) - 1

    targets[:response_target_start] = (
        [IGNORE_INDEX] * response_target_start
    )

    x = input_ids[:-1]
    y = targets

    return (x, y), context_truncated


# ------------------------------------------------------------
# Comparison helpers
# ------------------------------------------------------------

def first_difference(old, new):
    limit = min(len(old), len(new))

    for i in range(limit):
        if old[i] != new[i]:
            return i, old[i], new[i]

    if len(old) != len(new):
        old_value = old[limit] if limit < len(old) else None
        new_value = new[limit] if limit < len(new) else None
        return limit, old_value, new_value

    return None


def compare_sequence(label, old, new):
    if old == new:
        print(f"  {label}: IDENTICAL")
        return True

    print(f"  {label}: DIFFERENT")
    print(f"    Old length: {len(old)}")
    print(f"    New length: {len(new)}")

    difference = first_difference(old, new)

    if difference is not None:
        index, old_value, new_value = difference
        print(f"    First difference at index {index}")
        print(f"    Old value: {old_value}")
        print(f"    New value: {new_value}")

    return False


# ------------------------------------------------------------
# Main diagnostic
# ------------------------------------------------------------

def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(TRAIN_PATH)

    tokenizer = BPETokenizer()

    text = TRAIN_PATH.read_text(encoding="utf-8")

    records = [
        record.strip()
        for record in text.split("\n---\n")
        if record.strip()
    ]

    print(f"Vocabulary size: {tokenizer.vocab_size()}")
    print(f"Training records: {len(records)}")
    print(f"Comparing first {NUM_RECORDS} records")
    print("=" * 60)

    identical_count = 0

    for index, record in enumerate(records[:NUM_RECORDS], start=1):
        fields = parse_record(record)

        old_result, old_truncated = prepare_record_old(
            fields, tokenizer
        )

        new_result, new_truncated = prepare_record_current(
            fields, tokenizer
        )

        print(f"\nCASE {index}")
        print("-" * 60)

        if old_result is None or new_result is None:
            print(f"Old accepted: {old_result is not None}")
            print(f"New accepted: {new_result is not None}")
            print("PREPARATION RESULT: DIFFERENT")
            continue

        old_x, old_y = old_result
        new_x, new_y = new_result

        x_equal = compare_sequence("Input IDs (x)", old_x, new_x)
        y_equal = compare_sequence("Target IDs (y)", old_y, new_y)

        old_mask = [value == IGNORE_INDEX for value in old_y]
        new_mask = [value == IGNORE_INDEX for value in new_y]

        mask_equal = compare_sequence(
            "Ignore mask",
            old_mask,
            new_mask
        )

        old_supervised = sum(value != IGNORE_INDEX for value in old_y)
        new_supervised = sum(value != IGNORE_INDEX for value in new_y)

        print(f"  Old supervised tokens: {old_supervised}")
        print(f"  New supervised tokens: {new_supervised}")
        print(f"  Old context truncated: {old_truncated}")
        print(f"  New context truncated: {new_truncated}")

        identical = (
            x_equal
            and y_equal
            and mask_equal
            and old_truncated == new_truncated
        )

        print(
            "  PREPARATION RESULT: "
            + ("IDENTICAL" if identical else "DIFFERENT")
        )

        if identical:
            identical_count += 1

    print("\n" + "=" * 60)
    print("SUMMARY")
    print(f"Records examined: {min(NUM_RECORDS, len(records))}")
    print(f"Identical preparations: {identical_count}")


if __name__ == "__main__":
    main()
