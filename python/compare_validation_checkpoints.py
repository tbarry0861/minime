
import re
import math
import torch
import torch.nn.functional as F

from pathlib import Path
from model import TinyTransformer
from tokenizer import BPETokenizer


SEED = 42
BLOCK_SIZE = 512
BATCH_SIZE = 16
IGNORE_INDEX = -100

VAL_PATH = Path("model/data/dolly1.5k.txt")

CHECKPOINTS = {
    "step0": Path("model/dolly-bpe-512-response-only-step0.pt"),
    "step1": Path("model/dolly-bpe-512-response-only-step1.pt"),
}

device = "cpu"

FIELD_PATTERN = re.compile(
    r"(?m)^(Instruction|Context|Response):[ \t]*$"
)


def parse_record(record):
    matches = list(FIELD_PATTERN.finditer(record))
    names = [match.group(1) for match in matches]

    if names not in (
        ["Instruction", "Response"],
        ["Instruction", "Context", "Response"],
    ):
        raise ValueError(
            f"Unexpected record structure: {names}"
        )

    fields = {}

    for i, match in enumerate(matches):
        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(record)
        )

        fields[match.group(1)] = (
            record[match.end():end].strip()
        )

    return fields


def prepare_record(fields, tokenizer):
    instruction = fields["Instruction"]
    context = fields.get("Context", "")
    response = fields["Response"]

    response_ids = tokenizer.encode(response)

    if not response_ids:
        return None, False

    prefix_ids = tokenizer.encode(
        f"Instruction:\n{instruction}\n\nResponse:\n"
    )

    mandatory_length = len(prefix_ids) + len(response_ids)

    if mandatory_length > BLOCK_SIZE:
        return None, False

    context_truncated = False

    if context:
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

        while keep > 0:
            context_end = offsets[keep - 1][1]
            truncated_context = context[:context_end]

            from prompt import encode_prompt

            prefix_ids = encode_prompt(
                tokenizer,
                instruction,
                truncated_context
            )

            if len(prefix_ids) + len(response_ids) <= BLOCK_SIZE:
                break

            keep -= 1

        if keep == 0:
            prefix_ids = encode_prompt(
                tokenizer,
                instruction
            )

        context_truncated = keep < len(offsets)

    else:
        from prompt import encode_prompt

        prefix_ids = encode_prompt(tokenizer, instruction)

    input_ids = prefix_ids + response_ids

    if len(input_ids) > BLOCK_SIZE:
        raise AssertionError("Sequence exceeds BLOCK_SIZE")

    targets = input_ids[1:].copy()

    response_target_start = len(prefix_ids) - 1

    targets[:response_target_start] = (
        [IGNORE_INDEX] * response_target_start
    )

    x = torch.tensor(input_ids[:-1], dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)

    return (x, y), context_truncated


def load_dataset(path, tokenizer):
    text = path.read_text(encoding="utf-8")

    records = [
        record.strip()
        for record in text.split("\n---\n")
        if record.strip()
    ]

    examples = []
    truncated_count = 0
    excluded_count = 0

    for record in records:
        fields = parse_record(record)

        example, truncated = prepare_record(
            fields,
            tokenizer
        )

        if example is None:
            excluded_count += 1
            continue

        examples.append(example)

        if truncated:
            truncated_count += 1

    supervised_tokens = sum(
        int((y != IGNORE_INDEX).sum())
        for _, y in examples
    )

    print(f"\nValidation dataset: {path}")
    print(f"  Records: {len(records):,}")
    print(f"  Accepted: {len(examples):,}")
    print(f"  Context truncated: {truncated_count:,}")
    print(f"  Excluded: {excluded_count:,}")
    print(f"  Supervised tokens: {supervised_tokens:,}")

    return examples


def load_model(checkpoint, tokenizer):
    model = TinyTransformer(
        vocab_size=tokenizer.vocab_size(),
        max_seq_len=BLOCK_SIZE
    ).to(device)

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def make_batch(examples):
    max_length = max(
        x.numel() for x, _ in examples
    )

    x_batch = torch.zeros(
        (len(examples), max_length),
        dtype=torch.long
    )

    y_batch = torch.full(
        (len(examples), max_length),
        IGNORE_INDEX,
        dtype=torch.long
    )

    for i, (x, y) in enumerate(examples):
        length = x.numel()
        x_batch[i, :length] = x
        y_batch[i, :length] = y

    return x_batch.to(device), y_batch.to(device)


@torch.inference_mode()
def evaluate(model, dataset):
    total_nll = 0.0
    total_tokens = 0
    total_correct = 0

    record_nll = []
    record_tokens = []
    record_correct = []

    for start in range(0, len(dataset), BATCH_SIZE):
        batch_examples = dataset[start:start + BATCH_SIZE]

        x, y = make_batch(batch_examples)

        logits = model(x)

        flat_logits = logits.reshape(
            -1, model.vocab_size
        )
        flat_targets = y.reshape(-1)

        losses = F.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=IGNORE_INDEX,
            reduction="none"
        ).reshape_as(y)

        mask = y != IGNORE_INDEX

        batch_nll = losses.sum(dim=1)
        batch_tokens = mask.sum(dim=1)

        predictions = logits.argmax(dim=-1)

        batch_correct = (
            (predictions == y) & mask
        ).sum(dim=1)

        total_nll += losses.sum().item()
        total_tokens += mask.sum().item()
        total_correct += batch_correct.sum().item()

        record_nll.extend(batch_nll.tolist())
        record_tokens.extend(batch_tokens.tolist())
        record_correct.extend(batch_correct.tolist())

    mean_nll = total_nll / total_tokens

    return {
        "nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
        "correct": total_correct,
        "record_nll": [
            nll / tokens
            for nll, tokens in zip(record_nll, record_tokens)
        ],
    }


def main():
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    tokenizer = BPETokenizer()

    print(f"Vocabulary size: {tokenizer.vocab_size()}")

    dataset = load_dataset(VAL_PATH, tokenizer)

    models = {
        name: load_model(path, tokenizer)
        for name, path in CHECKPOINTS.items()
    }

    results = {}

    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        results[name] = evaluate(model, dataset)

    print("\n" + "=" * 72)
    print("FULL VALIDATION RESULTS")
    print("=" * 72)

    for name, result in results.items():
        print(f"\n{name}")
        print(f"  Supervised tokens: {result['tokens']:,}")
        print(f"  Mean NLL:          {result['nll']:.6f}")
        print(f"  Perplexity:        {result['perplexity']:.3f}")
        print(
            f"  Top-1 accuracy:    "
            f"{result['correct']:,}/{result['tokens']:,} "
            f"({result['accuracy']:.2%})"
        )

    step0 = results["step0"]
    step1 = results["step1"]

    if step0["tokens"] != step1["tokens"]:
        raise RuntimeError("Models evaluated different token counts")

    improved = sum(
        b < a
        for a, b in zip(
            step0["record_nll"],
            step1["record_nll"]
        )
    )

    worsened = sum(
        b > a
        for a, b in zip(
            step0["record_nll"],
            step1["record_nll"]
        )
    )

    tied = len(dataset) - improved - worsened

    print("\n" + "=" * 72)
    print("STEP1 vs STEP0")
    print("=" * 72)

    print(
        f"  Mean NLL change: "
        f"{step1['nll'] - step0['nll']:+.6f}"
    )

    print(
        f"  Relative NLL change: "
        f"{(step1['nll'] / step0['nll'] - 1) * 100:+.2f}%"
    )

    print(f"  Records improved: {improved:,}")
    print(f"  Records worsened: {worsened:,}")
    print(f"  Records tied:     {tied:,}")


if __name__ == "__main__":
    main()
