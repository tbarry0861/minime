# python/train_response_only.py
#
# Train a BPE Transformer using response-only loss.
# Instructions and optional context condition generation,
# but do not contribute to the training loss.
#
# Run from the project root:
#   python python/train_response_only.py

import re
import torch
import torch.nn.functional as F
from prompt import encode_prompt

from pathlib import Path

from model import TinyTransformer
from tokenizer import BPETokenizer


SEED = 42
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

# Training configuration.
BATCH_SIZE = 32
BLOCK_SIZE = 512
MAX_STEPS = 10000
EVAL_INTERVAL = 200
LEARNING_RATE = 0.0001

device = "cpu"

TRAIN_PATH = Path("model/data/dolly13.5k.txt")
VAL_PATH = Path("model/data/dolly1.5k.txt")

CHECKPOINT_PATH = Path(
    "model/dolly-bpe-512-response-only.pt"
)

if CHECKPOINT_PATH.exists():
    raise FileExistsError(
        f"Checkpoint already exists: {CHECKPOINT_PATH}"
    )

FIELD_PATTERN = re.compile(
    r"(?m)^(Instruction|Context|Response):[ \t]*$"
)

IGNORE_INDEX = -100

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

    # The instruction and response must fit even without context.
    prefix_ids = encode_prompt(
        tokenizer,
        instruction
    )

    mandatory_length = len(prefix_ids) + len(response_ids)

    if mandatory_length > BLOCK_SIZE:
        return None, False

    context_truncated = False

    if context:
        # Get token boundaries in the original context text.
        context_encoding = tokenizer.tokenizer.encode(context)
        offsets = context_encoding.offsets

        # Estimate the available context-token budget.
        context_header_length = len(tokenizer.encode("Context:\n"))

        available_context = (
            BLOCK_SIZE
            - mandatory_length
            - context_header_length
        )

        keep = min(len(offsets), max(0, available_context))

        # Retain a prefix of the original context at token boundaries.
        # Re-encode the complete prompt each time, so BPE boundaries
        # are handled consistently with generation.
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
            prefix_ids = encode_prompt(
                tokenizer,
                instruction
            )

        context_truncated = keep < len(offsets)

    input_ids = prefix_ids + response_ids

    if len(input_ids) > BLOCK_SIZE:
        raise AssertionError("Sequence exceeds BLOCK_SIZE")

    targets = input_ids[1:].copy()

    # Only response tokens contribute to the training loss.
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

    if not examples:
        raise ValueError(f"No usable records in {path}")

    supervised_tokens = sum(
        int((y != IGNORE_INDEX).sum())
        for _, y in examples
    )

    print(f"\n{path}:")
    print(f"  Records: {len(records):,}")
    print(f"  Accepted: {len(examples):,}")
    print(f"  Context truncated: {truncated_count:,}")
    print(f"  Excluded: {excluded_count:,}")
    print(f"  Supervised response tokens: {supervised_tokens:,}")

    return examples


def get_batch(source):
    indices = torch.randint(
        len(source),
        (BATCH_SIZE,)
    ).tolist()

    batch = [source[i] for i in indices]

    max_length = max(
        x.numel() for x, _ in batch
    )

    x_batch = torch.zeros(
        (BATCH_SIZE, max_length),
        dtype=torch.long
    )

    y_batch = torch.full(
        (BATCH_SIZE, max_length),
        IGNORE_INDEX,
        dtype=torch.long
    )

    for i, (x, y) in enumerate(batch):
        length = x.numel()

        x_batch[i, :length] = x
        y_batch[i, :length] = y

    return x_batch.to(device), y_batch.to(device)


def calculate_loss(logits, targets):
    return F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX
    )


@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for name, source in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = torch.zeros(20)

        for k in range(20):
            x, y = get_batch(source)
            logits = model(x)

            loss = calculate_loss(logits, y)
            losses[k] = loss.item()

        results[name] = losses.mean().item()

    model.train()

    return results


# Load tokenizer and prepare independent datasets.
tokenizer = BPETokenizer()

print(f"Vocabulary size: {tokenizer.vocab_size()}")

train_data = load_dataset(
    TRAIN_PATH,
    tokenizer
)

val_data = load_dataset(
    VAL_PATH,
    tokenizer
)

# Temporary data-pipeline validation; does not train.  VVV
if 0:
    x, y = get_batch(train_data)
    print(f"Batch input shape: {tuple(x.shape)}")
    print(f"Batch target shape: {tuple(y.shape)}")
    print(f"Supervised targets in batch: {(y != IGNORE_INDEX).sum().item():,}")
    if not (y != IGNORE_INDEX).any():
        raise RuntimeError("Batch contains no supervised response targets")
    print("Data pipeline validation: PASS")
    raise SystemExit(0)
# Temporary data-pipeline validation; does not train.  ^^^

# Initialize a fresh model.
model = TinyTransformer(
    vocab_size=tokenizer.vocab_size(),
    max_seq_len=BLOCK_SIZE
).to(device)

print("\nInitialized new model with fresh weights")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# Train.
model.train()

for step in range(MAX_STEPS):
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss()

        print(
            f"step {step:4d}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    x, y = get_batch(train_data)

    logits = model(x)
    loss = calculate_loss(logits, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# Final evaluation.
losses = estimate_loss()

print(
    f"\nfinal: "
    f"train loss {losses['train']:.4f}, "
    f"val loss {losses['val']:.4f}"
)

torch.save(
    model.state_dict(),
    CHECKPOINT_PATH
)

print(f"Saved: {CHECKPOINT_PATH}")