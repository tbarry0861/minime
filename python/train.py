
# Trains a BPE Transformer language model.
# Uses fresh model weights and a fresh AdamW optimizer.
# Training and validation corpora are separate.
# Saves the resulting checkpoint to a distinct experiment path.

import torch
import torch.nn.functional as F
from pathlib import Path

from model import TinyTransformer
from tokenizer import BPETokenizer

SEED = 42
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

# Training configuration.
BATCH_SIZE = 32
BLOCK_SIZE = 256
MAX_STEPS = 10000
EVAL_INTERVAL = 200
LEARNING_RATE = 0.001

device = "cpu"

# Load and encode the separate corpus partitions.
tokenizer = BPETokenizer()

train_text = Path("model/data/dolly13.5k.txt").read_text(
    encoding="utf-8"
)

val_text = Path("model/data/dolly1.5k.txt").read_text(
    encoding="utf-8"
)

train_ids = tokenizer.encode(train_text)
val_ids = tokenizer.encode(val_text)

train_data = torch.tensor(train_ids, dtype=torch.long)
val_data = torch.tensor(val_ids, dtype=torch.long)

print(f"Vocabulary size: {tokenizer.vocab_size()}")
print(f"Training tokens: {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")

def get_batch(source):
    ix = torch.randint(
        len(source) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        source[i:i + BLOCK_SIZE] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + BLOCK_SIZE + 1] for i in ix
    ])

    return x.to(device), y.to(device)


model = TinyTransformer(
    vocab_size=tokenizer.vocab_size(),
    max_seq_len=BLOCK_SIZE
).to(device)

print("Initialized new model with fresh weights")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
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

            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                y.reshape(-1)
            )

            losses[k] = loss.item()

        results[name] = losses.mean().item()

    model.train()
    return results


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

    loss = F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        y.reshape(-1)
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


losses = estimate_loss()

print(
    f"final: train loss {losses['train']:.4f}, "
    f"val loss {losses['val']:.4f}"
)

checkpoint_path = Path("model/dolly-bpe-256.pt")
torch.save(model.state_dict(), checkpoint_path)

print(f"Saved: {checkpoint_path}")
