# Trains a byte-level transformer language model.
# Uses fresh model weights and a fresh AdamW optimizer.
# Training configuration and corpus are defined below.
# Saves the resulting checkpoint to a distinct experiment path.

import torch
import torch.nn.functional as F
import random
import numpy as np
from pathlib import Path

from model import TinyTransformer

SEED = 42
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

# Training configuration.
BATCH_SIZE = 32
BLOCK_SIZE = 256
MAX_STEPS = 3500
EVAL_INTERVAL = 200
LEARNING_RATE = 0.001

device = "cpu"

# Load the byte-level corpus and make a chronological 90/10 split.
corpus_path = Path("model/data/dolly15k.txt")
data = corpus_path.read_bytes()

split = int(len(data) * 0.90)

train_data = torch.tensor(list(data[:split]), dtype=torch.long)
val_data = torch.tensor(list(data[split:]), dtype=torch.long)

print(f"Corpus bytes: {len(data):,}")
print(f"Training bytes: {len(train_data):,}")
print(f"Validation bytes: {len(val_data):,}")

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

model = TinyTransformer().to(device)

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
                logits.reshape(-1, 256),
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
        logits.reshape(-1, 256),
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

Path("model").mkdir(exist_ok=True)

checkpoint_path = Path("model/dolly-256.pt")
torch.save(model.state_dict(), checkpoint_path)

print(f"Saved: {checkpoint_path}")

