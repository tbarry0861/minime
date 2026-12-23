
# python/generate.py
#
# Generate text from a trained BPE Transformer.
# Run from the project root:
#   python python/generate.py

import torch

from model import TinyTransformer
from tokenizer import BPETokenizer

CHECKPOINT = "model/dolly-bpe-256.pt"
MAX_NEW_TOKENS = 80

device = "cpu"

torch.manual_seed(42)

tokenizer = BPETokenizer()

model = TinyTransformer(
    vocab_size=tokenizer.vocab_size(),
    max_seq_len=256
).to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )
)

model.eval()

PROMPTS = [
    "who",
    "what",
    "when",
    "where",
    "how",
    "why",
]


@torch.no_grad()
def generate(prompt):
    token_ids = tokenizer.encode(prompt)

    context = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    for _ in range(MAX_NEW_TOKENS):
        context_window = context[:, -model.max_seq_len:]

        logits = model(context_window)

        next_token_logits = logits[:, -1, :]

        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        context = torch.cat(
            (context, next_token),
            dim=1
        )

    return tokenizer.decode(context[0].tolist())


for prompt in PROMPTS:
    print()
    print(f"Prompt: {prompt}")
    print(f"Output: {generate(prompt)}")

