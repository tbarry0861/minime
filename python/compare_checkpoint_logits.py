
# python/compare_checkpoint_logits.py
#
# Compare next-token predictions from two checkpoints.
# Run from the project root:
#   python python/compare_checkpoint_logits.py

import torch
import torch.nn.functional as F

from model import TinyTransformer
from tokenizer import BPETokenizer
from prompt import encode_prompt


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

CORPUS = "model/data/dolly13.5k.txt"

CHECKPOINT_OLD = (
    "model/dolly-bpe-512-response-only-step0.pt"
)

CHECKPOINT_NEW = (
    "model/dolly-bpe-512-response-only-step1.pt"
)

NUM_CASES = 10
TOP_K = 10

device = "cpu"


# ------------------------------------------------------------
# Initialization
# ------------------------------------------------------------

torch.manual_seed(42)

tokenizer = BPETokenizer()

model_config = {
    "vocab_size": tokenizer.vocab_size(),
    "max_seq_len": 512,
    "embed_dim": 256,
    "num_heads": 4,
    "hidden_dim": 256,
    "num_layers": 2,
}


# ------------------------------------------------------------
# Load evaluation cases
# ------------------------------------------------------------

def load_cases():
    with open(CORPUS, "r", encoding="utf-8") as file:
        content = file.read()

    cases = []

    for record in content.split("\n---\n"):
        if not record.strip():
            continue

        instruction = ""
        context = ""
        response = ""

        section = None

        for line in record.splitlines():
            if line == "Instruction:":
                section = "instruction"
            elif line == "Context:":
                section = "context"
            elif line == "Response:":
                section = "response"
            elif section == "instruction":
                instruction += line + "\n"
            elif section == "context":
                context += line + "\n"
            elif section == "response":
                response += line + "\n"

        instruction = instruction.strip()
        context = context.strip()
        response = response.strip()

        if instruction and response:
            cases.append({
                "instruction": instruction,
                "context": context,
                "expected": response,
            })

        if len(cases) == NUM_CASES:
            break

    if len(cases) != NUM_CASES:
        raise ValueError(
            f"Expected {NUM_CASES} records, found {len(cases)}"
        )

    return cases


# ------------------------------------------------------------
# Load checkpoints
# ------------------------------------------------------------

def load_model(checkpoint_path):
    model = TinyTransformer(**model_config).to(device)

    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ------------------------------------------------------------
# Get next-token distribution
# ------------------------------------------------------------

@torch.no_grad()
def get_distribution(model, token_ids):
    # Match generate.py's context-window behavior.
    context_window = token_ids[-model.max_seq_len:]

    context = torch.tensor(
        [context_window],
        dtype=torch.long,
        device=device
    )

    logits = model(context)
    next_token_logits = logits[:, -1, :].squeeze(0)

    probabilities = F.softmax(
        next_token_logits,
        dim=-1
    )

    return next_token_logits, probabilities


# ------------------------------------------------------------
# Distribution comparison
# ------------------------------------------------------------

def jensen_shannon_divergence(p, q):
    epsilon = 1e-12

    p = p.clamp_min(epsilon)
    q = q.clamp_min(epsilon)

    p = p / p.sum()
    q = q / q.sum()

    midpoint = 0.5 * (p + q)

    kl_p = torch.sum(p * torch.log(p / midpoint))
    kl_q = torch.sum(q * torch.log(q / midpoint))

    return (0.5 * (kl_p + kl_q)).item()


def show_top_tokens(label, probabilities):
    values, indices = torch.topk(
        probabilities,
        k=TOP_K
    )

    print(f"\n{label}")

    for rank, (value, token_id) in enumerate(
        zip(values.tolist(), indices.tolist()),
        start=1
    ):
        token_text = repr(tokenizer.decode([token_id]))

        print(
            f"  {rank:2d}. "
            f"ID={token_id:4d} "
            f"P={value:.6f} "
            f"Token={token_text}"
        )


# ------------------------------------------------------------
# Main comparison
# ------------------------------------------------------------

def main():
    print("Loading checkpoints...")

    old_model = load_model(CHECKPOINT_OLD)
    new_model = load_model(CHECKPOINT_NEW)

    cases = load_cases()

    print(f"Vocabulary size: {tokenizer.vocab_size()}")
    print(f"Evaluation cases: {len(cases)}")
    print(f"Model configuration: {model_config}")

    agreement_count = 0
    divergence_values = []

    for index, case in enumerate(cases, start=1):
        token_ids = encode_prompt(
            tokenizer,
            case["instruction"],
            case["context"]
        )

        old_logits, old_probs = get_distribution(
            old_model,
            token_ids
        )

        new_logits, new_probs = get_distribution(
            new_model,
            token_ids
        )

        old_top = torch.argmax(old_probs).item()
        new_top = torch.argmax(new_probs).item()

        agreement = old_top == new_top

        if agreement:
            agreement_count += 1

        divergence = jensen_shannon_divergence(
            old_probs,
            new_probs
        )

        divergence_values.append(divergence)

        print("\n" + "=" * 72)
        print(f"CASE {index}")
        print("=" * 72)

        print(f"Instruction: {case['instruction']}")
        print(f"Prompt tokens: {len(token_ids)}")
        print(f"Top prediction agrees: {agreement}")
        print(f"Old top token ID: {old_top}")
        print(f"New top token ID: {new_top}")
        print(f"Jensen-Shannon divergence: {divergence:.8f}")

        show_top_tokens("STEP0 TOP TOKENS", old_probs)
        show_top_tokens("STEP1 TOP TOKENS", new_probs)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)

    print(f"Cases compared: {len(cases)}")
    print(
        f"Top-token agreement: "
        f"{agreement_count}/{len(cases)}"
    )

    print(
        f"Average Jensen-Shannon divergence: "
        f"{sum(divergence_values) / len(divergence_values):.8f}"
    )


if __name__ == "__main__":
    main()
