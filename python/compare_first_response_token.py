
import math
import torch

from model import TinyTransformer
from tokenizer import BPETokenizer
from prompt import encode_prompt


CORPUS = "model/data/dolly13.5k.txt"

CHECKPOINTS = {
    "step0": "model/dolly-bpe-512-response-only-step0.pt",
    "step1": "model/dolly-bpe-512-response-only-step1.pt",
}

NUM_CASES = 10
device = "cpu"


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
                "response": response,
            })

        if len(cases) == NUM_CASES:
            break

    if len(cases) != NUM_CASES:
        raise ValueError(
            f"Expected {NUM_CASES} records, found {len(cases)}"
        )

    return cases


def load_model(checkpoint, tokenizer):
    model = TinyTransformer(
        vocab_size=tokenizer.vocab_size(),
        max_seq_len=512,
        embed_dim=256,
        num_heads=4,
        hidden_dim=256,
        num_layers=2,
    ).to(device)

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


@torch.inference_mode()
def evaluate(model, tokenizer, case):
    prompt_ids = encode_prompt(
        tokenizer,
        case["instruction"],
        case["context"],
    )

    response_ids = tokenizer.encode(case["response"])

    if not response_ids:
        raise ValueError("Empty response encountered")

    target_id = response_ids[0]

    # Match generate.py: retain the last 512 prompt tokens.
    context = torch.tensor(
        [prompt_ids[-model.max_seq_len:]],
        dtype=torch.long,
        device=device,
    )

    logits = model(context)[:, -1, :].squeeze(0)

    log_probs = torch.log_softmax(logits, dim=-1)
    target_log_prob = log_probs[target_id].item()

    # Rank 1 means the target is the model's top prediction.
    target_rank = (
        1 + (logits > logits[target_id]).sum().item()
    )

    top_id = torch.argmax(logits).item()

    return {
        "target_id": target_id,
        "target_text": tokenizer.decode([target_id]),
        "target_probability": math.exp(target_log_prob),
        "target_rank": target_rank,
        "top_id": top_id,
        "top_text": tokenizer.decode([top_id]),
        "nll": -target_log_prob,
    }


def main():
    torch.manual_seed(42)

    tokenizer = BPETokenizer()
    cases = load_cases()

    models = {
        name: load_model(path, tokenizer)
        for name, path in CHECKPOINTS.items()
    }

    results = {name: [] for name in CHECKPOINTS}

    for index, case in enumerate(cases, start=1):
        print(f"\nCASE {index}")
        print("-" * 72)
        print(f"Instruction: {case['instruction'][:100]}")
        print(f"Expected response: {case['response'][:100]}")

        for name, model in models.items():
            result = evaluate(model, tokenizer, case)
            results[name].append(result)

            print(
                f"{name:6s} "
                f"target={result['target_text']!r:12s} "
                f"prob={result['target_probability']:.6f} "
                f"rank={result['target_rank']:4d} "
                f"top={result['top_text']!r}"
            )

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)

    for name, rows in results.items():
        mean_probability = sum(
            row["target_probability"] for row in rows
        ) / len(rows)

        mean_rank = sum(
            row["target_rank"] for row in rows
        ) / len(rows)

        mean_nll = sum(
            row["nll"] for row in rows
        ) / len(rows)

        top_matches = sum(
            row["target_rank"] == 1 for row in rows
        )

        print(f"\n{name}")
        print(f"  Mean target probability: {mean_probability:.6f}")
        print(f"  Mean target rank:        {mean_rank:.1f}")
        print(f"  Mean target NLL:         {mean_nll:.6f}")
        print(f"  Correct top predictions: {top_matches}/{len(rows)}")


if __name__ == "__main__":
    main()
