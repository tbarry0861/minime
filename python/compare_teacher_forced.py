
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

    total_nll = 0.0
    correct_top1 = 0

    for index, target_id in enumerate(response_ids):
        # Supply the prompt and all preceding correct response tokens.
        input_ids = prompt_ids + response_ids[:index]

        # Match the model's sliding context window.
        input_ids = input_ids[-model.max_seq_len:]

        context = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device,
        )

        logits = model(context)[:, -1, :].squeeze(0)

        log_probs = torch.log_softmax(logits, dim=-1)

        total_nll -= log_probs[target_id].item()

        predicted_id = torch.argmax(logits).item()

        if predicted_id == target_id:
            correct_top1 += 1

    token_count = len(response_ids)
    mean_nll = total_nll / token_count

    return {
        "tokens": token_count,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "top1_accuracy": correct_top1 / token_count,
        "correct_top1": correct_top1,
        "total_nll": total_nll,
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

        for name, model in models.items():
            result = evaluate(model, tokenizer, case)
            results[name].append(result)

            print(
                f"{name:6s} "
                f"tokens={result['tokens']:4d} "
                f"NLL={result['mean_nll']:.6f} "
                f"PPL={result['perplexity']:.3f} "
                f"top1={result['correct_top1']}/{result['tokens']} "
                f"({result['top1_accuracy']:.2%})"
            )

    print("\n" + "=" * 72)
    print("AGGREGATE RESULTS")
    print("=" * 72)

    for name, rows in results.items():
        total_tokens = sum(row["tokens"] for row in rows)
        total_nll = sum(row["total_nll"] for row in rows)
        total_correct = sum(row["correct_top1"] for row in rows)

        mean_nll = total_nll / total_tokens

        print(f"\n{name}")
        print(f"  Response tokens: {total_tokens}")
        print(f"  Mean NLL:        {mean_nll:.6f}")
        print(f"  Perplexity:      {math.exp(mean_nll):.3f}")
        print(
            f"  Top-1 accuracy:  "
            f"{total_correct}/{total_tokens} "
            f"({total_correct / total_tokens:.2%})"
        )


if __name__ == "__main__":
    main()
