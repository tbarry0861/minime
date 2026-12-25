
# python/generate.py
#
# Generate responses for the first 10 Dolly training records.
# Run from the project root:
#   python python/generate.py

import torch

from model import TinyTransformer
from tokenizer import BPETokenizer

from prompt import encode_prompt

CORPUS = "model/data/dolly13.5k.txt"
CHECKPOINT = "model/dolly-bpe-512-response-only-step1.pt"

NUM_CASES = 10
MAX_NEW_TOKENS = 80

device = "cpu"

torch.manual_seed(42)

tokenizer = BPETokenizer()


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


model = TinyTransformer(
    vocab_size=tokenizer.vocab_size(),
    max_seq_len=512
).to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )
)

model.eval()


@torch.no_grad()
def generate(instruction, context_text=""):
    token_ids = encode_prompt(
        tokenizer,
        instruction,
        context_text
    )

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

    return tokenizer.decode(
        context[0, len(token_ids):].tolist()
    )


def main():
    cases = load_cases()

    print(f"Evaluation cases: {len(cases)}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Maximum generated tokens: {MAX_NEW_TOKENS}")

    for index, case in enumerate(cases, start=1):
        print("\n" + "=" * 72)
        print(f"CASE {index}")
        print("=" * 72)

        print("\nInstruction:")
        print(case["instruction"])

        if case["context"]:
            print("\nContext:")
            print(case["context"])

        print("\nExpected response:")
        print(case["expected"])

        generated = generate(
            case["instruction"],
            case["context"]
        )

        print("\nGenerated response:")
        print(generated)


if __name__ == "__main__":
    main()
