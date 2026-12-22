#- Loads the trained PyTorch checkpoint.
#- Invokes build/test_python_inference.
#- Compares all seven test contexts.

import re
import subprocess

import numpy as np
import torch

from model import TinyTransformer

model = TinyTransformer()

model.load_state_dict(
    torch.load(
        "model/dolly-256.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

test_cases = {
    "single byte": [0],
    "two bytes": [72, 105],
    "boundary bytes": [0, 255, 72, 105, 32, 65],
    "eight bytes": list(range(8)),
    "sixteen bytes": list(range(16)),
    "thirty-two bytes": list(range(32)),
    "full context": list(range(64)),
}


def run_c(tokens):
    result = subprocess.run(
        ["./build/test_python_inference", "model/dolly-256.ttm"]
        + [str(t) for t in tokens],
        capture_output=True,
        text=True,
        check=True,
    )
    
    logits = np.full(256, np.nan, dtype=np.float64)

    for line in result.stderr.splitlines():
        match = re.match(r"LOGIT (\d+) ([-+0-9.eE]+)", line)
        if match:
            logits[int(match.group(1))] = float(match.group(2))

    if not np.isfinite(logits).all():
        raise RuntimeError("Missing or invalid C logits")

    return logits


print()
print("C / PYTORCH EQUIVALENCE TEST")
print("=" * 72)
print(f"{'Test':20s} {'Max error':>13s} {'Mean error':>13s} {'RMS error':>13s} {'Top':>7s}")

for name, tokens in test_cases.items():
    token_tensor = torch.tensor([tokens], dtype=torch.long)

    with torch.no_grad():
        python_logits = model(token_tensor)[0, -1, :].numpy()

    c_logits = run_c(tokens)

    difference = np.abs(python_logits - c_logits)

    python_top = int(np.argmax(python_logits))
    c_top = int(np.argmax(c_logits))

    agrees = python_top == c_top

    print(
        f"{name:20s} "
        f"{difference.max():13.3e} "
        f"{difference.mean():13.3e} "
        f"{np.sqrt(np.mean(difference ** 2)):13.3e} "
        f"{'PASS' if agrees else 'FAIL':>7s}"
    )

print("=" * 72)
