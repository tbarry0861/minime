import re

import numpy as np
import torch

from model import TinyTransformer


# Reconstruct exactly the model exported to TTM.
torch.manual_seed(42)

model = TinyTransformer()
model.eval()

# ASCII bytes for "Hi".
tokens = torch.tensor([[72, 105]], dtype=torch.long)

with torch.no_grad():
    python_logits = model(tokens)[0, -1, :].numpy()

# Read C diagnostic output.
c_logits = np.full(256, np.nan, dtype=np.float64)

with open("build/c_logits.txt") as f:
    for line in f:
        match = re.match(r"LOGIT (\d+) ([-+0-9.eE]+)", line)
        if match:
            index = int(match.group(1))
            value = float(match.group(2))
            c_logits[index] = value

if not np.isfinite(c_logits).all():
    raise ValueError("C output is missing or contains invalid logits")

difference = np.abs(python_logits - c_logits)

python_top = int(np.argmax(python_logits))
c_top = int(np.argmax(c_logits))

print("Prompt: Hi")
print("Compared logits:", len(c_logits))
print()
print("Python top token:", python_top)
print("C top token:     ", c_top)
print("Top token agrees:", python_top == c_top)
print()
print("Maximum absolute error:", difference.max())
print("Mean absolute error:   ", difference.mean())
print("RMS error:             ", np.sqrt(np.mean(difference ** 2)))
print()
print("Largest differences:")

for i in np.argsort(difference)[-10:][::-1]:
    print(
        f"token {i:3d}: "
        f"Python={python_logits[i]: .9f} "
        f"C={c_logits[i]: .9f} "
        f"diff={difference[i]:.9g}"
    )
