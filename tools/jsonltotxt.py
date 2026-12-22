# convert a jsonl file to simple txt file
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])

count = 0

with source.open("r", encoding="utf-8") as src, \
     destination.open("w", encoding="utf-8") as dst:

    for line in src:
        if not line.strip():
            continue

        record = json.loads(line)

        instruction = record.get("instruction", "").strip()
        context = record.get("context", "").strip()
        response = record.get("response", "").strip()

        if not instruction or not response:
            continue

        dst.write("Instruction:\n")
        dst.write(instruction + "\n\n")

        if context:
            dst.write("Context:\n")
            dst.write(context + "\n\n")

        dst.write("Response:\n")
        dst.write(response + "\n\n")
        dst.write("---\n\n")

        count += 1

print(f"Converted {count} records")
print(f"Output: {destination}")

