# - Its standalone execution currently creates a randomly initialized model.
# - It does not export the trained checkpoint.
# - We must preserve that existing behavior while adding an explicit trained-checkpoint export mode.

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from model import TinyTransformer


def tensor_bytes(tensor):
    values = tensor.detach().cpu().numpy()
    values = np.asarray(values, dtype="<f4", order="C")

    if not np.isfinite(values).all():
        raise ValueError("Model contains non-finite parameters")

    return values.tobytes(order="C")


def export_model(model, output_path):
    # TTM header: magic, version, header size, six dimensions.
    header = b"TTM1" + struct.pack(
        "<8I",
        1,
        36,
        model.vocab_size,
        model.max_seq_len,
        model.embed_dim,
        model.num_heads,
        model.hidden_dim,
        model.num_layers,
    )

    payload = []

    # Embeddings.
    payload.append(tensor_bytes(model.token_embeddings))
    payload.append(tensor_bytes(model.position_embeddings))

    # Transformer layers, in the exact order expected by the C loader.
    for layer in model.layers:
        payload.extend([
            tensor_bytes(layer.WQ),
            tensor_bytes(layer.WK),
            tensor_bytes(layer.WV),
            tensor_bytes(layer.WO),
            tensor_bytes(layer.gamma1),
            tensor_bytes(layer.beta1),
            tensor_bytes(layer.W1),
            tensor_bytes(layer.b1),
            tensor_bytes(layer.W2),
            tensor_bytes(layer.b2),
            tensor_bytes(layer.gamma2),
            tensor_bytes(layer.beta2),
        ])

    # Final normalization and vocabulary projection.
    payload.extend([
        tensor_bytes(model.final_gamma),
        tensor_bytes(model.final_beta),
        tensor_bytes(model.vocab_weights),
        tensor_bytes(model.vocab_bias),
    ])

    payload = b"".join(payload)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    expected_size = 36 + parameter_count * 4

    if len(header) + len(payload) != expected_size:
        raise ValueError("Unexpected TTM file size")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_bytes(header + payload)

    print(f"Exported: {output_path}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Payload: {len(payload):,} bytes")
    print(f"File size: {output_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint")
    parser.add_argument("--output")

    args = parser.parse_args()

    torch.manual_seed(42)

    model = TinyTransformer()

    if args.checkpoint:
        model.load_state_dict(
            torch.load(
                args.checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )
        output_path = args.output or "model/tinyshakespeare.ttm"
    else:
        output_path = args.output or "model/python_test.ttm"

    model.eval()
    export_model(model, output_path)