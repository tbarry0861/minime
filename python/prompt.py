def encode_prompt(tokenizer, instruction, context=""):
    prompt = f"Instruction:\n{instruction}\n\n"

    if context:
        prompt += f"Context:\n{context}\n\n"

    prompt += "Response:\n"

    return tokenizer.encode(prompt)


def encode_response_prefix(tokenizer, instruction, context=""):
    prompt = f"Instruction:\n{instruction}\n\n"

    if context:
        prompt += f"Context:\n{context}\n\n"

    prompt += "Response:\n"

    return tokenizer.encode(prompt)


def encode_context(tokenizer, context):
    return tokenizer.encode(context + "\n\n")