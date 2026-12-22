# tiny-llm

A small, byte-level Transformer language model with a PyTorch training pipeline and a native C inference engine.

The project explores the complete path from training a language model to exporting its parameters, loading them in C, and generating text. It is intended to be a practical, inspectable implementation of that workflow—not a production-scale language model.

The emphasis is on correctness, transparency, and measurable behavior across the Python and C implementations.

## 1. Project Objectives

The primary objectives are:

- Train a small language model using PyTorch.
- Export trained model parameters into a compact, documented binary format.
- Load and execute the exported model using a native C inference engine.
- Establish numerical equivalence between the Python and C implementations.
- Exercise the complete inference path, from prompt ingestion through generated text.
- Establish repeatable methods for evaluating correctness, performance, and energy efficiency.

The project separates model training from model execution. Python provides the training and reference environment; C provides the standalone inference implementation.

## 2. Engineering Principles

**Reproducibility and repeatability are foundational. Faster, cheaper, and better are optimization objectives.**

These principles govern both the implementation and how its results are evaluated.

### Reproducibility

A result should be traceable to the conditions that produced it.

Relevant information includes:

- Source revision and build configuration.
- Model architecture and parameter dimensions.
- Dataset identity and training/validation split.
- Training configuration and random seeds.
- Checkpoint provenance and export format.
- Execution environment and measurement methodology.

Model artifacts and reported results should be identifiable and attributable to a particular configuration.

### Repeatability

A process should be capable of being executed again under controlled conditions.

This applies to:

- Training and evaluation.
- Model export and loading.
- Python/C numerical equivalence testing.
- Text generation.
- Performance and energy measurements.

Where exact determinism is not achievable, variability should be characterized rather than ignored.

### Optimization Objectives

Once correctness and repeatability are established, the project can pursue three complementary objectives:

- **Faster:** increase end-to-end inference throughput, measured in tokens per second.
- **Cheaper:** reduce energy consumption, measured in tokens per watt-hour.
- **Better:** improve generated-text quality and implementation quality without compromising correctness or reproducibility.

### Measurement Before Optimization

Measurements must have defined boundaries and repeatable workloads.

For inference, the principal measurement boundary is the complete operation from prompt ingestion through generated-text production—not merely an isolated matrix operation or model layer.

Prompt length, generated-token count, model artifact, execution environment, elapsed time, and energy consumption are all relevant to meaningful comparisons.

## 3. System Architecture

The system has three principal components.

### Python training environment

PyTorch provides:

- Model definition.
- Dataset preparation.
- Training and validation.
- Checkpoint persistence.
- Reference inference.
- Model parameter export.

### TTM model interchange format

The TTM file is the boundary between the Python model and the C inference engine.

It contains the model configuration and serialized parameter payload in a format understood by the C loader.

### Native C inference engine

The C implementation provides:

- Model file loading and validation.
- Tensor operations.
- Transformer computation.
- Vocabulary projection.
- Greedy token selection.
- Autoregressive text generation.
- Memory allocation and cleanup.

The C implementation is currently a hosted application-level inference engine. Kernel or freestanding integration is outside the scope of the current project.

## 4. Model Architecture

The current model is a small, decoder-style, byte-level Transformer.

| Parameter | Value |
|---|---:|
| Vocabulary size | 256 |
| Maximum sequence length | 64 |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Feed-forward dimension | 256 |
| Transformer layers | 2 |
| Total parameters | 136,704 |

The model uses:

- Byte-token embeddings.
- Positional embeddings.
- Causal self-attention.
- Multi-head attention.
- Feed-forward layers with GELU activation.
- Residual connections and layer normalization.
- A vocabulary projection producing next-byte logits.

The model predicts the next byte in a sequence. During generation, the predicted byte is appended to the context and used to produce the next prediction.

## 5. Tokenization

The model uses a byte-level tokenizer.

Each input byte maps directly to a vocabulary entry from 0 through 255. This avoids a separate vocabulary-building process and allows arbitrary text to be represented as byte sequences.

The tokenizer supports encoding and decoding, including UTF-8 text. Multi-byte UTF-8 characters are represented by their constituent bytes.

This is deliberately simple. It also means that the model's output units are bytes, not words or conventional subword tokens.

## 