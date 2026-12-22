
CC      = clang
CFLAGS  = -std=c11 -Wall -Wextra -Wpedantic -O3 -I./include
LDFLAGS = -lm

BUILD   = build

PYTHON      = python
CHECKPOINT  = model/dolly-256.pt
TRAINED_TTM = model/dolly-256.ttm

CORE_SRC = \
    src/tensor.c \
    src/attention.c \
    src/mha.c \
    src/transformer.c \
    src/embedding.c \
    src/sampling.c \
    src/inference.c \
    src/generation.c \
    src/tokenizer.c \
    src/model_format.c \
    src/model_loader.c \
    src/model_file.c \
    src/tt_alloc.c

MAIN_SRC = src/main.c

TESTS = \
    test_tensor \
    test_linear \
    test_norm \
    test_gelu \
    test_attention \
    test_mha \
    test_transformer_block \
    test_embedding \
    test_position \
    test_projection \
    test_sampling \
    test_inference \
    test_model_format \
    test_model_loader \
    test_model_loader_invalid \
    test_model_file \
    test_model_file_failures \
    test_generation \
    test_allocator \
    test_end_to_end \
    test_generation_memory \
    test_allocation_failure \
    test_model_loader_allocation_failure \
	test_generation_deterministic \
	test_generation_validation \
	test_tokenizer \
	test_ffn
	
.PHONY: all clean test model run

all: tiny_transformer

$(BUILD):
	mkdir -p $(BUILD)

tiny_transformer: $(CORE_SRC) $(MAIN_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(CORE_SRC) $(MAIN_SRC) $(LDFLAGS) -o $@

# Synthetic model generator
make_model: tools/make_model.c | $(BUILD)
	$(CC) $(CFLAGS) tools/make_model.c -o $@

model: make_model
	mkdir -p model
	./make_model model/weights.ttm

# Interactive inference
run: tiny_transformer
	./tiny_transformer model/dolly-256.ttm

# Trained language model workflow
.PHONY: train export-trained verify-trained deploy-model run-trained backup-model equivalence

train: backup-model
	$(PYTHON) python/train.py

export-trained: $(CHECKPOINT)
	$(PYTHON) python/export.py --checkpoint $(CHECKPOINT) --output $(TRAINED_TTM)

verify-trained: export-trained $(BUILD)/test_python_inference
	$(PYTHON) python/test_equivalence.py

deploy-model: verify-trained

run-trained: tiny_transformer
	./tiny_transformer $(TRAINED_TTM)

backup-model:
	mkdir -p model/backup
	cp -p $(CHECKPOINT) model/backup/
	cp -p $(TRAINED_TTM) model/backup/

# C/Python inference equivalence diagnostic
$(BUILD)/test_python_inference: tests/test_python_inference.c $(CORE_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -DTEST -I./include $^ $(LDFLAGS) -o $@

# C/Python numerical equivalence
equivalence: verify-trained

# Individual test executables
test_tensor: src/tensor.c tests/test_tensor.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_linear: src/tensor.c tests/test_linear.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_norm: src/tensor.c tests/test_norm.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_gelu: src/tensor.c tests/test_gelu.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_attention: src/attention.c src/tensor.c src/tt_alloc.c tests/test_attention.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_mha: src/tensor.c src/attention.c src/tt_alloc.c src/mha.c tests/test_mha.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_transformer_block: src/tensor.c src/attention.c src/mha.c src/transformer.c src/tt_alloc.c tests/test_transformer_block.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_ffn: src/tensor.c src/attention.c src/mha.c src/transformer.c src/tt_alloc.c tests/test_ffn.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_embedding: src/tensor.c src/embedding.c tests/test_embedding.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_position: src/tensor.c src/embedding.c tests/test_position.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_projection: src/tensor.c src/embedding.c tests/test_projection.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_sampling: src/sampling.c tests/test_sampling.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_inference: $(CORE_SRC) tests/test_inference.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_tokenizer: src/tokenizer.c tests/test_tokenizer.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_format: src/model_format.c tests/test_model_format.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_loader: src/tt_alloc.c src/model_format.c src/model_loader.c tests/test_model_loader.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_loader_invalid: src/tt_alloc.c src/model_format.c src/model_loader.c tests/test_model_loader_invalid.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_file: $(CORE_SRC) tests/test_model_file.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_file_failures: $(CORE_SRC) tests/test_model_file_failures.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_generation: $(CORE_SRC) tests/test_generation.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_generation_deterministic: $(CORE_SRC) tests/test_generation_deterministic.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_generation_validation: $(CORE_SRC) tests/test_generation_validation.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_allocator: src/tt_alloc.c tests/test_allocator.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_end_to_end: $(CORE_SRC) tests/test_end_to_end.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_generation_memory: $(CORE_SRC) tests/test_generation_memory.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_allocation_failure: $(CORE_SRC) tests/test_allocation_failure.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_model_loader_allocation_failure: $(CORE_SRC) tests/test_model_loader_allocation_failure.c | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

# Build and execute every test
test: $(TESTS)
	@set -e; \
	for t in $(TESTS); do \
		echo ""; \
		echo "=== $$t ==="; \
		./$$t; \
	done

clean:
	rm -rf $(BUILD)/* tiny_transformer make_model $(TESTS)
	rm -f *.o
