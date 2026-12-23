import math
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Attention projections: C linear() uses [input, output].
        self.WQ = nn.Parameter(torch.empty(embed_dim, embed_dim))
        self.WK = nn.Parameter(torch.empty(embed_dim, embed_dim))
        self.WV = nn.Parameter(torch.empty(embed_dim, embed_dim))
        self.WO = nn.Parameter(torch.empty(embed_dim, embed_dim))

        # First normalization.
        self.gamma1 = nn.Parameter(torch.ones(embed_dim))
        self.beta1 = nn.Parameter(torch.zeros(embed_dim))

        # Feed-forward network.
        self.W1 = nn.Parameter(torch.empty(embed_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))

        self.W2 = nn.Parameter(torch.empty(hidden_dim, embed_dim))
        self.b2 = nn.Parameter(torch.zeros(embed_dim))

        # Second normalization.
        self.gamma2 = nn.Parameter(torch.ones(embed_dim))
        self.beta2 = nn.Parameter(torch.zeros(embed_dim))

        self.reset_parameters()

    def reset_parameters(self):
        for weight in (
            self.WQ, self.WK, self.WV, self.WO,
            self.W1, self.W2
        ):
            nn.init.normal_(weight, mean=0.0, std=0.02)

    @staticmethod
    def layer_norm(x, gamma, beta):
        mean = x.mean(dim=-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)

        normalized = (x - mean) * torch.rsqrt(variance + 1e-5)

        return normalized * gamma + beta

    @staticmethod
    def gelu(x):
        sqrt_2_over_pi = 0.7978845608

        inner = sqrt_2_over_pi * (
            x + 0.044715 * x * x * x
        )

        return 0.5 * x * (1.0 + torch.tanh(inner))

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # Q, K, V projections.
        Q = x @ self.WQ
        K = x @ self.WK
        V = x @ self.WV

        # Split into contiguous heads.
        Q = Q.reshape(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.reshape(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.reshape(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention.
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask: positions cannot attend to future positions.
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool,
                       device=x.device),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)

        context = attention_weights @ V

        # Reassemble heads.
        context = context.transpose(1, 2).contiguous().reshape(
            batch_size, seq_len, self.embed_dim
        )

        # Output projection.
        attention_output = context @ self.WO

        # First residual and normalization.
        h = self.layer_norm(
            x + attention_output,
            self.gamma1,
            self.beta1
        )

        # Feed-forward network.
        ff = self.gelu(h @ self.W1 + self.b1)
        ff = ff @ self.W2 + self.b2

        # Second residual and normalization.
        return self.layer_norm(
            h + ff,
            self.gamma2,
            self.beta2
        )


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=256,
        max_seq_len=256,
        embed_dim=256,
        num_heads=4,
        hidden_dim=256,
        num_layers=2
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Token and learned absolute position embeddings.
        self.token_embeddings = nn.Parameter(
            torch.empty(vocab_size, embed_dim)
        )

        self.position_embeddings = nn.Parameter(
            torch.empty(max_seq_len, embed_dim)
        )

        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        # Final normalization.
        self.final_gamma = nn.Parameter(torch.ones(embed_dim))
        self.final_beta = nn.Parameter(torch.zeros(embed_dim))

        # Vocabulary projection.
        self.vocab_weights = nn.Parameter(
            torch.empty(embed_dim, vocab_size)
        )

        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))

        nn.init.normal_(self.token_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.vocab_weights, mean=0.0, std=0.02)

    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")

        batch_size, seq_len = token_ids.shape

        if seq_len <= 0 or seq_len > self.max_seq_len:
            raise ValueError("Invalid sequence length")

        if torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
            raise ValueError("Token ID outside vocabulary")

        # Token embeddings plus learned positional embeddings.
        x = self.token_embeddings[token_ids]

        x = x + self.position_embeddings[:seq_len].unsqueeze(0)

        # Transformer blocks.
        for layer in self.layers:
            x = layer(x)

        # Final normalization.
        x = TransformerBlock.layer_norm(
            x,
            self.final_gamma,
            self.final_beta
        )

        # Vocabulary logits.
        return x @ self.vocab_weights + self.vocab_bias
