import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        #embed_dim is the number of numbers representing each token.
        #num_heads is the number of attentions score calculating heads 
        # Each head has different learned weights, so the same tokens are processed differently. those are the Wk Wy and Wv of each head 
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        #nn.LayerNorm(embed_dim) creates a component that, when you pass numbers through it, normalizes them using their mean and standard deviation (technically, PyTorch uses variance with a small stabilizing constant).
        #ln1 normalizes the input before attention.
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        #ln2 normalizes the data before the feed-forward network.
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        n = x.size(1)
        #Gets the number of tokens in each sequence.
        # True above the diagonal = "not allowed to look here" (future tokens)

        mask = torch.triu(
            torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1
        )
        #It creates a mask that prevents each token from looking at future tokens during attention, so GPT can learn to predict the next token without cheating.
        h = self.ln1(x)
        attended, _ = self.attention(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attended                      # residual 1
        x = x + self.feed_forward(self.ln2(x))  # residual 2
        return x


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size=50257,
        context_length=256,
        embed_dim=384,
        num_heads=6,
        num_layers=6,
    ):
        super().__init__()
        self.context_length = context_length

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_length, embed_dim)
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        #This layer takes each 384-number vector coming out of the Transformer blocks and multiplies it by learned weights to produce 50,257 scores.

        self.apply(self._init_weights)
        #Go through the model's layers and initialize their weights with small random numbers.
        # Weight sharing: the output layer reuses the token embedding table.
        self.lm_head.weight = self.token_embedding.weight
        #Make the LM head reuse the token embedding's weight matrix instead of having a separate one.

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids):
        _, seq_len = token_ids.shape
        if seq_len > self.context_length:
            raise ValueError("Input exceeds the model's context length.")
        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.blocks(x)
        x = self.final_norm(x)
        return self.lm_head(x)


if __name__ == "__main__":
    model = TinyGPT()
    model.eval()
    #model.eval() switches the model into evaluation mode
    n_params = sum(p.numel() for p in model.parameters())
    #this line counts the total number of parameters in your model.

    x = torch.randint(0, 50257, (2, 256))
    logits = model(x)

    assert logits.shape == (2, 256, 50257), logits.shape
    #The missing piece is that the model predicts a next token for every position in the input sequence, not just one token for the entire input.
    assert n_params == 30_044_544, n_params
    assert model.lm_head.weight is model.token_embedding.weight
    #The assertion checks whether both layers use the exact same weight matrix

    # Causal check: changing the LAST token must not change any earlier position's logits.
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % 50257
    assert torch.allclose(logits[:, :-1], model(x2)[:, :-1], atol=1e-5)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(logits.shape))
    print("Parameters:", f"{n_params:,}")
    print("All model checks passed.")