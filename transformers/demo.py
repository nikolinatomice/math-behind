import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Model configuration
V = 5       # vocabulary size
d = 16      # embedding dimension
N = 2       # number of blocks
T = 6       # sequence length


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.d = d

    def forward(self, x):
        _, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        scores = q @ k.transpose(-2, -1) / self.d**0.5

        # Hide future tokens
        mask = torch.triu(
            torch.ones(T, T, device=x.device), diagonal=1
        ).bool()
        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        return self.proj(weights @ v)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, V, d, N, T):
        super().__init__()
        self.token_emb = nn.Embedding(V, d)
        self.pos_emb = nn.Embedding(T, d)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(N)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, ids):
        _, T = ids.shape
        positions = torch.arange(T, device=ids.device)

        x = self.token_emb(ids) + self.pos_emb(positions)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x)


# --------------------------------------------------
# Part 1: The architecture
# --------------------------------------------------

model = Transformer(V, d, N, T)
print("=== Part 1: Architecture ===")
print(model)

print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")


# --------------------------------------------------
# Part 2: From tokens to logits
# --------------------------------------------------

print("\n=== Part 2: Shapes ===")

vocab = ["the", "cat", "sat", "on", "mat"]
ids = torch.tensor([[0, 1, 2, 3, 0, 4]])

with torch.no_grad():
    print("Input: the cat sat on the mat\n")
    print(f"{'Token IDs':<22} {tuple(ids.shape)}")

    x = model.token_emb(ids)
    print(f"{'Token embeddings':<22} {tuple(x.shape)}")

    x = x + model.pos_emb(torch.arange(T))
    print(f"{'+ Position':<22} {tuple(x.shape)}")

    for i, block in enumerate(model.blocks):
        x = block(x)
        print(f"{'Block ' + str(i + 1):<22} {tuple(x.shape)}")

    x = model.norm(x)
    print(f"{'LayerNorm':<22} {tuple(x.shape)}")

    logits = model.head(x)
    print(f"{'Linear head':<22} {tuple(logits.shape)}")

    probs = F.softmax(logits, dim=-1)
    print(f"{'Probabilities':<22} {tuple(probs.shape)}")


# --------------------------------------------------
# Part 3: Next-token prediction
# --------------------------------------------------

print("\n=== Part 3: Next-token prediction ===")

print("Input:  the cat sat on the")
print("Target: cat sat on the mat")

# The last position predicts the next token
print("\nPrediction after 'the cat sat on the':")

for word, prob in zip(vocab, probs[0, -1]):
    print(f"  {word:<5} {prob.item():.3f}")