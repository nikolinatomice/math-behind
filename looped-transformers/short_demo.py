
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Transformer block
# ---------------------------------------------------------

class AttentionMatmuls(nn.Module):
    """Multi-head attention matrix multiplications."""

    def forward(self, q, k, v):
        # q, k, v: (batch, heads, seq_len, head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1))
        weights = torch.softmax(
            scores / (q.shape[-1] ** 0.5), dim=-1
        )
        return torch.matmul(weights, v)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attention = AttentionMatmuls()
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        batch, seq_len, _ = x.shape

        # Attention
        normalized = self.norm1(x)

        qkv = self.qkv(normalized)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(t):
            return t.view(
                batch, seq_len, self.n_heads, self.head_dim
            ).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        attended = self.attention(q, k, v)

        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch, seq_len, self.d_model)

        x = x + self.proj(attended)

        # MLP
        x = x + self.mlp(self.norm2(x))

        return x


# ---------------------------------------------------------
# Three architectures
# ---------------------------------------------------------

class SmallTransformer(nn.Module):
    """k unique blocks, executed once."""

    def __init__(self, k, d_model, n_heads):
        super().__init__()

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(k)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class LoopedTransformer(nn.Module):
    """k unique blocks, reused L times."""

    def __init__(self, k, L, d_model, n_heads):
        super().__init__()

        self.L = L

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(k)
        ])

    def forward(self, x):
        for _ in range(self.L):
            for block in self.blocks:
                x = block(x)
        return x


class LargeTransformer(nn.Module):
    """k * L independent blocks."""

    def __init__(self, k, L, d_model, n_heads):
        super().__init__()

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(k * L)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


# ---------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------

def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ---------------------------------------------------------
# FLOPs counting
# ---------------------------------------------------------

def count_forward_flops(model, x):
    """
    Estimate dominant forward FLOPs.

    Counts:
      - Linear layers: 2 * input_elements * output_features
      - Attention matrix multiplications:
        4 * batch * heads * seq_len^2 * head_dim

    Excludes:
      - LayerNorm
      - Softmax
      - GELU
      - Residual additions
      - Other elementwise operations

    Hooks are called every time a module executes.
    Therefore, shared blocks in the looped model are
    counted repeatedly.
    """

    total_flops = 0
    handles = []

    def linear_hook(module, inputs, output):
        nonlocal total_flops

        input_tensor = inputs[0]

        total_flops += (
            2 * input_tensor.numel() * module.out_features
        )

    def attention_hook(module, inputs, output):
        nonlocal total_flops

        q, k, v = inputs

        batch, heads, seq_len, head_dim = q.shape

        # QK^T and attention_weights @ V
        total_flops += (
            4 * batch * heads * seq_len * seq_len * head_dim
        )

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(
                module.register_forward_hook(linear_hook)
            )

        elif isinstance(module, AttentionMatmuls):
            handles.append(
                module.register_forward_hook(attention_hook)
            )

    model.eval()

    with torch.no_grad():
        model(x)

    for handle in handles:
        handle.remove()

    return total_flops


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    # Model configuration
    d_model = 64
    n_heads = 4

    k = 2       # Number of unique blocks
    L = 4       # Number of loops

    batch_size = 1
    seq_len = 128

    torch.manual_seed(42)

    # Same input dimensions for all models
    x = torch.randn(batch_size, seq_len, d_model)

    # Instantiate models
    small = SmallTransformer(k, d_model, n_heads)
    looped = LoopedTransformer(k, L, d_model, n_heads)
    large = LargeTransformer(k, L, d_model, n_heads)

    models = {
        "Small": small,
        "Looped": looped,
        "Large": large
    }

    # Measure parameters and FLOPs
    results = {}

    for name, model in models.items():
        params = count_parameters(model)
        flops = count_forward_flops(model, x)

        results[name] = {
            "parameters": params,
            "flops": flops
        }

        print(
            f"{name:8s} | "
            f"Parameters: {params:>10,} | "
            f"FLOPs: {flops:>15,}"
        )

    # -----------------------------------------------------
    # Plot
    # -----------------------------------------------------

    names = list(results.keys())

    params = [
        results[name]["parameters"] / 1e6
        for name in names
    ]

    flops = [
        results[name]["flops"] / 1e9
        for name in names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Parameter comparison
    bars = axes[0].bar(names, params)
    axes[0].set_title("Trainable Parameters")
    axes[0].set_ylabel("Parameters (millions)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)

    for bar, value in zip(bars, params):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}M",
            ha="center",
            va="bottom"
        )

    # FLOPs comparison
    bars = axes[1].bar(names, flops)
    axes[1].set_title("Forward-Pass Computation")
    axes[1].set_ylabel("FLOPs (billions)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    for bar, value in zip(bars, flops):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}G",
            ha="center",
            va="bottom"
        )

    fig.suptitle(
        f"Small vs. Looped vs. Large Transformer "
        f"(k={k}, L={L})"
    )

    plt.tight_layout()
    plt.savefig("transformer_comparison.png", dpi=200)
    # plt.show()


if __name__ == "__main__":
    main()
