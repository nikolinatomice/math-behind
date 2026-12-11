"""
looped_transformer_demo.py -- math_behind / 01_looped_transformer

A small PyTorch demo of the idea in:

    Saunshi, Dikkala, Li, Kumar, Reddi.
    "Reasoning with Latent Thoughts: On the Power of Looped Transformers."
    ICLR 2025. arXiv:2502.17416

Notation: (k x L) = a k-layer block, looped L times.
    iso-parameter baseline: (k x 1)    same parameters, less depth
    iso-FLOP baseline:      (kL x 1)   same depth/FLOPs, more parameters

This is an educational forward-pass demo, not a trained model or a
reproduction of the paper's experiments.

Run:
    python looped_transformer_demo.py
"""

import numpy as np
import torch
import torch.nn as nn


torch.manual_seed(0)
np_rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------
# 1. One pre-norm Transformer block in PyTorch
#    x <- x + Attention(LN(x))
#    x <- x + MLP(LN(x))
#
# LayerNorm, Linear, and GELU use PyTorch modules.
# Attention is written explicitly so Q, K, V and the attention calculation
# remain visible in the tutorial.
# ----------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Pre-LayerNorm before attention
        self.ln1 = nn.LayerNorm(d_model)

        # Separate learned projections for queries, keys, and values
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

        # Pre-LayerNorm before the MLP
        self.ln2 = nn.LayerNorm(d_model)

        # Position-wise feed-forward network: d -> 4d -> d
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

        self.reset_demo_parameters()

    def reset_demo_parameters(self):
        """Use the same simple normal initialization as the original NumPy demo."""
        std = 1.0 / np.sqrt(self.d_model)

        with torch.no_grad():
            for layer in (self.Wq, self.Wk, self.Wv, self.Wo):
                layer.weight.normal_(mean=0.0, std=std)

            for layer in (self.mlp[0], self.mlp[2]):
                layer.weight.normal_(mean=0.0, std=std)
                layer.bias.zero_()

            # nn.LayerNorm already initializes weight=1 and bias=0.

    def attention(self, x, trace=None):
        """Causal multi-head self-attention, with Q/K/V shown explicitly."""
        n_tokens, d_model = x.shape

        # Q, K, V: each token gets three different learned projections.
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        # Split feature dimension into heads: (tokens, heads, head_dim)
        # then move heads first: (heads, tokens, head_dim).
        def split_heads(t):
            return t.reshape(n_tokens, self.n_heads, self.head_dim).transpose(0, 1)

        q_heads = split_heads(q)
        k_heads = split_heads(k)
        v_heads = split_heads(v)

        # Similarity of each query with every key.
        scores = q_heads @ k_heads.transpose(-2, -1)
        scores = scores / np.sqrt(self.head_dim)
        raw_scores = scores

        # Causal mask: token i cannot attend to future token positions > i.
        causal_mask = torch.triu(
            torch.ones(n_tokens, n_tokens, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # Normalize scores into attention weights, then mix the values.
        attention_weights = torch.softmax(scores, dim=-1)
        attended = attention_weights @ v_heads

        # Merge heads and apply the output projection.
        attended = attended.transpose(0, 1).contiguous().reshape(n_tokens, d_model)
        output = self.Wo(attended)

        if trace is not None:
            trace["q"] = q.detach().clone()
            trace["k"] = k.detach().clone()
            trace["v"] = v.detach().clone()
            # Save unmasked scores so loop-to-loop comparisons do not subtract -inf.
            trace["scores"] = raw_scores.detach().clone()
            trace["attention_weights"] = attention_weights.detach().clone()

        return output

    def forward(self, x, trace=None):
        """One pre-norm Transformer layer with two residual connections."""
        if trace is not None:
            trace["input"] = x.detach().clone()

        # Sublayer 1: normalize -> attention -> residual addition
        x = x + self.attention(self.ln1(x), trace=trace)

        # Sublayer 2: normalize -> MLP -> residual addition
        mlp_input = self.ln2(x)
        mlp_hidden = self.mlp[1](self.mlp[0](mlp_input))

        if trace is not None:
            trace["mlp"] = mlp_hidden.detach().clone()

        mlp_output = self.mlp[2](mlp_hidden)
        return x + mlp_output


def init_block(d, n_heads=4):
    """Create one Transformer block (one set of shared parameters)."""
    return TransformerBlock(d_model=d, n_heads=n_heads)


# ----------------------------------------------------------------------------
# 2. f = a k-layer stack; looped model = f applied L times
# ----------------------------------------------------------------------------
def f(x, layers):
    """Run a k-layer block once (k = len(layers)); this is the function looped."""
    for layer in layers:
        x = layer(x)
    return x


def looped(x, layers, L):
    """Apply the same k-layer block L times, feeding each output into the next."""
    for _ in range(L):
        x = f(x, layers)
    return x


def non_looped(x, layers):
    """Run a stack once; layers may either share or have independent weights."""
    return f(x, layers)


def looped_trace(x, layers, L):
    """Run a (1 x L) model and record what each loop receives and computes."""
    assert len(layers) == 1, "tracing is written for k = 1: one block per loop"
    traces = []

    for _ in range(L):
        trace = {}
        x = layers[0](x, trace=trace)
        traces.append(trace)

    return x, traces


def count_params(layers):
    """Count distinct parameters; a reused module's parameters count only once."""
    seen = set()
    total = 0

    for layer in layers:
        for parameter in layer.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                total += parameter.numel()

    return total


def flops_per_layer(n, d):
    """Estimate forward FLOPs (multiply-add = 2 FLOPs, MLP hidden width = 4d)."""
    # QKV + output projections: 8 n d^2
    # QK^T and AV:             4 n^2 d
    # MLP:                    16 n d^2
    return 24 * n * d**2 + 4 * n**2 * d


# ----------------------------------------------------------------------------
# 3. Toy illustration of repeated computation (not a neural network)
# ----------------------------------------------------------------------------
def hop(seq, token):
    """Find the latest earlier occurrence of token and return the following token."""
    for j in range(len(seq) - 2, -1, -1):
        if seq[j] == token:
            return seq[j + 1]
    return token  # not found: stay put


def main():
    """Run the four calculations, print results, and save the figure."""
    d, n = 64, 32
    n_heads = 4

    print("=" * 72)
    print(f"1) PARAMETERS vs COMPUTE (effective depth kL = 12, d={d}, n={n})")
    print("=" * 72)

    base_layer = init_block(d, n_heads)
    base_params = count_params([base_layer])
    base_flops = flops_per_layer(n, d)

    print(f"one layer: {base_params:,} params, {base_flops / 1e6:.1f} MFLOPs\n")
    print(
        f"{'model':<12}{'params':>12}{'FLOPs':>14}"
        f"{'params (x1 layer)':>20}{'FLOPs (x1 layer)':>20}"
    )

    configs = [(12, 1), (6, 2), (4, 3), (3, 4), (2, 6), (1, 12), (1, 1)]
    rows = []

    for k, L in configs:
        layers = [init_block(d, n_heads) for _ in range(k)]
        params = count_params(layers)
        flops = k * L * flops_per_layer(n, d)
        rows.append((k, L, params, flops))

        print(
            f"({k}x{L})".ljust(12)
            + f"{params:>12,}{flops / 1e6:>11.1f} M"
            + f"{params / base_params:>19.0f}x"
            + f"{flops / base_flops:>19.0f}x"
        )

    print("\n-> (1x12) has the SAME FLOPs as (12x1) but 1/12 of the parameters.")
    print("-> (1x12) has the SAME parameters as (1x1) but 12x the FLOPs.\n")

    # ---- Calculation 2: looping == a deep model with tied weights ----------
    print("=" * 72)
    print("2) LOOPING = A DEEP MODEL WHOSE LAYERS SHARE WEIGHTS")
    print("=" * 72)

    x = torch.randn(n, d)
    theta = [init_block(d, n_heads)]  # one layer, k = 1
    L = 4

    with torch.no_grad():
        out_loop = looped(x.clone(), theta, L)

        # Repeating the same module object reuses exactly the same parameters.
        tied_layers = theta * L
        out_tied = non_looped(x.clone(), tied_layers)

        untied = [init_block(d, n_heads) for _ in range(L)]
        out_untied = non_looped(x.clone(), untied)

    print(f"(1x4) looped   : {count_params(theta):>8,} params")
    print(
        f"(4x1) tied     : {count_params(tied_layers):>8,} params"
        f"   max|looped - tied| = {(out_loop - out_tied).abs().max().item():.1e}"
    )
    print(
        f"(4x1) untied   : {count_params(untied):>8,} params"
        f"   max|looped - untied| = {(out_loop - out_untied).abs().max().item():.2f}"
        "   (different function)\n"
    )

    # ---- Calculation 3: what changes between loops? ------------------------
    print("=" * 72)
    print("3) WHAT CHANGES BETWEEN LOOPS? (loop 1 vs loop 2 of the (1x4) model)")
    print("=" * 72)

    with torch.no_grad():
        _, traces = looped_trace(x.clone(), theta, L)

    t1, t2 = traces[0], traces[1]

    def delta(key):
        return (t1[key] - t2[key]).abs().max().item()

    d_input = delta("input")
    d_qkv = max(delta("q"), delta("k"), delta("v"))
    d_scores = delta("scores")
    d_mlp = delta("mlp")

    # The same module object (and therefore same parameter objects) is reused.
    same_weights = all(
        p1 is p2
        for p1, p2 in zip(theta[0].parameters(), tied_layers[1].parameters())
    )
    params_1 = count_params(theta)
    params_2 = count_params(tied_layers)

    assert d_input > 0 and d_qkv > 0 and d_scores > 0 and d_mlp > 0
    assert same_weights and params_1 == params_2

    print(f"{'component':<24}{'between iterations':<22}measured")
    print(f"{'input representation':<24}{'changes':<22}max|loop2 - loop1| = {d_input:.2f}")
    print(f"{'Q, K, V':<24}{'recomputed':<22}max|loop2 - loop1| = {d_qkv:.2f}")
    print(f"{'attention scores':<24}{'recomputed':<22}max|loop2 - loop1| = {d_scores:.2f}")
    print(f"{'MLP activations':<24}{'recomputed':<22}max|loop2 - loop1| = {d_mlp:.2f}")
    print(f"{'transformer weights':<24}{'unchanged':<22}same module reused: {same_weights}")
    print(f"{'number of parameters':<24}{'unchanged':<22}{params_1:,} -> {params_2:,}")
    print("-> weights are shared, but the input is new each loop, so computed values change.\n")

    # ---- Calculation 4: a toy repeated lookup step --------------------------
    print("=" * 72)
    print("4) WHY LOOPS HELP: a tiny fixed step, repeated (p-hop style lookup)")
    print("=" * 72)

    alphabet = list("abcd")
    seq_rng = np.random.default_rng(24)
    seq = [str(c) for c in seq_rng.choice(alphabet, size=16)]
    print("sequence:", " ".join(seq))

    token = seq[-1]
    print(f"start at the last token '{token}'. Each loop = ONE application of the SAME small step:")
    for loop_index in range(1, 6):
        next_token = hop(seq, token)
        print(
            f"  loop {loop_index}: '{token}' --(find earlier '{token}', read next token)--> "
            f"'{next_token}'"
        )
        token = next_token

    print("A p-hop question needs p such steps; the step itself never gets bigger.\n")

    # Repeatedly compose the lookup function with itself.
    successor = {a: hop(seq, a) for a in alphabet}
    table, hops = dict(successor), 1
    hops_by_loop = []

    print("Doubling (an illustration of how few loops can cover many hops):")
    for loop_index in range(1, 6):
        table = {a: table[table[a]] for a in alphabet}
        hops *= 2

        naive = {a: a for a in alphabet}
        for _ in range(hops):
            naive = {a: successor[naive[a]] for a in alphabet}

        assert table == naive
        hops_by_loop.append(hops)
        print(
            f"  after {loop_index} loop(s): covers {hops:>2} hops"
            f" (verified against {hops} single steps)"
        )

    print()
    make_figure(rows, hops_by_loop)


def make_figure(rows, hops_by_loop):
    """Plot parameter/FLOP cost and the toy number of hops covered per loop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    # Panel A: parameters vs FLOPs for kL = 12.
    configs = [row for row in rows if row[0] * row[1] == 12]
    labels = [f"({k}x{L})" for k, L, _, _ in configs]
    base_params, base_flops = rows[-1][2], rows[-1][3]

    ax1.bar(
        [i - 0.2 for i in range(len(configs))],
        [row[2] / base_params for row in configs],
        0.4,
        label="parameters",
    )
    ax1.bar(
        [i + 0.2 for i in range(len(configs))],
        [row[3] / base_flops for row in configs],
        0.4,
        label="FLOPs",
    )
    ax1.set_xticks(range(len(configs)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("multiples of a single layer")
    ax1.set_title("Same depth (12), different parameter cost\n(computed by this script)")
    ax1.set_ylim(0, 14.5)
    ax1.legend(ncol=2, loc="upper center")

    # Panel B: hops covered after L loops.
    loops = list(range(1, len(hops_by_loop) + 1))
    ax2.plot(loops, loops, marker="o", label="one hop per loop")
    ax2.plot(loops, hops_by_loop, marker="o", label="doubling: g <- g o g")

    for x_value, y_value in zip(loops, hops_by_loop):
        ax2.annotate(
            str(y_value),
            (x_value, y_value),
            textcoords="offset points",
            xytext=(-4, 6),
            fontsize=8,
        )

    ax2.set_ylim(0, max(hops_by_loop) * 1.15)
    ax2.set_xticks(loops)
    ax2.set_xlabel("number of loops")
    ax2.set_ylabel("hops covered")
    ax2.set_title("Repeating a small step can compound\n(toy demo, computed by this script)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig("looped_transformer_overview.png", dpi=150)
    print("saved figure -> looped_transformer_overview.png")


if __name__ == "__main__":
    main()
