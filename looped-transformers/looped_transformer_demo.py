"""
looped_transformer_demo.py  --  math_behind / 01_looped_transformer

A tiny, dependency-light (NumPy + matplotlib) demo of the idea in:

    Saunshi, Dikkala, Li, Kumar, Reddi.
    "Reasoning with Latent Thoughts: On the Power of Looped Transformers."
    ICLR 2025.  arXiv:2502.17416

Notation from the paper:  (k (x) L) = a k-layer block, looped L times.
    iso-param baseline : (k (x) 1)    same #parameters, 1/L of the depth
    iso-FLOP baseline  : (kL (x) 1)   same depth/FLOPs, L times more parameters

Run:  python looped_transformer_demo.py
"""
import numpy as np

rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------
# 1. One transformer block, written out in NumPy
#    h <- h + Attn(LN(h));   h <- h + MLP(LN(h))        (pre-norm, causal)
# ----------------------------------------------------------------------------
def init_block(d, rng):
    """Create the parameters theta of one transformer layer."""
    s = 1.0 / np.sqrt(d)
    return {
        "Wq": rng.normal(0, s, (d, d)), "Wk": rng.normal(0, s, (d, d)),
        "Wv": rng.normal(0, s, (d, d)), "Wo": rng.normal(0, s, (d, d)),
        "W1": rng.normal(0, s, (d, 4 * d)), "b1": np.zeros(4 * d),
        "W2": rng.normal(0, s, (4 * d, d)), "b2": np.zeros(d),
        "ln1_g": np.ones(d), "ln1_b": np.zeros(d),
        "ln2_g": np.ones(d), "ln2_b": np.zeros(d),
    }


def layer_norm(x, g, b, eps=1e-5):
    """Normalize each token's vector to zero mean and unit variance, then scale and shift."""
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b


def gelu(x):
    """Apply the GELU activation (a smooth ReLU) to every element."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def attention(x, p, n_heads, trace=None):
    """Let each token mix information from earlier tokens (causal multi-head self-attention)."""
    n, d = x.shape
    dh = d // n_heads
    q, k, v = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
    split = lambda t: t.reshape(n, n_heads, dh).transpose(1, 0, 2)  # (heads, n, dh)
    qs, ks, vs = split(q), split(k), split(v)
    scores = qs @ ks.transpose(0, 2, 1) / np.sqrt(dh)               # (heads, n, n)
    if trace is not None:                                           # optional recording
        trace.update(q=q, k=k, v=v, scores=scores.copy())
    scores = scores + np.triu(np.full((n, n), -1e9), k=1)           # causal mask
    w = np.exp(scores - scores.max(-1, keepdims=True))
    w = w / w.sum(-1, keepdims=True)                                # softmax
    out = (w @ vs).transpose(1, 0, 2).reshape(n, d)
    return out @ p["Wo"]


def block(x, p, n_heads=4, trace=None):
    """Run one pre-norm transformer layer: attention then MLP, each with a residual connection."""
    if trace is not None:
        trace["input"] = x
    x = x + attention(layer_norm(x, p["ln1_g"], p["ln1_b"]), p, n_heads, trace)
    h = gelu(layer_norm(x, p["ln2_g"], p["ln2_b"]) @ p["W1"] + p["b1"])
    if trace is not None:
        trace["mlp"] = h
    return x + h @ p["W2"] + p["b2"]


# ----------------------------------------------------------------------------
# 2. f = a k-layer stack;  looped model = f applied L times
# ----------------------------------------------------------------------------
def f(x, layers):
    """Run a k-layer block once (k = len(layers)); this is the function that gets looped."""
    for p in layers:
        x = block(x, p)
    return x


def looped(x, layers, L):
    """Apply the same k-layer block L times, feeding each output back in as the next input."""
    for _ in range(L):
        x = f(x, layers)
    return x


def non_looped(x, layers):
    """Run a plain deep stack once, where every layer may have its own weights."""
    return f(x, layers)


def looped_trace(x, layers, L):
    """Run a (1 x L) model and record what each loop receives and computes."""
    assert len(layers) == 1, "tracing is written for k = 1: one block call per loop"
    traces = []
    for _ in range(L):
        t = {"weights": layers[0]}
        x = block(x, layers[0], trace=t)
        traces.append(t)
    return x, traces


def count_params(layers):
    """Count distinct parameters, so a weight array reused by several layers counts once."""
    seen, total = set(), 0
    for p in layers:
        for arr in p.values():
            if id(arr) not in seen:
                seen.add(id(arr))
                total += arr.size
    return total


def flops_per_layer(n, d):
    """Estimate the forward-pass FLOPs of one layer on n tokens (mult-add = 2 FLOPs, d_ff = 4d)."""
    # QKV + output projections: 8 n d^2 | QK^T and AV: 4 n^2 d | MLP: 16 n d^2
    return 24 * n * d**2 + 4 * n**2 * d


# ----------------------------------------------------------------------------
# 3. Toy demo of WHY looping helps (pure Python, no training)
# ----------------------------------------------------------------------------
def hop(seq, t):
    """Do one lookup step: find the latest earlier occurrence of token t and return the token after it."""
    for j in range(len(seq) - 2, -1, -1):
        if seq[j] == t:
            return seq[j + 1]
    return t  # not found: stay put


def main():
    """Run the four calculations, print the results, and save the figure."""
    d, n = 64, 32

    # ---- Calculation 1: params vs FLOPs for different (k x L) with kL = 12 ----
    print("=" * 72)
    print("1) PARAMETERS vs COMPUTE  (effective depth kL = 12, d=%d, n=%d tokens)" % (d, n))
    print("=" * 72)
    base_p = count_params([init_block(d, rng)])
    base_f = flops_per_layer(n, d)
    print(f"one layer: {base_p:,} params, {base_f/1e6:.1f} MFLOPs per forward pass\n")
    print(f"{'model':<12}{'params':>12}{'FLOPs':>14}{'params (x1 layer)':>20}{'FLOPs (x1 layer)':>20}")
    configs = [(12, 1), (6, 2), (4, 3), (3, 4), (2, 6), (1, 12), (1, 1)]
    rows = []
    for k, L in configs:
        layers = [init_block(d, rng) for _ in range(k)]   # k distinct layers
        params = count_params(layers)                       # looping adds none
        flops = k * L * flops_per_layer(n, d)               # every loop costs compute
        rows.append((k, L, params, flops))
        name = f"({k}x{L})"
        print(f"{name:<12}{params:>12,}{flops/1e6:>11.1f} M{params/base_p:>19.0f}x{flops/base_f:>19.0f}x")
    print("\n-> (1x12) has the SAME FLOPs as (12x1) but 1/12 of the parameters.")
    print("-> (1x12) has the SAME parameters as (1x1) but 12x the FLOPs.\n")

    # ---- Calculation 2: looped == deep model with tied weights -----------------
    print("=" * 72)
    print("2) LOOPING = A DEEP MODEL WHOSE LAYERS SHARE WEIGHTS")
    print("=" * 72)
    x = rng.normal(size=(n, d))
    theta = [init_block(d, rng)]                      # one layer, k = 1
    L = 4
    out_loop = looped(x, theta, L)                    # (1 x 4)
    out_tied = non_looped(x, theta * L)               # 4 layers, same dict reused
    untied = [init_block(d, rng) for _ in range(L)]   # (4 x 1), independent weights
    out_untied = non_looped(x, untied)
    print(f"(1x4) looped   : {count_params(theta):>8,} params")
    print(f"(4x1) tied     : {count_params(theta * L):>8,} params   max|looped - tied|   = "
          f"{np.abs(out_loop - out_tied).max():.1e}")
    print(f"(4x1) untied   : {count_params(untied):>8,} params   max|looped - untied| = "
          f"{np.abs(out_loop - out_untied).max():.2f}   (different function)\n")

    # ---- Calculation 3: what changes between loops, what does not --------------
    print("=" * 72)
    print("3) WHAT CHANGES BETWEEN LOOPS?  (loop 1 vs loop 2 of the (1x4) model)")
    print("=" * 72)
    _, traces = looped_trace(x, theta, L)
    t1, t2 = traces[0], traces[1]
    delta = lambda key: np.abs(t1[key] - t2[key]).max()
    d_input = delta("input")
    d_qkv = max(delta("q"), delta("k"), delta("v"))
    d_scores = delta("scores")
    d_mlp = delta("mlp")
    same_weights = all(t1["weights"][name] is t2["weights"][name] for name in t1["weights"])
    params_1, params_2 = count_params([t1["weights"]]), count_params([t2["weights"]])
    # The table below is only printed because these checks hold:
    assert d_input > 0 and d_qkv > 0 and d_scores > 0 and d_mlp > 0   # new values every loop
    assert same_weights and params_1 == params_2                      # same weights every loop
    print(f"{'component':<24}{'between iterations':<22}measured")
    print(f"{'input representation':<24}{'changes':<22}max|loop2 - loop1| = {d_input:.2f}")
    print(f"{'Q, K, V':<24}{'recomputed':<22}max|loop2 - loop1| = {d_qkv:.2f}")
    print(f"{'attention scores':<24}{'recomputed':<22}max|loop2 - loop1| = {d_scores:.2f}")
    print(f"{'MLP activations':<24}{'recomputed':<22}max|loop2 - loop1| = {d_mlp:.2f}")
    print(f"{'transformer weights':<24}{'unchanged':<22}same arrays in memory: {same_weights}")
    print(f"{'number of parameters':<24}{'unchanged':<22}{params_1:,} -> {params_2:,}")
    print("-> the weights are shared, but the INPUT is new each loop, so everything computed from it is new.\n")

    # ---- Calculation 4: why more loops = more 'reasoning steps' ----------------
    print("=" * 72)
    print("4) WHY LOOPS HELP: a tiny fixed step, repeated  (p-hop style lookup)")
    print("=" * 72)
    alphabet = list("abcd")
    seq_rng = np.random.default_rng(24)                  # fixed seed -> a nicely varied chain
    seq = [str(c) for c in seq_rng.choice(alphabet, size=16)]
    print("sequence:", " ".join(seq))
    t = seq[-1]
    print(f"start at the last token '{t}'. Each loop = ONE application of the SAME small step:")
    for loop in range(1, 6):
        nxt = hop(seq, t)
        print(f"  loop {loop}: '{t}' --(find earlier '{t}', read next token)--> '{nxt}'")
        t = nxt
    print("A p-hop question needs p such steps; the step itself never gets bigger.\n")

    # Loops can also COMPOUND: compose the lookup table with itself each loop.
    succ = {a: hop(seq, a) for a in alphabet}           # 1-hop table
    table, hops = dict(succ), 1
    hops_by_loop = []                                   # for the figure
    print("Doubling (an illustration of how few loops can cover many hops):")
    for loop in range(1, 6):
        table = {a: table[table[a]] for a in alphabet}  # g <- g o g   (same op every loop)
        hops *= 2
        naive = {a: a for a in alphabet}
        for _ in range(hops):
            naive = {a: succ[naive[a]] for a in alphabet}
        assert table == naive                           # matches `hops` single steps
        hops_by_loop.append(hops)
        print(f"  after {loop} loop(s): covers {hops:>2} hops  (verified against {hops} single steps)")
    print()

    make_figure(rows, hops_by_loop)


def make_figure(rows, hops_by_loop):
    """Plot parameter/FLOP cost per (k x L) and hops covered per loop, then save the PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    # Panel A: params vs FLOPs for kL = 12 (computed in calculation 1)
    cfg = [r for r in rows if r[0] * r[1] == 12]
    labels = [f"({k}x{L})" for k, L, _, _ in cfg]
    base_p, base_f = rows[-1][2], rows[-1][3]          # the (1x1) row
    ax1.bar([i - 0.2 for i in range(len(cfg))], [r[2] / base_p for r in cfg], 0.4, label="parameters")
    ax1.bar([i + 0.2 for i in range(len(cfg))], [r[3] / base_f for r in cfg], 0.4, label="FLOPs")
    ax1.set_xticks(range(len(cfg)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("multiples of a single layer")
    ax1.set_title("Same depth (12), different parameter cost\n(computed by this script)")
    ax1.set_ylim(0, 14.5)
    ax1.legend(ncol=2, loc="upper center")

    # Panel B: hops covered after L loops (computed in calculation 4)
    loops = list(range(1, len(hops_by_loop) + 1))
    ax2.plot(loops, loops, marker="o", label="one hop per loop")
    ax2.plot(loops, hops_by_loop, marker="o", label="doubling: g <- g o g")
    for x, y in zip(loops, hops_by_loop):
        ax2.annotate(str(y), (x, y), textcoords="offset points", xytext=(-4, 6), fontsize=8)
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
