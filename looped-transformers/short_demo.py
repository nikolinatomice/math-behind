"""Create Figure A for the looped-Transformer tutorial.

The figure compares parameter count and estimated forward-pass FLOPs for
architectures with the same effective depth: k * L = 12.

Notation:
    k = number of distinct Transformer blocks in the stack
    L = number of times that stack is repeated

The chart is an analytical comparison; it does not train or run a model.
"""

import matplotlib
matplotlib.use("Agg")  # Allow saving the figure without opening a window.
import matplotlib.pyplot as plt
from pathlib import Path


# ----------------------------------------------------------------------------
# 1. Define the reference Transformer block and its computational cost
# ----------------------------------------------------------------------------
def parameters_per_block(d_model):
    """Count parameters in the pre-norm block used in the tutorial.

    Attention projections (Q, K, V, output): 4 * d_model^2
    MLP (d -> 4d -> d, including biases):     8 * d_model^2 + 5d
    Two LayerNorms (scale and bias):           4d
    Total:                                    12d^2 + 9d
    """
    return 12 * d_model**2 + 9 * d_model


def flops_per_block(n_tokens, d_model):
    """Estimate forward FLOPs; one multiply-add is counted as 2 FLOPs."""
    # Linear projections and MLP: 24 * n * d^2
    # Attention score and value products: 4 * n^2 * d
    return 24 * n_tokens * d_model**2 + 4 * n_tokens**2 * d_model


# ----------------------------------------------------------------------------
# 2. Compare architectures with the same effective depth
# ----------------------------------------------------------------------------
def main():
    # Keep these dimensions small and explicit: they set the scale of the demo,
    # but the relative comparison is driven by k and L.
    d_model = 64
    n_tokens = 32
    target_depth = 12

    # One block is the reference unit for both bars in the figure.
    one_block_params = parameters_per_block(d_model)
    one_block_flops = flops_per_block(n_tokens, d_model)

    # Each pair (k, L) has the same total number of block applications:
    # k distinct blocks, with the complete stack repeated L times.
    # Therefore every configuration has effective depth k * L = 12.
    configurations = [
        (12, 1),  # 12 different blocks, used once each
        (6, 2),   # 6 different blocks, stack repeated twice
        (4, 3),   # 4 different blocks, stack repeated three times
        (3, 4),   # 3 different blocks, stack repeated four times
        (2, 6),   # 2 different blocks, stack repeated six times
        (1, 12),  # 1 block, reused twelve times (fully looped)
    ]

    labels = []
    parameter_multiples = []
    flop_multiples = []

    # Calculate the cost of each architecture relative to one Transformer block.
    for k, L in configurations:
        assert k * L == target_depth

        # Only k distinct blocks need to be stored: repeated loops share weights.
        total_params = k * one_block_params

        # The model performs k block computations on each of L repetitions.
        total_flops = k * L * one_block_flops

        labels.append(f"({k} x {L})")
        parameter_multiples.append(total_params / one_block_params)
        flop_multiples.append(total_flops / one_block_flops)

    # ----------------------------------------------------------------------------
    # 3. Plot parameter count and compute side by side
    # ----------------------------------------------------------------------------
    positions = list(range(len(configurations)))
    bar_width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.8))

    # The two bars show how many single-block units each architecture requires.
    ax.bar(
        [p - bar_width / 2 for p in positions],
        parameter_multiples,
        width=bar_width,
        label="Unique parameters",
    )
    ax.bar(
        [p + bar_width / 2 for p in positions],
        flop_multiples,
        width=bar_width,
        label="Forward FLOPs",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Architecture (k distinct blocks x L repetitions)")
    ax.set_ylabel("Multiples of a single Transformer block")
    ax.set_title("Same effective depth (k x L = 12), different parameter cost")
    ax.set_ylim(0, target_depth + 2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    output_path = Path(__file__).resolve().parent / "looped_transformer_figure_a.png"
    fig.savefig(output_path, dpi=180)
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
