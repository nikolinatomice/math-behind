# Looped Transformer: the simple version

> **Paper:** Saunshi, Dikkala, Li, Kumar, Reddi. *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)

It has been widely observed that the deeper the AI model, the more powerful its performance is (overall). Now, imagine that, instead of stacking many *different* layers, we take a small subset of them and feed its output back into *itself* several times. Same (fewer) weights, but effectively more depth.

---

## 1. What is it?

Simply, if there is a regular transformer model with 12 layers, we can imagine it as a model with 12 sets of weights. A looped transformer, on the other hand, has **one** set of weights and runs it 12 times.

Notation is the following: **(k ⊗ L)** for *a k-layer block, looped L times*. If $f$ is the k-layer block:

$$
f^{(L)}(x) \;=\; \underbrace{f \circ f \circ \cdots \circ f}_{L \text{ times}}(x)
$$

That is exactly a $kL$-layer transformer whose layers are forced to share weights. The embedding and output head sit outside the loop, as in any language model.

So a looped model has the *compute* (depth) of a $kL$-layer model but only the *parameters* of a $k$-layer one.

## 2. How it works (visualized)

What you build: one block, with a feedback arrow.

```mermaid
flowchart LR
    x(["input tokens"]) --> E["embedding"] --> B["Block θ (k layers)"]
    B --> C{"looped L times yet?"}
    C -- "no: feed output back in" --> B
    C -- "yes" --> H["output head"] --> y(["prediction"])
```

What it computes (here L = 4): the same θ in every box.

```mermaid
flowchart LR
    x(["input"]) --> b1["Block θ"] --> b2["Block θ"] --> b3["Block θ"] --> b4["Block θ"] --> y(["output"])
```

*Both panels are computed by `looped_transformer_demo.py`.*

## 3. What changes between loops?

If the weights never change, what is the model doing on each loop? The input is different every time, and everything computed from it is recomputed.

| Component | Between iterations |
|---|---|
| Input representation | Changes |
| Q, K, V | Recomputed |
| Attention scores | Recomputed |
| MLP activations | Recomputed |
| Transformer weights | Unchanged |
| Number of parameters | Unchanged |

Loop 1 reads the embedded tokens. Loop 2 reads what loop 1 produced, so it computes new Q, K, V, attention scores and MLP activations with the *same* weights. 

## 4. Why does it work?

**Idea 1: Some problems require more steps, not more unique weights.** Think about following a chain of pointers: A points to B, B points to C, and C points to D. At every step, you perform the same operation: look up where the current pointer leads. You don't need a completely different operation for every link; you just need to repeat the same one. A looped Transformer does something similar: it reuses the same weights to process the representation again and again, allowing the model to perform more computational steps without adding more parameters.

**Idea 2: Each step can build on the previous one.** Repeating an operation doesn't just mean doing the same amount of work over and over. The result of one step becomes the input to the next, so the computation can build on itself. For example, imagine an operation that follows two links at once. Applying it repeatedly can cover 2, 4, 8, 16, and then 32 links. This is the *doubling trick*. It illustrates how repeated operations can compound, although it doesn't mean a trained Transformer will automatically learn this strategy.

**Idea 3: each loop is a "latent thought".** In chain-of-thought (CoT) a model writes a thought token, reads it back, and thinks again. A loop is similar: the hidden state goes back in and gets refined, but the intermediate "thoughts" stay in hidden states instead of being written out as text.


## 5. Short demo
The demo builds three actual PyTorch Transformer architectures: a small model with k blocks, a looped model that reuses those same k blocks L times, and a large model with k × L independent blocks. It counts each model’s trainable parameters and estimates its forward-pass FLOPs from the dominant matrix multiplications. Finally, it plots both metrics to illustrate the trade-off between parameter efficiency and computational cost.

## Cite

```bibtex
@inproceedings{saunshi2025reasoning,
  title     = {Reasoning with Latent Thoughts: On the Power of Looped Transformers},
  author    = {Saunshi, Nikunj and Dikkala, Nishanth and Li, Zhiyuan and Kumar, Sanjiv and Reddi, Sashank J.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2502.17416},
  archivePrefix = {arXiv}
}
```
