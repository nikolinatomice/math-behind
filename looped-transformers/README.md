# Looped Transformer: the simple version

> **Paper:** Saunshi, Dikkala, Li, Kumar, Reddi. *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)

It has been widely observed that the deeper the AI model, the more powerful its performance is (overall). Now, imagine that, instead of stacking many *different* layers, we take a small subset of them and feed its output back into *itself* several times. Same (fewer) weights, but effectively more depth.

---

## 1. What is it?

Simply, if there is a regular transformer model with 12 layers, we can imagine it as a model with 12 sets of weights. A looped transformer, on the other hand, has **one** set of weights and runs it 12 times.

The paper writes **(k ⊗ L)** for *a k-layer block, looped L times*. If $f$ is the k-layer block:

$$
f^{(L)}(x) \;=\; \underbrace{f \circ f \circ \cdots \circ f}_{L \text{ times}}(x)
$$

That is exactly a $kL$-layer transformer whose layers are forced to share weights. The embedding and output head sit outside the loop, as in any language model.

So a looped model has the *compute* (depth) of a $kL$-layer model but only the *parameters* of a $k$-layer one.

## 2. How it works (picture)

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

![overview](looped_transformer_overview.png)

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

Loop 1 reads the embedded tokens. Loop 2 reads what loop 1 produced, so it computes new Q, K, V, attention scores and MLP activations with the *same* weights. The script measures every row of this table in section 3 of its output, and refuses to print it if any row is false.

## 4. Why does it work?

**Idea 1: many reasoning problems need depth more than parameters.** Reasoning is often "do a small step, then do the same kind of step on the result": adding a long list of numbers, following a chain of pointers, evaluating a chain of arithmetic. The step is small; what matters is how many times you can apply it. A looped block is exactly "one small step, repeated". For problems like these, twelve *different* layers may just end up doing twelve copies of the same step.

**Idea 2: repeating a step compounds.** Try it in the demo (section 4 of the output below): one lookup step applied again and again follows a chain, and the step never gets bigger. The demo also shows a "doubling" trick, where applying the same operation to its own result covers 2, 4, 8, 16, 32 hops in 1, 2, 3, 4, 5 loops (right panel of the figure). It is a toy illustration of how loops can compound, not a claim about what a trained network learns.

**Idea 3: each loop is a "latent thought".** In chain-of-thought (CoT) a model writes a thought token, reads it back, and thinks again. A loop is similar: the hidden state goes back in and gets refined, but the intermediate "thoughts" stay in hidden states instead of being written out as text.



## 8. Cite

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
