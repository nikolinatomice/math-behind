# Transformer: the simple version


A Transformer looks complicated until you notice how little it is made of. Every token is a vector. A **block** lets the vectors talk to each other (attention), then lets each vector think on its own (MLP). Stack a few blocks, put a prediction layer on top, and you have a language model.

> **Scope.** This tutorial covers the **decoder-only** Transformer (GPT-style), the design behind most modern language models. The original 2017 Transformer was an **encoder–decoder**, built for translation: an encoder read the source sentence, and a decoder wrote the translation while looking back at the encoder through *cross-attention*. We keep only the decoder side, without cross-attention. We also use a single attention head. Multi-head attention and training are left for a follow-up.

---

## 1. The big picture

A language model reads tokens and predicts the next one. A decoder-only Transformer does it in four moves:

1. **Embed:** turn every token into a vector.
2. **Update:** pass the vectors through a stack of identical blocks, each one refining them.
3. **Predict:** at every position, turn the final vector into one score per word in the vocabulary (the *logits*).
4. **Softmax:** turn the scores into probabilities for the next token.

```mermaid
flowchart LR
    x(["token ids"]) --> E["token + position embeddings"] --> B1["Block 1"] --> B2["Block 2"] --> BN["... Block N"] --> H["final norm + linear head"] --> y(["next-token probabilities"])
```

With $T$ tokens, vocabulary size $V$ and vector size $d$:

| Stage | Shape |
|---|---|
| Token ids | (T) |
| After embeddings | (T, d) |
| After every block | (T, d) |
| Logits | (T, V) |

Two things to notice. First, the shape stays (T, d) through the whole stack: a block takes vectors in and gives vectors out, so blocks can be stacked (or, as in the [looped transformer](../looped-transformers), reused). Second, the model predicts at **every** position at once: position $i$ predicts token $i+1$.

## 2. Self-attention

Take "the cat sat on the mat". When the model processes "sat", it helps to know *who* sat. Self-attention is the mechanism that lets the vector for "sat" go and collect information from the vector for "cat".

Every token plays three roles, and each role gets its own learned projection of the token's vector $x$:

- **Query** $q = xW_Q$: what am I looking for?
- **Key** $k = xW_K$: what do I contain, as advertised to the others?
- **Value** $v = xW_V$: what do I hand over if someone attends to me?

Put all tokens as rows of a matrix $X$ and you get $Q = XW_Q$, $K = XW_K$, $V = XW_V$. Then:

1. $QK^\top$ is a $T \times T$ matrix of scores. Entry $(i, j)$ is $q_i \cdot k_j$: how well token $i$'s query matches token $j$'s key.
2. Divide by $\sqrt{d_k}$ (explained below); where \(d_k\) is the dimension of the key vector (and query vector).
3. Softmax each row, so the scores become positive weights that sum to 1.
4. Multiply by $V$. Each output is a weighted average of the value vectors.

$$
\text{Attention}(Q,K,V) \;=\; \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

**Why $\sqrt{d_k}$?** If the components of $q$ and $k$ are roughly independent with mean 0 and variance 1, their dot product has variance $d_k$. Scores would grow with the vector size, the softmax would become almost one-hot, and its gradients would vanish. Dividing by $\sqrt{d_k}$ keeps the scores at a sensible scale.

**Idea: attention is a soft lookup.** A dictionary lookup returns the value of the one key that matches. Attention returns a *blend* of all the values, weighted by how well each key matches the query. Because the blend is smooth, the whole thing can be trained with gradient descent.

Two facts to keep in mind. The score matrix is $T \times T$, so the cost of attention grows with the square of the sequence length. And plain attention has no sense of word order: shuffle the input tokens and, without a mask, you just get the outputs shuffled. Section 5 fixes that.

## 3. Causal masking

A language model is trained to predict the next token. During training we feed the whole sentence at once, so if position $i$ could look at token $i+1$, it would simply copy the answer. We have to make the future invisible.

The fix is to add a mask $M$ to the scores before the softmax:

$$
\text{Attention}(Q,K,V) \;=\; \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V,
\qquad
M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

Since $e^{-\infty} = 0$, every masked position gets weight exactly 0, and each row still sums to 1 over the tokens it is allowed to see.

![Causal attention weights](causal_attention.png)

*Produced by `short_demo.py`. Rows are the token being processed, columns are the tokens it can look at. The weights are random because the model is untrained; the shape is what matters.*

Read it row by row. The first "the" can only see itself, so its weight is 1.00. The last row, "mat", sees the whole sentence. The gray triangle is the future.

A nice side effect: one sentence of $T$ tokens gives $T-1$ training examples in a single forward pass, because every position has its own next-token target.

## 4. The Transformer block

Attention lets tokens exchange information. The MLP then processes each token separately. Around both sits some plumbing that makes deep stacks trainable.

```mermaid
flowchart LR
    x(["x"]) --> n1["LayerNorm"] --> a["Attention"] --> p1(("+"))
    x --> p1
    p1 --> n2["LayerNorm"] --> m["MLP"] --> p2(("+"))
    p1 --> p2s
    p2 --> y(["x out"])
```

In equations, with $x$ the block's input:

$$
x' = x + \text{Attn}\big(\text{LN}(x)\big)
\qquad
x_{\text{out}} = x' + \text{MLP}\big(\text{LN}(x')\big)
$$

| Component | What it does | Mixes tokens? |
|---|---|---|
| LayerNorm | Rescales each token's vector to mean 0, variance 1 (then a learned scale and shift) | No |
| Attention | Gathers information from earlier tokens | **Yes**, the only place |
| MLP | Transforms each vector on its own: $W_2\,\text{GELU}(W_1 x)$, with $d \to 4d \to d$ | No |
| Residual (+) | Adds the result back onto the input | No |

**Idea 1: a block edits, it does not replace.** Thanks to the residual connections, a block only adds a correction to the vector it received. You can think of each token's vector as a *residual stream* that every block reads from and writes to. It also gives gradients a direct path back through the "+", which is what makes stacks of many blocks trainable.

**Idea 2: normalize to stay stable.** LayerNorm keeps the scale of the vectors under control from block to block, so activations neither blow up nor fade away.

*A note on normalization.* The original 2017 paper normalized *after* each residual addition ("post-norm"). GPT-2 and most modern models normalize *before* each sublayer ("pre-norm"), which trains more reliably when deep. The diagram above, and the demo, use pre-norm, like the looped-transformer demo.

**Counting parameters.** Attention has four $d \times d$ matrices ($W_Q, W_K, W_V$ and an output projection $W_O$), so $4d^2$. The MLP has $d \times 4d$ and $4d \times d$, so $8d^2$. A block therefore has about $12d^2$ parameters (plus small bias and LayerNorm terms). This is the number a looped transformer pays once and reuses.

## 5. From block to language model

A block takes vectors in and gives vectors out. To build a language model, we need the follwoing:

1. **Token embedding.** A lookup table of shape $V \times d$ turns each token id into a vector.
2. **Positional embedding.** Attention has no sense of word order, so we add a learned vector for each position: $h_i^{(0)} = E[x_i] + P[i]$.
3. **Transformer blocks.** Pass the vectors through $N$ blocks, each one refining them.
4. **Prediction head.** Apply a final LayerNorm and a linear layer that maps each vector from $d$ to $V$ logits. Softmax turns them into probabilities for the next token.

**Training.** Shift the sentence by one token and use it as the target:

- Input: `the cat sat on the`
- Target: `cat sat on the mat`

We use cross-entropy loss to measure how well the model predicts the next token.

**Generation.** Take the prediction at the last position, sample a token, append it to the input, and repeat.