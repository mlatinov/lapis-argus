# argus

Small Bayesian convolutional networks in [Laplace](https://laplace-lang.org), for pictures,
sound and sensor signals. argus is a package of Lapis functions: you call them inside a
`target { }`, and the model runs on the JAX backend.

It needs laplace 0.7.

```
library { import argus }

functions {
  matrix scores(matrix X, matrix E1, matrix E2,
                matrix W1, vector b1, matrix W2, vector b2, matrix W3, vector b3) {
    int n = rows(X);
    matrix[n, 64 * 8] A1 = argus::act_silu(argus::conv(X, E1, W1, b1));   // 8 x 8 places, 8 channels
    matrix[n, 9 * 16] A2 = argus::act_silu(argus::conv(A1, E2, W2, b2));  // 3 x 3 places, 16 channels
    return argus::dense(A2, W3, b3);
  }
}
```

## Shapes

A layer's output has one row per picture and `places * channels` columns. Inside a row the
grid row runs fastest, then the grid column, then the channel.

- **Places** come from the operator `E`: the filter's size, stride and padding.
- **Channels** come from the weights: `rows(W)`, the number of filters.

`E` is data. `patches()` in `tools/reference.py` builds it.

## Functions

| Function | Returns |
|---|---|
| `conv(A, E, W, b)` | maps, `n x (Lo Co)`; `W` is `Co x (K C)` |
| `conv_pointwise(A, W, b)` | channels mixed at every place; `W` is `Co x C` |
| `conv_depthwise(A, E, W, b)` | one filter per channel; `W` is `C x K` |
| `norm_layer(A, eps)` | every row with mean 0 and variance 1 |
| `pool(A, P)`, `pool_max(A, E)` | means over windows, maxima over 2 x 2 windows |
| `dense(A, W, b)` | `A W' + 1 b'`; `W` is units x inputs |
| `act_relu(Z)`, `act_leaky_relu(Z, slope)`, `act_silu(Z)`, `act_gelu(Z)` | activations |
| `class_loglik(F, Y)`, `label_loglik(F, Y)` | log likelihoods, summed over the rows |
| `class_probs(F)` | softmax of every row |
| `prior_weights(W, s)`, `prior_heavy(W, s, nu)` | Normal or Student-t with scale `s / sqrt(cols(W))` |
| `prior_smooth(W, U, s)` | neighbouring cells of a filter alike |
| `prior_bias(b, s)` | `Normal(0, s)` |

`laplace doc argus::conv` shows a function's documentation.

## Tests

`laplace test` compares every function with NumPy and SciPy references, and its gradient with
finite differences. `python tools/reference.py` writes the reference values: the layers are
computed there with plain loops that never use an operator `E`.
