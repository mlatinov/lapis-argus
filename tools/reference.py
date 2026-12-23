"""Writes tests/argus.test.toml: reference values from NumPy and SciPy.

    python tools/reference.py        (needs numpy and scipy)

The references for the layers are plain loops over pictures, channels, places
and filter cells. They never use an operator E, so a mistake in the layout
cannot be in both the library and its reference.
"""
from itertools import product
from pathlib import Path

import numpy as np
from scipy import special, stats

rng = np.random.default_rng(1)
cases = []


# ---- the operators, as a user builds them ----------------------------------
def out_size(size, k, stride, pad):
    return (size + 2 * pad - k) // stride + 1


def patches(grid, kernel, stride=1, pad=0):
    """E, (Lo K) x L: row (place, cell) has a 1 in the column of the pixel seen."""
    (H, W), (kh, kw) = grid, kernel
    Ho, Wo = out_size(H, kh, stride, pad), out_size(W, kw, stride, pad)
    E = np.zeros((Ho * Wo * kh * kw, H * W))
    for co, ro, dj, di in product(range(Wo), range(Ho), range(kw), range(kh)):
        r, c = ro * stride + di - pad, co * stride + dj - pad
        if 0 <= r < H and 0 <= c < W:
            E[(ro + Ho * co) + Ho * Wo * (di + kh * dj), r + H * c] = 1
    return E, (Ho, Wo)


# ---- the references --------------------------------------------------------
def flat(X):
    """n x H x W x C to one row per picture: grid row fastest, then column, then channel."""
    return X.transpose(0, 3, 2, 1).reshape(len(X), -1)


def conv_loops(X, F, b, stride=1, pad=0):
    """X: n x H x W x C, F: Co x kh x kw x C."""
    n, H, W, C = X.shape
    Co, kh, kw, _ = F.shape
    Z = np.zeros((n, out_size(H, kh, stride, pad), out_size(W, kw, stride, pad), Co))
    for i, ro, co, o in np.ndindex(*Z.shape):
        Z[i, ro, co, o] = b[o]
        for di, dj, k in np.ndindex(kh, kw, C):
            r, c = ro * stride + di - pad, co * stride + dj - pad
            if 0 <= r < H and 0 <= c < W:
                Z[i, ro, co, o] += F[o, di, dj, k] * X[i, r, c, k]
    return Z


def pool_loops(X, f):
    """f (mean or max) over 2 x 2 windows; an odd last row or column is dropped."""
    n, H, W, C = X.shape
    Z = np.zeros((n, H // 2, W // 2, C))
    for i, r, c, k in np.ndindex(*Z.shape):
        Z[i, r, c, k] = f(X[i, 2 * r:2 * r + 2, 2 * c:2 * c + 2, k])
    return Z


def norm(A, eps):
    return (A - A.mean(1, keepdims=True)) / np.sqrt(A.var(1, keepdims=True) + eps)


def silu(Z):
    return Z * special.expit(Z)


# ---- the test file ---------------------------------------------------------
def toml(v):
    if isinstance(v, (int, float)):
        return repr(v)
    return "[" + ", ".join(toml(x) for x in np.asarray(v).tolist()) + "]"


def case(name, function, expected, gradient=True, /, **args):
    cases.append(
        f'[[case]]\nname = "{name}"\nfunction = "{function}"\nexpected = {float(expected)!r}\n'
        + ("" if gradient else "gradient = false\n")
        + "args = { " + ", ".join(f"{k} = {toml(v)}" for k, v in args.items()) + " }\n")


def probe(name, function, Z, gradient=True, /, **args):
    R = draw(*Z.shape)
    case(name, function, (Z * R).sum(), gradient, **args, R=R)


def draw(*shape):
    return rng.normal(size=shape).round(3)


# Activations.
Z = draw(3, 4)
probe("act_relu", "probe_relu", np.maximum(Z, 0), Z=Z)
probe("act_leaky_relu", "probe_leaky_relu", np.where(Z > 0, Z, 0.1 * Z), Z=Z, slope=0.1)
probe("act_silu", "probe_silu", silu(Z), Z=Z)
probe("act_gelu", "probe_gelu", Z * stats.norm.cdf(Z), Z=Z)

# Convolutions: 2 pictures, 5 x 4 pixels, 2 channels in and 3 out, so that no
# two sizes agree by accident.
n, H, W, C, Co = 2, 5, 4, 2, 3
X = draw(n, H, W, C)
for kernel, stride, pad in [((3, 3), 1, 1), ((3, 2), 2, 1), ((3, 1), 1, 0)]:
    F, b = draw(Co, *kernel, C), draw(Co)
    E, _ = patches((H, W), kernel, stride, pad)
    probe(f"conv: {kernel[0]} x {kernel[1]}, stride {stride}, padding {pad}", "probe_conv",
          flat(conv_loops(X, F, b, stride, pad)), A=flat(X), E=E, W=flat(F), b=b)

# By hand: 2 pictures of 3 pixels, 2 channels, 2 filters of 2 cells (the guide's example).
A = np.array([[1, 2, 3, 10, 20, 30], [4, 5, 6, 40, 50, 60]])
E, _ = patches((3, 1), (2, 1))
probe("conv: by hand", "probe_conv", np.array([[-1, -1, 8, 10], [-1, -1, 14, 16]]),
      A=A, E=E, W=[[1, -1, 0, 0], [0, 1, 0.1, 0]], b=[0, 5])

F, b = draw(Co, 1, 1, C), draw(Co)
probe("conv_pointwise", "probe_pointwise", flat(conv_loops(X, F, b)), A=flat(X), W=flat(F), b=b)

V, a = draw(C, 3, 3), draw(C)
E, _ = patches((H, W), (3, 3), 2, 1)
one = [conv_loops(X[..., [k]], V[[k], ..., None], a[[k]], 2, 1) for k in range(C)]
probe("conv_depthwise: 3 x 3, stride 2, padding 1", "probe_depthwise",
      flat(np.concatenate(one, axis=3)), A=flat(X), E=E, W=flat(V[..., None]), b=a)

# Normalisation, pooling, dense.
probe("norm_layer", "probe_norm", norm(3 * Z + 2, 1e-5), A=3 * Z + 2, eps=1e-5)
E, (Ho, Wo) = patches((H, W), (2, 2), 2)
P = E.reshape(4, Ho * Wo, H * W).mean(0)
probe("pool: 2 x 2 means, odd height", "probe_pool", flat(pool_loops(X, np.mean)), A=flat(X), P=P)
probe("pool: the whole grid", "probe_pool", X.mean((1, 2)), A=flat(X), P=np.full((1, H * W), 1 / (H * W)))
probe("pool_max: odd height", "probe_pool_max", flat(pool_loops(X, np.max)), A=flat(X), E=E)
Wd, b = draw(5, 4), draw(5)
probe("dense", "probe_dense", np.array([[b[h] + sum(Wd[h, d] * Z[i, d] for d in range(4))
                                        for h in range(5)] for i in range(3)]), A=Z, W=Wd, b=b)

# Two residual blocks: one block cannot show a wrong column.
B = 2
Fs, bs = draw(B, C, 3, 3, C) * 0.3, draw(C, B)
E, _ = patches((H, W), (3, 3), 1, 1)
Q = X
for l in range(B):
    N = norm(Q.reshape(n, -1), 1e-5).reshape(Q.shape)
    Q = Q + conv_loops(silu(N), Fs[l], bs[:, l], 1, 1) / np.sqrt(B)
probe("res_blocks: two blocks", "probe_res_blocks", flat(Q), A=flat(X), E=E,
      W=np.column_stack([flat(f).T.reshape(-1) for f in Fs]), b=bs)

# Outputs. The scores of +-900 overflow exp() in a careless softmax.
F = 2 * draw(3, 4)
big = np.array([[900.0, -900.0, 0.0, 899.0]])
Y = np.array([[0, 0, 1, 0], [0.7, 0.3, 0, 0], [0, 0, 0, 0]])     # true class, shares, no label
case("class_loglik", "class_loglik", (Y * special.log_softmax(F, axis=1)).sum(), F=F, Y=Y)
case("class_loglik: scores of +-900", "class_loglik", special.log_softmax(big)[0, 3], F=big, Y=[[0, 0, 0, 1]])
probe("class_probs", "probe_probs", special.softmax(F, axis=1), F=F)
probe("class_probs: scores of +-900", "probe_probs", special.softmax(big, axis=1), F=big)
L = np.array([[0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]])
case("label_loglik", "label_loglik", stats.bernoulli.logpmf(L, special.expit(F)).sum(), F=F, Y=L)

# Priors. W is not square: rows instead of cols would show.
Wp = draw(3, 8)
case("prior_weights", "prior_weights", stats.norm.logpdf(Wp, 0, 1.4 / np.sqrt(8)).sum(), W=Wp, s=1.4)
case("prior_bias", "prior_bias", stats.norm.logpdf(Wp[0], 0, 1.5).sum(), b=Wp[0], s=1.5)
case("prior_heavy", "prior_heavy", stats.t.logpdf(Wp, 4, 0, 1.4 / np.sqrt(8)).sum(), W=Wp, s=1.4, nu=4.0)
cells = np.array([(di, dj) for dj in range(2) for di in range(2)])
R = np.exp(-np.linalg.norm(cells[:, None] - cells[None], axis=2) / 1.5)
mvn = stats.multivariate_normal(np.zeros(4), 1.4**2 / 8 * R)
case("prior_smooth: 3 filters, 2 channels, 4 cells", "prior_smooth",
     sum(mvn.logpdf(Wp[o, 4 * k:4 * k + 4]) for o in range(3) for k in range(2)),
     W=Wp, U=np.linalg.cholesky(R), s=1.4)

path = Path(__file__).parent.parent / "tests" / "argus.test.toml"
path.write_text("# Written by tools/reference.py (NumPy and SciPy): do not edit.\n\n" + "\n".join(cases))
print(f"{len(cases)} cases -> {path}")
