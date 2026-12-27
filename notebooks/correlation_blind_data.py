# Copied verbatim from correlation_blind/data.py of https://github.com/Emmimal/correlation-blind at commit
# a85669270b397ce29f69d9473fe7e810f394c7cb (2026-12-09), the code of "Identical correlation matrices hid a
# 32.6-point MLP accuracy gap" (Emmimal P Alexander, Towards Data Science, 2026-12-14). Only this header is added;
# the code below is unchanged, so generate(MAIN[name], 4000, 20000, seed) gives the article's datasets exactly.
# Used by section 13 of notebooks/rp_explained.py.
#
# MIT License
#
# Copyright (c) 2026 Emmimal P Alexander
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Data generation for CorrelationBlind.

Five two-feature, binary-label datasets that share one Pearson correlation matrix over
(x1, x2, y) on the training set, to floating-point precision, but have different
higher-order structure.

Construction:  X = Z W + mu * y
  * Z      raw class-conditional geometry, centred within each class
  * W      linear map fitted on TRAIN to give the residual covariance RESID_COV
  * mu * y class-dependent shift that sets the feature-label correlations
The map and the class means are fitted on the training sample only and then frozen, so the
independent test sample is a fresh draw pushed through the same transform.
"""
import numpy as np
from scipy.stats import norm

# Shared target: corr(x1, x2, y). Features have unit variance.
RHO_X1X2, RHO_X1Y, RHO_X2Y = 0.20, 0.30, 0.30
TARGET_CORR = np.array([[1.0, RHO_X1X2, RHO_X1Y],
                        [RHO_X1X2, 1.0, RHO_X2Y],
                        [RHO_X1Y, RHO_X2Y, 1.0]])
RESID_COV = np.array([[1 - RHO_X1Y**2, RHO_X1X2 - RHO_X1Y * RHO_X2Y],
                      [RHO_X1X2 - RHO_X1Y * RHO_X2Y, 1 - RHO_X2Y**2]])

# ------------------------------------------------------------- raw geometries
def raw_gaussian(y, rng):
    return rng.normal(size=(len(y), 2))

def raw_xor_like(y, rng):
    n = len(y)
    r = rng.uniform(0.5, 1.5, n)
    s, s2 = rng.choice([-1., 1.], n), rng.choice([-1., 1.], n)
    ax = rng.integers(0, 2, n)
    z = np.zeros((n, 2)); d = y == -1
    z[d, 0], z[d, 1] = (r * s)[d], (r * s2)[d]
    a = ~d
    z[a, 0] = (r * s * (ax == 0))[a]; z[a, 1] = (r * s * (ax == 1))[a]
    return z

def raw_rings(y, rng):
    n = len(y); th = rng.uniform(0, 2 * np.pi, n)
    r = np.where(y == -1, 1.0, 2.2) + rng.normal(0, 0.15, n)
    return np.c_[r * np.cos(th), r * np.sin(th)]

def raw_clusters(y, rng):
    n = len(y)
    A = np.deg2rad([90, 210, 330]); B = np.deg2rad([30, 150, 270])
    k = rng.integers(0, 3, n)
    ang = np.where(y == -1, A[k], B[k])
    return 2.0 * np.c_[np.cos(ang), np.sin(ang)] + rng.normal(0, 0.45, (n, 2))

def raw_heavy(y, rng):
    n = len(y)
    t = rng.standard_t(3, (n, 2)) / np.sqrt(3.0)
    return np.where((y == -1)[:, None], t, rng.normal(size=(n, 2)))

def make_mix(alpha):
    def f(y, rng):
        u = rng.random(len(y)) < alpha
        return np.where(u[:, None], raw_xor_like(y, rng), raw_gaussian(y, rng))
    return f

MAIN = {"Gaussian": raw_gaussian, "XOR-like": raw_xor_like, "Rings": raw_rings,
        "Clusters": raw_clusters, "Heavy-tailed": raw_heavy}
# ------------------------------------------------------- exact matching
def symmetric_sqrt(m, inverse=False):
    w, v = np.linalg.eigh(m)
    return (v * (w ** (-0.5 if inverse else 0.5))) @ v.T

def make_labels(n, rng):
    y = np.r_[np.full(n // 2, -1.0), np.full(n - n // 2, 1.0)]
    return rng.permutation(y)

def fit_transform(z_raw, y):
    z = z_raw.copy()
    means = {c: z[y == c].mean(0) for c in (-1.0, 1.0)}
    for c, m in means.items():
        z[y == c] -= m
    W = symmetric_sqrt(np.cov(z, rowvar=False), inverse=True) @ symmetric_sqrt(RESID_COV)
    return {"means": means, "W": W, "sd_y": np.std(y, ddof=1)}

def apply_transform(z_raw, y, t):
    z = z_raw.copy()
    for c, m in t["means"].items():
        z[y == c] -= m
    mu = np.array([RHO_X1Y, RHO_X2Y]) / t["sd_y"]
    return z @ t["W"] + np.outer(y, mu)

def generate(raw_fn, n_train, n_test, seed):
    """Transform is fit on TRAIN only and frozen; the test set is an independent fresh draw."""
    rng = np.random.default_rng(seed)
    ytr = make_labels(n_train, rng); ztr = raw_fn(ytr, rng)
    t = fit_transform(ztr, ytr)
    Xtr = apply_transform(ztr, ytr, t)
    yte = make_labels(n_test, rng)
    Xte = apply_transform(raw_fn(yte, rng), yte, t)
    return Xtr, ytr, Xte, yte

def corr3(X, y):
    return np.corrcoef(np.c_[X, y], rowvar=False)



def gaussian_bayes_accuracy():
    """Bayes-optimal accuracy for the Gaussian dataset (equal-covariance classes).

    Classes differ by a mean shift of 2*mu in the feature space, with common covariance
    RESID_COV, so accuracy = Phi(D / 2) with D the Mahalanobis distance between the means.
    """
    mu = np.array([RHO_X1Y, RHO_X2Y])          # label has unit standard deviation
    d = 2 * mu
    D = float(np.sqrt(d @ np.linalg.solve(RESID_COV, d)))
    return float(norm.cdf(D / 2))
