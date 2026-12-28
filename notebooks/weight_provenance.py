# /// script
# requires-python = ">=3.15"
# dependencies = ["marimo", "duckdb==2.0.1", "numpy", "matplotlib", "safetensors"]
# ///
"""Weight provenance with rp: which layers of an open-weights model come from which layers of another.

Downloads GPT-2 small, DialoGPT-small and DistilGPT2 (about 1.25 GB, pinned revisions, SHA-256 checked) into
RP_MODELS_DIR (default notebooks/data/models, git-ignored) on first run. Every finding is asserted, so `make
provenance` fails if one stops holding.

Run: RP_EXTENSION=build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/weight_provenance.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import math
    import os
    import urllib.request
    from pathlib import Path

    import duckdb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from safetensors.numpy import load_file

    return Path, duckdb, hashlib, load_file, math, mo, np, os, plt, urllib


@app.cell
def _(mo):
    mo.md(r"""
    # Weight provenance: duplicates in open weights

    **The question:** given the weights of two open models, does one contain layers copied from the other, and
    which? Three tests, from crude to fine:

    1. **A hash of every tensor's bytes** finds exact copies, and nothing else.
    2. **Pearson's correlation** between two same-shaped tensors, weight by weight, finds copies that changed
       linearly: further training, added noise, rescaling.
    3. **rp's dependence** (the explainer notebook's section 15) finds copies changed in *any* way that keeps
       the pairing. Take the two tensors' weights as pairs $(w_a, w_b)$, position by position. If the tensors are
       unrelated, the pairs are independent, and shuffling $w_b$ changes nothing; if one is a copy of the other,
       the pairs are dependent. The $L_1$ distance between rp's histogram of the pairs and rp's histogram of the
       shuffled pairs measures how much: near 0 for unrelated tensors, up to 2.

    A histogram of a finite sample is never exactly the density, so unrelated tensors read a little above 0:
    that noise floor is what every reading is compared with. Each comparison uses the same 100,000 positions.

    The models: [GPT-2 small](https://huggingface.co/openai-community/gpt2) (MIT),
    [DialoGPT-small](https://huggingface.co/microsoft/DialoGPT-small) (MIT, a dialogue model with GPT-2 small's
    shape) and [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) (Apache-2.0, a 6-layer model distilled
    from GPT-2). Nothing here relies on what their documentation says about how they were made; the weights alone
    show it.
    """)
    return


@app.cell
def _(Path, hashlib, load_file, os, urllib):
    # pinned revisions, and the SHA-256 the Hugging Face hub publishes for each model.safetensors
    MODELS = {
        "GPT-2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e",
                  "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
        "DialoGPT-small": ("microsoft/DialoGPT-small", "49c537161a457d5256512f9d2d38a87d81ae0f0e",
                           "ea50e39b0e9368b9110cc5ab48012ddbc7bd90f2b17410aed643a7404acac567"),
        "DistilGPT2": ("distilbert/distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa",
                       "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"),
    }
    _dir = Path(os.environ.get("RP_MODELS_DIR", "notebooks/data/models"))

    def _sha256(path):
        _h = hashlib.sha256()
        with open(path, "rb") as _f:
            for _block in iter(lambda: _f.read(1 << 20), b""):
                _h.update(_block)
        return _h.hexdigest()

    def _fetch(name):
        _repo, _rev, _sha = MODELS[name]
        _path = _dir / name / "model.safetensors"
        if not (_path.exists() and _sha256(_path) == _sha):
            _path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"https://huggingface.co/{_repo}/resolve/{_rev}/model.safetensors", _path)
            if _sha256(_path) != _sha:
                _path.unlink()
                raise ValueError(f"{name}: checksum mismatch, the download was removed")
        # safetensors holds tensors only, and loading it runs no code; DialoGPT prefixes its names
        return {k.removeprefix("transformer."): v for k, v in load_file(_path).items()}

    weights = {name: _fetch(name) for name in MODELS}
    return MODELS, weights


@app.cell
def _(duckdb, math, np, os):
    _extension = os.environ.get("RP_EXTENSION", "build/release/extension/rp/rp.duckdb_extension")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{_extension}'")

    def rp_dependence(a, b, positions):
        """L1 between rp's selected histogram of the pairs (a[i], b[i]) and of the pairs with b shuffled, at the
        given positions, on one root box from rp_root_box."""
        _x = a.ravel()[positions].astype(np.float64)
        _y = b.ravel()[positions].astype(np.float64)
        _lo, _hi, _unit = con.execute(
            "SELECT b.lo, b.hi, b.unit_depth FROM (SELECT rp_root_box($1::DOUBLE[], $2::DOUBLE[]) AS b)",
            [[float(_x.min()), float(_y.min())], [float(_x.max()), float(_y.max())]]).fetchone()
        _d = _unit + math.ceil(math.log2(len(_x))) + 4
        for _t, _yy in (("prov_pairs", _y), ("prov_shuffled", np.random.default_rng(0).permutation(_y))):
            con.execute("CREATE OR REPLACE TEMP TABLE prov_pts AS SELECT unnest($1::DOUBLE[]) AS a, "
                        "unnest($2::DOUBLE[]) AS b", [_x.tolist(), _yy.tolist()])
            con.execute(f"CREATE OR REPLACE TABLE {_t} AS "
                        f"SELECT rp_select(rp_histogram([a, b], {_lo}, {_hi}, {_d})) AS h FROM prov_pts")
        return con.execute(
            "SELECT rp_l1_distance((SELECT h FROM prov_pairs), (SELECT h FROM prov_shuffled))").fetchone()[0]

    return (rp_dependence,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Exact duplicates

    A hash of each of GPT-2's tensors, grouped. Equal hashes mean equal bytes.
    """)
    return


@app.cell
def _(hashlib, mo, np, weights):
    from collections import defaultdict

    _groups = defaultdict(list)
    for _k, _v in weights["GPT-2"].items():
        _groups[hashlib.sha256(np.ascontiguousarray(_v).tobytes()).hexdigest()].append(_k)
    _dups = sorted(sorted(ks) for ks in _groups.values() if len(ks) > 1)
    # GPT-2's checkpoint stores the causal mask once per layer, as h.<i>.attn.bias: 12 identical buffers
    assert _dups == [sorted(f"h.{i}.attn.bias" for i in range(12))], _dups
    mo.md(f"{len(weights['GPT-2'])} tensors, {sum(v.size for v in weights['GPT-2'].values()) / 1e6:.1f}M values. "
          f"One group of identical tensors: the twelve `h.<i>.attn.bias`. Despite the name these are not learned "
          f"weights but the causal mask (which positions each token may attend to), stored once per layer. No "
          f"learned weights are exact copies: a hash finds the duplicates there are, and only exact ones.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Planted copies

    GPT-2's attention output projection of layer 3, `h.3.attn.c_proj.weight` (768 × 768), compared with the other
    eleven layers' and with five copies of itself, each changed in a different way.
    """)
    return


@app.cell
def _(mo, np, rp_dependence, weights):
    _w = weights["GPT-2"]
    _ref = _w["h.3.attn.c_proj.weight"].astype(np.float64)
    _rng = np.random.default_rng(0)
    _positions = _rng.choice(_ref.size, 100_000, replace=False)
    _levels = np.quantile(_ref, (np.arange(16) + 0.5) / 16)  # 16 levels at quantiles: an uneven 4-bit grid
    _cands = {f"real: layer {i}": _w[f"h.{i}.attn.c_proj.weight"] for i in range(12) if i != 3}
    _planted = {  # key: (label, copy)
        "noise": ("planted: plus heavy noise (sd 1.5 x the weights')",
                  _ref + 1.5 * _ref.std() * _rng.normal(size=_ref.shape)),
        "quantised": ("planted: quantised to 4 bits, uneven steps",
                      _levels[np.searchsorted((_levels[1:] + _levels[:-1]) / 2, _ref)]),
        "sqrt": ("planted: through sign(w) · sqrt(abs(w))", np.sign(_ref) * np.sqrt(np.abs(_ref))),
        "squared": ("planted: squared, w² (not monotonic)", _ref * _ref),
        "permuted": ("planted: neurons (rows) permuted", _ref[_rng.permutation(_ref.shape[0])]),
    }
    _cands |= {label: copy for label, copy in _planted.values()}
    _m = {k: (float(np.corrcoef(_ref.ravel(), v.ravel())[0, 1]), rp_dependence(_ref, v, _positions))
          for k, v in _cands.items()}
    _real = [v for k, v in _m.items() if k.startswith("real")]
    assert max(abs(r) for r, _ in _real) < 0.02 and max(p for _, p in _real) < 0.2, _real  # unrelated layers
    _p = {key: _m[label] for key, (label, _) in _planted.items()}
    assert _p["noise"][1] > 0.3 and _p["quantised"][1] > 1.5 and _p["sqrt"][1] > 1.5, _p
    assert abs(_p["squared"][0]) < 0.1 and _p["squared"][1] > 1.0, _p  # correlation misses, rp does not
    assert _p["permuted"][1] < 0.2, _p  # a position-by-position test cannot see a permutation
    _rows = "\n".join(f"| {k} | {r:+.3f} | **{p:.3f}** |" for k, (r, p) in _m.items())
    mo.md("| compared with layer 3 | Pearson $r$ | *rp* dependence |\n|---|---|---|\n" + _rows +
          f"\n\n**Reading it.** The eleven real layers are unrelated to layer 3: $r$ about 0, rp "
          f"{min(p for _, p in _real):.2f} to {max(p for _, p in _real):.2f}, the noise floor. Correlation catches "
          f"copies that changed linearly or monotonically, and so does rp, more decisively. The squared copy is where "
          f"they part: correlation reads {_p['squared'][0]:+.3f}, because the copy is symmetric about 0, while rp "
          f"reads {_p['squared'][1]:.2f}. A copy with its neurons reordered defeats both: comparing position by "
          f"position cannot match a permuted layer (see the end).")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Real derivatives

    Every layer of DialoGPT-small and of DistilGPT2 against every layer of GPT-2, on two kinds of tensor: the
    attention output projection (768 × 768) and the MLP's first layer (768 × 3,072). A bright cell is a layer of the
    derived model that depends on a layer of GPT-2.
    """)
    return


@app.cell
def _(mo, np, plt, rp_dependence, weights):
    _kinds = ("attn.c_proj.weight", "mlp.c_fc.weight")
    _rng = np.random.default_rng(0)
    _positions = {k: _rng.choice(weights["GPT-2"][f"h.0.{k}"].size, 100_000, replace=False) for k in _kinds}
    maps = {}
    for _name in ("DialoGPT-small", "DistilGPT2"):
        _layers = 1 + max(int(k.split(".")[1]) for k in weights[_name] if k.startswith("h."))
        for _kind in _kinds:
            maps[(_name, _kind)] = np.array([[rp_dependence(weights[_name][f"h.{i}.{_kind}"],
                                                            weights["GPT-2"][f"h.{j}.{_kind}"], _positions[_kind])
                                              for j in range(12)] for i in range(_layers)])

    _fig, _axes = plt.subplots(2, 2, figsize=(14, 8.6), gridspec_kw={"height_ratios": [12, 6]})
    for _row, _name in enumerate(("DialoGPT-small", "DistilGPT2")):
        for _col, _kind in enumerate(_kinds):
            _a = maps[(_name, _kind)]
            _ax = _axes[_row, _col]
            _ax.imshow(_a, vmin=0, vmax=1.3, cmap="viridis")
            for (_i, _j), _v in np.ndenumerate(_a):
                _ax.text(_j, _i, f"{_v:.2f}", ha="center", va="center", fontsize=6,
                         color="black" if _v > 0.6 else "white")
            _ax.set(xticks=range(12), yticks=range(_a.shape[0]), xlabel="GPT-2 layer",
                    ylabel=f"{_name} layer", title=f"{_name}: {_kind}")
    _fig.tight_layout()
    _fig
    return (maps,)


@app.cell
def _(maps, mo, np):
    _lines = []
    for (_name, _kind), _a in maps.items():
        _best = _a.argmax(1)
        _off = np.max(np.where(np.eye(_a.shape[0], 12, dtype=bool) if _name == "DialoGPT-small"
                               else np.arange(12)[None, :] == _best[:, None], 0, _a))
        if _name == "DialoGPT-small":  # layer i of DialoGPT-small is GPT-2's layer i, further trained
            assert list(_best) == list(range(12)) and _a[range(12), range(12)].min() > 0.8 and _off < 0.2, _a
        else:  # DistilGPT2's six layers start from GPT-2's 0, 2, 4, 7, 9 and 11
            assert list(_best) == [0, 2, 4, 7, 9, 11] and _a.max(1).min() > 0.8 and _off < 0.2, _a
        _lines.append(f"| {_name} | `{_kind}` | {', '.join(str(int(b)) for b in _best)} | "
                      f"{_a.max(1).min():.2f} to {_a.max(1).max():.2f} | {_off:.2f} |")
    mo.md("| model | tensor | its layers match GPT-2 layers | rp, matched | rp, highest unmatched |\n"
          "|---|---|---|---|---|\n" + "\n".join(_lines) + r"""

**Reading it.** DialoGPT-small's layer $i$ depends on GPT-2's layer $i$ and on nothing else: it is GPT-2 small,
trained further. DistilGPT2's six layers come from GPT-2's layers 0, 2, 4, 7, 9 and 11, the first and the last
and an uneven spread between, the same on both kinds of tensor. Every match stands far above every non-match, so
the weights alone recover where these models came from. Correlation agrees on these two (gradual training keeps a
copy close to linear); rp's measure adds the copies correlation cannot see, as the squared one above.""")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Limits

    - **Permuted neurons.** Reordering a layer's neurons (and the next layer's inputs to match) changes nothing
      the model computes, but breaks every position-by-position comparison, hashes, correlation and rp's alike.
      Two remedies: match the neurons first, or compare what layers *compute*, their activations on the same
      inputs, with centered kernel alignment (Kornblith et al., [*Similarity of Neural Network Representations
      Revisited*](https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf), ICML 2019), which is invariant
      to such reorderings.
    - **Same shapes only.** Pairs need tensors of one shape; a model of another width needs a mapping first.
    - **One sample of positions** (100,000 per tensor) and one shuffle; the noise floor differs a little between
      tensors (here about 0.07 to 0.13), so a detector would calibrate it per shape.
    """)
    return


if __name__ == "__main__":
    app.run()
