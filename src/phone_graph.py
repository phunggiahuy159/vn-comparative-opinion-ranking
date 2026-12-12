"""Phone-similarity graph for the EDR graph prior.

Nodes are catalogue phones. Two phones are linked when they belong to the same product line of the same brand
(Galaxy A, Redmi Note, Reno, iPhone numbered line, ...), with a weight that decays with their log-price distance:

    w_ij = exp(-|log price_i - log price_j| / s),   s = 0.5

The line is read from the product name only; no specification (battery, screen, camera, chipset) is used, so the graph
cannot leak the spec-sheet ground truth into the ranking. The prior uses the symmetric normalised Laplacian
L = I - D^{-1/2} W D^{-1/2} (the normalisation of a GCN layer); isolated phones get a zero row.
"""
import math
import re

import numpy as np

# first-token prefixes that name a sub-line together with the next token ("galaxy a07" -> "galaxy a")
COMPOUND = {"galaxy", "redmi", "poco", "moto", "find", "hmd"}


def _alpha(tok):
    m = re.match(r"[a-z]+", tok)
    return m.group(0) if m else "num"


def product_line(name, brand):
    """'samsung galaxy a17 5g' -> 'samsung/galaxy a'; 'iphone 16 plus' -> 'iphone/num'; 'xiaomi redmi note 15 pro' ->
    'xiaomi/redmi note'; 'oppo reno14 f 5g' -> 'oppo/reno'."""
    toks = name.lower().split()
    if toks and toks[0] == brand.lower():
        toks = toks[1:]
    if not toks:
        return f"{brand}/?"
    head = _alpha(toks[0])
    if head in COMPOUND and len(toks) > 1:
        nxt = _alpha(toks[1])
        line = f"{head} {nxt}" if nxt != "num" else head
        if head == "moto":          # "moto g35" and "g57" are the same Moto G line
            line = nxt
    else:
        line = head
    return f"{brand.lower()}/{line}"


def edges(products, scale=0.5):
    """{(p, q): w} for p < q over products {key: {"name", "brand", "price"}}; same line only."""
    keys = sorted(products)
    line = {k: product_line(products[k]["name"], products[k].get("brand") or "?") for k in keys}
    out = {}
    for i, p in enumerate(keys):
        for q in keys[i + 1:]:
            if line[p] != line[q]:
                continue
            pp, pq = products[p].get("price"), products[q].get("price")
            d = abs(math.log(pp) - math.log(pq)) if pp and pq else 1.0
            out[(p, q)] = math.exp(-d / scale)
    return out, line


def laplacian(order, edge_w):
    """Symmetric normalised Laplacian over the node order; isolated nodes get a zero row and column."""
    idx = {p: i for i, p in enumerate(order)}
    P = len(order)
    W = np.zeros((P, P))
    for (p, q), w in edge_w.items():
        if p in idx and q in idx:
            W[idx[p], idx[q]] = W[idx[q], idx[p]] = w
    d = W.sum(1)
    has = d > 0
    inv = np.zeros(P)
    inv[has] = 1 / np.sqrt(d[has])
    L = np.diag(has.astype(float)) - inv[:, None] * W * inv[None, :]
    return L


def stats(products, edge_w, line):
    deg = {k: 0 for k in products}
    for p, q in edge_w:
        deg[p] += 1; deg[q] += 1
    lines = {}
    for k, l in line.items():
        lines.setdefault(l, []).append(k)
    return {"phones": len(products), "edges": len(edge_w), "lines": len(lines),
            "lines_with_2plus": sum(1 for v in lines.values() if len(v) > 1),
            "isolated": sum(1 for v in deg.values() if v == 0)}
