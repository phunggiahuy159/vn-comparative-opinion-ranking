"""EDR v2 — Expectation–Disconfirmation Ranking with a hedonic expectation, prospect-theory value and Laplace posterior.

Generative story for product p, aspect a (all parameters interpretable):

  expectation    ê_{p,a} = x_p · c_a                       market's expected quality from observable cues
                                                           (x = z-price, brand one-hots): a hedonic curve, learned
  quality        θ_{p,a} ~ N(μ_p + ê_{p,a}, τ²)            empirical-Bayes prior: products with little evidence
                 μ_p ~ N(0, σ_μ²)                          shrink toward what their price/brand predicts
  disconfirm.    d_{p,a} = θ_{p,a} − γ_a · ê_{p,a}          γ_a ∈ [0,1] = price-relativity index of reviewers
  value          v(d) = d (d ≥ 0),  κ · d (d < 0)           prospect-theory loss aversion κ (smoothed)
  sentiment      #pos ~ Binomial(n, σ(α_{s,a} · v(d_s) + b_{s,a}))   ABSA counts per source s (buyers, experts, …)
                 d_s = θ − γ_{s,a} ê: each source has its own reference point γ_s and scale α_s. Buyers judge "for the
                 price"; an anchored source (experts, γ fixed at 0) judges absolutely. Because both sources share θ,
                 the buyer/expert sentiment gap as a function of ê identifies γ_buyer without any comparisons
                 (multi-source identification; see experiments/multisource.py).
  comparisons    P(observe S_w ≻ S_l) = (1−ε_s)σ(Δ) + ε_s σ(−Δ),  Δ = θ̄_{S_w,a} − θ̄_{S_l,a}
                 S = product or set (brand); ε_s = extraction flip rate of source s (estimated without gold labels)
  graph prior    (optional) r = θ − μ − ê has precision (I + λ L) / τ² instead of I / τ², L = normalised Laplacian of a
                 phone-similarity graph (src/phone_graph.py): phones of one product line share how far they sit above
                 or below their price expectation. The posterior mean is a graph filter (I + λL)^{-1} over the residuals,
                 the closed form of repeated GCN-style neighbourhood averaging, so a phone with few reviews borrows
                 strength from its line. λ = 0 is the independent prior; λ is chosen by Laplace evidence.

Outputs: θ (absolute quality), value-for-money d* = θ − ê, γ_a, κ, c_a, and a Laplace (Gaussian) posterior over θ
giving P(θ_i > θ_j) and credible rank intervals.
"""
import math

import numpy as np
import torch

torch.set_num_threads(4)
_ls = torch.nn.functional.logsigmoid
DT = torch.float64


def _soft_value(d, kappa, s=6.0):
    """Smooth prospect-theory value: ≈ d for d>0, ≈ κ·d for d<0."""
    sp = torch.nn.functional.softplus
    return sp(s * d) / s - kappa * sp(-s * d) / s


def design(products, price=None, brand=None):
    cols, names = [], []
    if price:
        v = np.array([price.get(p, np.nan) for p in products], dtype=float)
        v = np.log(np.where(np.isnan(v), np.nanmedian(v), v))          # log-price: diminishing returns
        cols.append((v - v.mean()) / (v.std() + 1e-9)); names.append("log_price")
    if brand:
        bs = sorted({brand[p] for p in products if p in brand})
        for b in bs:
            cols.append(np.array([1.0 if brand.get(p) == b else 0.0 for p in products])); names.append(f"brand:{b}")
    X = np.stack(cols, 1) if cols else np.zeros((len(products), 0))
    return torch.tensor(X, dtype=DT), names


class EDR:
    def __init__(self, tau=0.6, sigma_mu=1.0, loss_aversion=False, hedonic_prior=True, price_relative=True, gamma=None,
                 anchor=None, graph=None, lam=0.0):
        """gamma=None: learn γ_a (weakly identified!); gamma=float: fix it (use select_gamma() to choose it by
        held-out comparison likelihood — comparisons are not price-relative, so they referee the sentiment model)."""
        self.tau, self.sigma_mu = tau, sigma_mu
        self.loss_aversion, self.hedonic_prior, self.price_relative = loss_aversion, hedonic_prior, price_relative
        self.gamma_fixed = gamma
        self.anchor = anchor or {}     # {source: fixed γ}, e.g. {"expert": 0.0}; other extra sources learn their own γ
        self.graph, self.lam = graph, float(lam)   # graph: {(p, q): w} phone-similarity edges; lam: prior strength λ

    # ------------------------------------------------------------------ data
    def _prep(self, products, aspects, comps, senti, price, brand, groups, source_eps, extra_senti=None):
        P, A = len(products), len(aspects)
        self.products, self.aspects = list(products), list(aspects)
        pi = {p: i for i, p in enumerate(products)}
        ai = {a: i for i, a in enumerate(aspects)}
        self.pi, self.ai = pi, ai
        self.X, self.xnames = design(products, price, brand)
        self.L = None
        if self.graph is not None and self.lam > 0:
            from phone_graph import laplacian
            self.L = torch.tensor(laplacian(self.products, self.graph), dtype=DT)
        groups = groups or {}

        def side(x):
            if isinstance(x, str) and x.startswith("group:"):
                mem = [pi[m] for m in groups.get(x[6:], []) if m in pi]
                return [(i, 1 / len(mem)) for i in mem] if mem else None
            return [(pi[x], 1.0)] if x in pi else None

        rows = []
        for c in comps:
            if c["aspect"] in ai:
                w, l = side(c["winner"]), side(c["loser"])
                if w and l:
                    eps = (source_eps or {}).get(c.get("source", "default"), c.get("eps", 0.0))
                    rows.append((w, l, ai[c["aspect"]], c.get("conf", 1.0), c.get("type", "better") == "equal", eps))
        C = len(rows)
        self.Wm = torch.zeros(C, P, dtype=DT); self.Lm = torch.zeros(C, P, dtype=DT)
        for k, (w, l, *_r) in enumerate(rows):
            for i, v in w: self.Wm[k, i] += v
            for i, v in l: self.Lm[k, i] += v
        self.ca = torch.tensor([r[2] for r in rows], dtype=torch.long)
        self.cc = torch.tensor([r[3] for r in rows], dtype=DT)
        self.ceq = torch.tensor([r[4] for r in rows], dtype=torch.bool)
        self.ceps = torch.tensor([r[5] for r in rows], dtype=DT)
        sp_, sa_, ss_, pos, neg = [], [], [], [], []
        self.sources = ["buyer"] + sorted(extra_senti or {})
        for si, src in enumerate(self.sources):
            for (p, a), d in (senti if src == "buyer" else extra_senti[src]).items():
                if p in pi and a in ai and d.get("pos", 0) + d.get("neg", 0) > 0:
                    sp_.append(pi[p]); sa_.append(ai[a]); ss_.append(si); pos.append(d["pos"]); neg.append(d["neg"])
        self.sp, self.sa = torch.tensor(sp_, dtype=torch.long), torch.tensor(sa_, dtype=torch.long)
        self.ss = torch.tensor(ss_, dtype=torch.long)
        self.pos, self.neg = torch.tensor(pos, dtype=DT), torch.tensor(neg, dtype=DT)
        return P, A, self.X.shape[1]

    # ------------------------------------------------------------------ model
    def _unpack(self):
        th, mu, c, g, lk, la, b = self.params
        gamma = torch.sigmoid(g)                                   # S×A, row 0 = buyers
        if not self.price_relative:
            gamma = torch.zeros_like(g)
        elif self.gamma_fixed is not None:
            gamma = torch.cat([torch.full_like(g[:1], float(self.gamma_fixed)), gamma[1:]])
        rows = [gamma[i:i + 1] if src not in self.anchor else torch.full_like(g[:1], float(self.anchor[src]))
                for i, src in enumerate(self.sources)]
        gamma = torch.cat(rows)
        kappa = torch.exp(lk) if self.loss_aversion else torch.ones((), dtype=DT)
        return th, mu, c, gamma, kappa, torch.exp(la), b

    def _nlp(self, theta=None):
        """Negative log posterior (theta can be overridden for the Laplace Hessian)."""
        th, mu, c, gamma, kappa, alpha, b = self._unpack()
        if theta is not None:
            th = theta
        ehat = self.X @ c.T if self.X.shape[1] else torch.zeros_like(th)          # P×A expectation
        loss = torch.zeros((), dtype=DT)
        if len(self.ca):
            thc = th.T[self.ca]
            dlt = (self.Wm * thc).sum(1) - (self.Lm * thc).sum(1)
            e = self.ceps
            llb = torch.where(e > 0, torch.logaddexp(torch.log1p(-e) + _ls(dlt), torch.log(e + 1e-12) + _ls(-dlt)), _ls(dlt))
            lle = 0.5 * (_ls(dlt) + _ls(-dlt))
            loss = loss - (self.cc * torch.where(self.ceq, lle, llb)).sum()
        if len(self.sp):
            d = th[self.sp, self.sa] - gamma[self.ss, self.sa] * ehat[self.sp, self.sa]
            v = _soft_value(d, kappa)
            eta = alpha[self.ss, self.sa] * v + b[self.ss, self.sa]
            loss = loss - (self.pos * _ls(eta) + self.neg * _ls(-eta)).sum()
        prior_mean = mu[:, None] + (ehat if self.hedonic_prior else 0.0)
        r = th - prior_mean
        quad = (r ** 2).sum() + (self.lam * (r * (self.L @ r)).sum() if self.L is not None else 0.0)
        loss = loss + quad / (2 * self.tau ** 2) + (mu ** 2).sum() / (2 * self.sigma_mu ** 2)
        loss = loss + (c ** 2).sum() / 2 + (self.params[3] ** 2).sum() / (2 * 1.5 ** 2)
        loss = loss + (self.params[4] ** 2) / (2 * 0.5 ** 2) + (self.params[5] ** 2).sum() / 2 + (b ** 2).sum() / 8
        return loss

    def fit(self, products, aspects, comps, senti, price=None, brand=None, groups=None, source_eps=None, iters=500,
            extra_senti=None):
        """extra_senti: {source: {(product, aspect): {"pos", "neg"}}} — further sentiment sources (e.g. expert articles)."""
        P, A, K = self._prep(products, aspects, comps, senti, price, brand, groups, source_eps, extra_senti)
        S = len(self.sources)
        z = lambda *s: torch.zeros(*s, dtype=DT, requires_grad=True)
        self.params = [z(P, A), z(P), z(A, K), z(S, A), torch.tensor(math.log(1.5), dtype=DT, requires_grad=True), z(S, A), z(S, A)]
        opt = torch.optim.LBFGS(self.params, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9)

        def closure():
            opt.zero_grad(); l = self._nlp(); l.backward(); return l
        opt.step(closure)
        self._laplace()
        return self

    def _laplace(self):
        """Gaussian approximation of p(θ | data, other params at MAP): Σ = H_θθ^{-1}."""
        th0 = self.params[0].detach().clone()
        f = lambda flat: self._nlp(flat.view_as(th0))
        H = torch.autograd.functional.hessian(f, th0.flatten())
        H = 0.5 * (H + H.T) + 1e-6 * torch.eye(H.shape[0], dtype=DT)
        self.mean = th0.numpy()
        self.cov = torch.linalg.inv(H).numpy()
        # Laplace log evidence with θ integrated out (other parameters at their MAP): used to choose γ by empirical Bayes
        with torch.no_grad():
            self.log_evidence = float(-self._nlp() - 0.5 * torch.linalg.slogdet(H)[1] + 0.5 * H.shape[0] * math.log(2 * math.pi))
            if self.L is not None:   # prior normaliser changes with λ: + ½·A·log det(I + λL), so evidences compare across λ
                I = torch.eye(self.L.shape[0], dtype=DT)
                self.log_evidence += 0.5 * len(self.aspects) * float(torch.linalg.slogdet(I + self.lam * self.L)[1])

    # ------------------------------------------------------------------ outputs
    def summary(self):
        _, _, c, gamma, kappa, alpha, b = self._unpack()
        c = c.detach().numpy()
        g, al = gamma.detach().numpy(), alpha.detach().numpy()
        return {"gamma(price-relativity)": dict(zip(self.aspects, np.round(g[0], 3))),
                "gamma_by_source": {s: dict(zip(self.aspects, np.round(g[i], 3))) for i, s in enumerate(self.sources)},
                "kappa(loss aversion)": round(float(kappa.detach()), 3),
                "alpha": dict(zip(self.aspects, np.round(al[0], 3))),
                "alpha_by_source": {s: dict(zip(self.aspects, np.round(al[i], 3))) for i, s in enumerate(self.sources)},
                "hedonic_coef": {a: dict(zip(self.xnames, np.round(c[i], 3))) for i, a in enumerate(self.aspects)}}

    def quality(self, aspect):
        a = self.ai[aspect]
        return {p: float(self.mean[i, a]) for p, i in self.pi.items()}

    def value_for_money(self, aspect):
        """θ − ê: quality above/below what price & brand predict."""
        a = self.ai[aspect]
        c = self.params[2].detach()
        ehat = (self.X @ c.T).numpy() if self.X.shape[1] else np.zeros_like(self.mean)
        return {p: float(self.mean[i, a] - ehat[i, a]) for p, i in self.pi.items()}

    def prob_better(self, p, q, aspect):
        a, A = self.ai[aspect], len(self.aspects)
        i, j = self.pi[p] * A + a, self.pi[q] * A + a
        m = self.mean.flatten()
        var = self.cov[i, i] + self.cov[j, j] - 2 * self.cov[i, j]
        return float(0.5 * (1 + math.erf((m[i] - m[j]) / math.sqrt(2 * max(var, 1e-12)))))

    def rank_intervals(self, aspect, n=2000, seed=0, level=0.9):
        rng = np.random.default_rng(seed)
        a, A = self.ai[aspect], len(self.aspects)
        idx = [self.pi[p] * A + a for p in self.products]
        S = rng.multivariate_normal(self.mean.flatten()[idx], self.cov[np.ix_(idx, idx)], size=n)
        ranks = (-S).argsort(1).argsort(1) + 1
        lo, hi = np.percentile(ranks, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
        med = np.median(ranks, 0)
        return {p: (int(lo[k]), int(med[k]), int(hi[k])) for k, p in enumerate(self.products)}


def heldout_comparison_ll(model, comps, aspect_filter=None):
    """Mean log-likelihood of held-out comparison directions under the fitted θ (entity-level only)."""
    ll, n = 0.0, 0
    for c in comps:
        if c["winner"] in model.pi and c["loser"] in model.pi and (aspect_filter is None or c["aspect"] == aspect_filter):
            if c["aspect"] not in model.ai or c.get("type", "better") == "equal":
                continue
            a = model.ai[c["aspect"]]
            d = model.mean[model.pi[c["winner"]], a] - model.mean[model.pi[c["loser"]], a]
            e = c.get("eps", 0.0)
            p = (1 - e) / (1 + math.exp(-d)) + e / (1 + math.exp(d))
            ll += math.log(max(p, 1e-12)); n += 1
    return ll / max(n, 1), n


MODEL_KW = ("tau", "sigma_mu", "hedonic_prior", "loss_aversion", "anchor", "graph", "lam")
FIT_KW = ("price", "brand", "groups", "source_eps", "extra_senti")


class EDRMixture:
    """Bayesian model average of EDR fits over a γ grid, weighted by their posterior probabilities (Laplace evidence).
    Ranking then does not depend on a single, weakly identified γ."""

    def __init__(self, fits, post):
        self.fits, self.post = fits, post
        any_fit = next(iter(fits.values()))
        self.products, self.aspects, self.pi, self.ai = any_fit.products, any_fit.aspects, any_fit.pi, any_fit.ai
        self.mean = sum(post[g] * fits[g].mean for g in fits)

    def quality(self, aspect):
        a = self.ai[aspect]
        return {p: float(self.mean[i, a]) for p, i in self.pi.items()}

    def value_for_money(self, aspect):
        """θ − ê averaged over the γ grid with the same weights as quality."""
        tot = sum(self.post.values())
        vals = {g: f.value_for_money(aspect) for g, f in self.fits.items()}
        return {p: float(sum(self.post[g] * vals[g][p] for g in self.fits) / tot) for p in self.pi}

    def gamma_posterior(self):
        return dict(self.post)

    def gamma_mean(self):
        """Posterior mean of the buyers' γ (keys are γ, or (model, γ) in a mixture over models)."""
        return float(sum((g[1] if isinstance(g, tuple) else g) * w for g, w in self.post.items()))

    def rank_intervals(self, aspect, n=2000, seed=0, level=0.9):
        rng = np.random.default_rng(seed)
        gs = list(self.fits)
        draws = rng.choice(len(gs), size=n, p=np.array([self.post[g] for g in gs]) / sum(self.post.values()))
        a, A = self.ai[aspect], len(self.aspects)
        idx = [self.pi[p] * A + a for p in self.products]
        S = np.vstack([rng.multivariate_normal(self.fits[gs[k]].mean.flatten()[idx], self.fits[gs[k]].cov[np.ix_(idx, idx)],
                                               size=int((draws == k).sum())) for k in range(len(gs)) if (draws == k).any()])
        ranks = (-S).argsort(1).argsort(1) + 1
        lo, hi = np.percentile(ranks, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
        med = np.median(ranks, 0)
        return {p: (int(lo[k]), int(med[k]), int(hi[k])) for k, p in enumerate(self.products)}

    def summary(self):
        s = self.fits[max(self.post, key=self.post.get)].summary()
        s["gamma_posterior_mean"] = round(self.gamma_mean(), 3)
        s["gamma_posterior"] = {str(k): v for k, v in self.post.items()}
        return s


def _fit_grid(products, aspects, comps, senti, grid, **fit_kw):
    fits = {}
    for g in grid:
        m = EDR(gamma=float(g), **{k: v for k, v in fit_kw.items() if k in MODEL_KW})
        fits[float(g)] = m.fit(products, aspects, comps, senti, **{k: v for k, v in fit_kw.items() if k in FIT_KW})
    le = np.array([fits[g].log_evidence for g in fits])
    post = np.exp(le - le.max()); post /= post.sum()
    return fits, dict(zip(fits, post.tolist()))


def select_gamma_evidence(products, aspects, comps, senti, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **fit_kw):
    """Choose γ by Laplace marginal likelihood (θ integrated out) on a grid — empirical Bayes. Needs no comparisons, so it
    also works in the sparse real-data regime. With a flat prior on the grid, normalised evidences are a posterior over γ.
    Returns (EDR fit at the most probable γ, that γ, {γ: posterior probability})."""
    fits, post = _fit_grid(products, aspects, comps, senti, grid, **fit_kw)
    best = max(post, key=post.get)
    return fits[best], best, post


def edr_bma(products, aspects, comps, senti, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **fit_kw):
    """EDR averaged over γ with posterior weights (see EDRMixture): ranking without committing to one weakly identified γ."""
    return EDRMixture(*_fit_grid(products, aspects, comps, senti, grid, **fit_kw))


class EDRPerAspect:
    """Per-aspect Bayesian model averaging: each aspect gets its own γ posterior (γ_a is per aspect in the model; a shared
    grid over all aspects jointly would need |grid|^A fits). Aspects are fitted separately, so the product effect μ_p is
    not shared across aspects in this estimator."""

    def __init__(self, mixtures):
        self.mix = mixtures
        self.aspects = list(mixtures)
        self.products = next(iter(mixtures.values())).products

    def quality(self, aspect):
        return self.mix[aspect].quality(aspect)

    def value_for_money(self, aspect):
        return self.mix[aspect].value_for_money(aspect)

    def rank_intervals(self, aspect, **kw):
        return self.mix[aspect].rank_intervals(aspect, **kw)

    def gamma_mean(self):
        return {a: round(m.gamma_mean(), 3) for a, m in self.mix.items()}

    def gamma_posterior(self):
        return {a: {str(g): round(w, 3) for g, w in m.gamma_posterior().items()} for a, m in self.mix.items()}

    def relevance(self):
        """Per-aspect source-relevance test (only for edr_ms_gated_per_aspect)."""
        return {a: getattr(m, "relevance", None) for a, m in self.mix.items()}

    def summary(self):
        out = {"hedonic_coef": {}, "gamma_posterior_mean": self.gamma_mean(), "gamma_posterior": self.gamma_posterior()}
        for a, m in self.mix.items():
            out["hedonic_coef"][a] = m.summary()["hedonic_coef"][a]
        return out


def edr_bma_per_aspect(products, aspects, comps, senti, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **fit_kw):
    mix = {}
    for a in aspects:
        kw = dict(fit_kw)
        if kw.get("extra_senti"):
            kw["extra_senti"] = {s: {k: v for k, v in d.items() if k[1] == a} for s, d in kw["extra_senti"].items()}
        mix[a] = edr_bma(products, [a], [c for c in comps if c["aspect"] == a], {k: v for k, v in senti.items() if k[1] == a},
                         grid=grid, **kw)
    return EDRPerAspect(mix)


def source_relevance(theta, counts, min_phones=3):
    """Does a second sentiment source measure the quality the buyers' model estimates?
    Binomial GLM of the source's positive share on z(θ̂_buyer) against an intercept-only model, over phones the source covers.
    The likelihood-ratio statistic is divided by the Pearson dispersion (mentions from one article are not independent) and
    turned into an approximate log Bayes factor with the Schwarz (BIC) penalty for the one extra slope, log BF ≈ (LR − log n) / 2,
    n = number of phones (the covariate varies only between phones; mentions within a phone are overdispersed). A non-positive slope means the source disagrees with the buyers: relevance weight 0.
    Returns {"weight": P(relevant | data) with prior odds 1, "slope", "lr", "log_bf", "phones", "mentions", "dispersion"}."""
    from scipy.optimize import minimize as _min
    rows = [(theta[p], v["pos"], v["pos"] + v["neg"]) for p, v in counts.items() if p in theta and v["pos"] + v["neg"] > 0]
    if len(rows) < min_phones:
        return {"weight": 0.0, "slope": None, "lr": None, "log_bf": None, "phones": len(rows), "mentions": int(sum(r[2] for r in rows)),
                "dispersion": None}
    t, k, n = (np.array(c, float) for c in zip(*rows))
    x = (t - t.mean()) / (t.std() or 1.0)
    ll = lambda eta: float((k * eta - n * np.logaddexp(0, eta)).sum())
    p0 = np.clip(k.sum() / n.sum(), 1e-6, 1 - 1e-6)
    ll0 = ll(np.full_like(k, np.log(p0 / (1 - p0))))
    res = _min(lambda b: -ll(b[0] + b[1] * x), np.array([np.log(p0 / (1 - p0)), 0.0]), method="BFGS")
    b0, b1 = res.x
    pr = 1 / (1 + np.exp(-(b0 + b1 * x)))
    phi = float(((k - n * pr) ** 2 / np.maximum(n * pr * (1 - pr), 1e-9)).sum() / max(len(k) - 2, 1))
    lr = max(2 * (-res.fun - ll0), 0.0) / max(phi, 1.0)
    log_bf = 0.5 * (lr - np.log(len(k)))      # effective sample size for the slope: phones (the covariate varies per phone)
    w = float(1 / (1 + np.exp(-log_bf))) if b1 > 0 else 0.0
    return {"weight": w, "slope": float(b1), "lr": float(lr), "log_bf": float(log_bf), "phones": len(rows),
            "mentions": int(n.sum()), "dispersion": phi}


def edr_ms_gated_per_aspect(products, aspects, comps, senti, extra_senti, anchor, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **fit_kw):
    """EDR-MS with a source-relevance gate, per aspect: Bayesian model average over
    {buyer-only EDR, EDR-MS} × γ grid. The weight of EDR-MS is the relevance probability of the second source
    (source_relevance on the buyer-only posterior mean θ); within each model, γ is weighted by its Laplace evidence.
    With one extra source only (the press)."""
    (src, extra), = extra_senti.items()
    mix = {}
    for a in aspects:
        ca, sa = [c for c in comps if c["aspect"] == a], {k: v for k, v in senti.items() if k[1] == a}
        ea = {k: v for k, v in extra.items() if k[1] == a}
        fb, pb = _fit_grid(products, [a], ca, sa, grid, **fit_kw)
        mb = EDRMixture(fb, pb)
        rel = source_relevance(mb.quality(a), {p: v for (p, _), v in ea.items()})
        fits = {("buyer", g): f for g, f in fb.items()}
        post = {("buyer", g): (1 - rel["weight"]) * w for g, w in pb.items()}
        if rel["weight"] > 0:
            fm, pm = _fit_grid(products, [a], ca, sa, grid, extra_senti={src: ea}, anchor=anchor, **fit_kw)
            fits.update({("ms", g): f for g, f in fm.items()})
            post.update({("ms", g): rel["weight"] * w for g, w in pm.items()})
        post = {k: v for k, v in post.items() if v > 0}
        mix[a] = EDRMixture({k: fits[k] for k in post}, post)
        mix[a].relevance = rel
    return EDRPerAspect(mix)


def usable_comparisons(comps, products, aspects):
    """Comparisons that can score γ on held-out data: both sides catalogue phones in the fit, a ranked aspect, not a tie
    (heldout_comparison_ll skips the rest)."""
    P, A = set(products), set(aspects)
    return [i for i, c in enumerate(comps) if c["winner"] in P and c["loser"] in P and c["aspect"] in A
            and c.get("type", "better") != "equal"]


def select_gamma(products, aspects, comps, senti, grid=(0.0, 0.25, 0.5, 0.75, 1.0), folds=5, seed=0, **fit_kw):
    """Choose the price-relativity γ by K-fold held-out comparison log-likelihood; refit on all data.
    Only usable comparisons (usable_comparisons) are held out. Comparisons from one article stay in one fold (they share a
    writer and often repeat a pair), and the score is the pooled log-likelihood over all held-out comparisons, so a fold
    counts by its number of scored comparisons and an empty fold counts for nothing.
    Returns (fitted EDR, chosen γ, {γ: mean held-out ll per comparison}); the fit carries .gamma_selection diagnostics."""
    rng = np.random.default_rng(seed)
    use = usable_comparisons(comps, products, aspects)
    arts = sorted({comps[i].get("url") or f"_row{i}" for i in use})
    rng.shuffle(arts)
    fold_of_art = {u: k % folds for k, u in enumerate(arts)}
    fold_of = {i: fold_of_art[comps[i].get("url") or f"_row{i}"] for i in use}
    scores, sizes = {}, [sum(1 for i in use if fold_of[i] == f) for f in range(folds)]
    for g in grid:
        tot, n = 0.0, 0
        for f in range(folds):
            if not sizes[f]:
                continue
            train = [c for i, c in enumerate(comps) if fold_of.get(i, -1) != f]
            test = [comps[i] for i in use if fold_of[i] == f]
            m = EDR(gamma=g, **{k: v for k, v in fit_kw.items() if k in MODEL_KW})
            m.fit(products, aspects, train, senti, **{k: v for k, v in fit_kw.items() if k in FIT_KW})
            ll, k = heldout_comparison_ll(m, test)
            tot += ll * k; n += k
        scores[g] = float(tot / max(n, 1))
    best = max(scores, key=scores.get)
    m = EDR(gamma=best, **{k: v for k, v in fit_kw.items() if k in MODEL_KW})
    m.fit(products, aspects, comps, senti, **{k: v for k, v in fit_kw.items() if k in FIT_KW})
    pairs = {tuple(sorted((comps[i]["winner"], comps[i]["loser"]))) + (comps[i]["aspect"],) for i in use}
    m.gamma_selection = {"usable": len(use), "articles": len(arts), "distinct_pairs": len(pairs), "fold_sizes": sizes,
                         "heldout_ll": {str(k): round(v, 4) for k, v in scores.items()}}
    return m, best, scores


def edr_joint_bma(products, aspects, comps, senti, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), lam_grid=None, graph=None, **fit_kw):
    """Joint EDR (all aspects in one fit, so the phone effect μ is shared) averaged over a shared γ, and over λ when a graph
    is given, with Laplace-evidence weights. Used when there are too few usable comparisons to choose γ on held-out data.
    Returns an EDRMixture keyed by γ, or by (λ, γ) with a graph; .lam_posterior is set with a graph."""
    fits = {}
    for lam in (lam_grid if graph is not None else (None,)):
        kw = dict(fit_kw, graph=graph, lam=float(lam)) if graph is not None else dict(fit_kw)
        for g in grid:
            m = EDR(gamma=float(g), **{k: v for k, v in kw.items() if k in MODEL_KW})
            m.fit(products, aspects, comps, senti, **{k: v for k, v in kw.items() if k in FIT_KW})
            fits[(float(lam), float(g)) if graph is not None else float(g)] = m
    le = np.array([m.log_evidence for m in fits.values()])
    post = np.exp(le - le.max()); post /= post.sum()
    mix = EDRMixture(fits, dict(zip(fits, post.tolist())))
    if graph is not None:
        lp = {}
        for (l, _), w in mix.post.items():
            lp[l] = lp.get(l, 0.0) + w
        mix.lam_posterior = lp
    return mix


def edr_graph(products, aspects, comps, senti, graph, lam_grid=(0.0, 1.0, 3.0, 10.0), gamma=None, **fit_kw):
    """EDR with the graph prior, averaged over λ with Laplace-evidence weights (λ = 0 is the independent prior, so the
    average falls back to plain EDR when the graph does not fit). gamma: fixed γ (float) or None → per λ, γ chosen by
    held-out comparisons (select_gamma; needs ≥ 15 entity comparisons). Returns an EDRMixture keyed by λ, with .gamma
    {λ: γ} and .lam_posterior."""
    fits, gam = {}, {}
    for lam in lam_grid:
        kw = dict(fit_kw, graph=graph, lam=float(lam))
        if gamma is None:
            m, g, _ = select_gamma(products, aspects, comps, senti, **kw)
        else:
            g = float(gamma)
            m = EDR(gamma=g, **{k: v for k, v in kw.items() if k in MODEL_KW})
            m.fit(products, aspects, comps, senti, **{k: v for k, v in kw.items() if k in FIT_KW})
        fits[float(lam)], gam[float(lam)] = m, g
    le = np.array([fits[l].log_evidence for l in fits])
    post = np.exp(le - le.max()); post /= post.sum()
    mix = EDRMixture(fits, dict(zip(fits, post.tolist())))
    mix.gamma, mix.lam_posterior = gam, dict(zip(fits, post.tolist()))
    mix.lam_mean = float(sum(l * w for l, w in mix.lam_posterior.items()))
    return mix


def edr_graph_bma_per_aspect(products, aspects, comps, senti, graph, lam_grid=(0.0, 1.0, 3.0, 10.0),
                             grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **fit_kw):
    """Sparse-comparison path of the graph prior: per aspect, a Bayesian model average over (λ, γ) with Laplace-evidence
    weights. Keys are (λ, γ), so gamma_mean() averages γ."""
    mix = {}
    for a in aspects:
        ca, sa = [c for c in comps if c["aspect"] == a], {k: v for k, v in senti.items() if k[1] == a}
        fits, le = {}, {}
        for lam in lam_grid:
            f, _ = _fit_grid(products, [a], ca, sa, grid, graph=graph, lam=float(lam), **fit_kw)
            for g, m in f.items():
                fits[(float(lam), g)] = m
        ev = np.array([m.log_evidence for m in fits.values()])
        post = np.exp(ev - ev.max()); post /= post.sum()
        mix[a] = EDRMixture(fits, dict(zip(fits, post.tolist())))
        lp = {}
        for (l, _), w in mix[a].post.items():
            lp[l] = lp.get(l, 0.0) + w
        mix[a].lam_posterior = lp
    out = EDRPerAspect(mix)
    out.lam_posterior = {a: m.lam_posterior for a, m in mix.items()}
    return out
