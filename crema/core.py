"""Exact rational model of score-centering + KL-to-EMA (CREMA-style) RL.

Self-formalised smallest model, inspired only by the abstract of
arXiv:2612.40955.  One token, K=3 actions, rewards r = (1, 3/4, 0).
Three policies: trainer p, (possibly stale) generator g that produces
the samples, and reference ref.  The expected logit-space gradient of
REINFORCE under generator sampling is

    plain:    v_a = g_a r_a - p_a E_g[r]
    centred:  v_a = g_a (r_a - E_g[r])          (p cancels exactly)

Score-centering therefore turns the expected drift into a constant
vector that does not know where the trainer currently is.  A penalty
towards the reference adds a restoring term.  The exact KL gradient is
transcendental, so the lab uses its second-order (Pearson chi-square)
surrogate, whose logit-space restoring term is -beta (p_a/ref_a - 1);
this keeps every quantity a Fraction and gives the fixed point in
closed form: an affine tilt of the reference by the generator's
action-values g_a (r_a - E_g[r]).  The asynchronous variant replaces
the fixed reference by an EMA of the trainer and refreshes the
generator periodically.

Trainer update: multiplicative weights w_a <- p_a (1 + eta v_a),
renormalised (linearised exponentiated gradient).  Iterating exact
Fractions makes denominators explode doubly fast once the drift
depends on p, so the simulated state is projected after every step
onto the rational grid of denominator GRID=10^4 (largest-remainder
rounding, deterministic); every analytic quantity (drifts, fixed
points, thresholds, estimator moments) is exact without projection,
and the projected dynamics are exact given the stated projection.
"""

GRID = 10_000


def quantise(p, grid=GRID):
    """Project a distribution onto the denominator-`grid` lattice."""
    scaled = [x * grid for x in p]
    base = [int(x) for x in scaled]              # floor, entries >= 0
    remainder = grid - sum(base)
    order = sorted(range(len(p)),
                   key=lambda a: scaled[a] - base[a], reverse=True)
    for a in order[:remainder]:
        base[a] += 1
    return tuple(F(x, grid) for x in base)

from fractions import Fraction as F

R = (F(1), F(3, 4), F(0))                 # rewards: best / mediocre / bad
G0 = (F(1, 10), F(4, 5), F(1, 10))        # stale generator: loves mediocre
P0 = (F(1, 3), F(1, 3), F(1, 3))          # trainer start
REF0 = (F(1, 3), F(1, 3), F(1, 3))        # reference start
K = 3
MODES = ("plain", "centered", "kl_only", "crema_fixed", "crema")


def norm(w):
    s = sum(w)
    return tuple(x / s for x in w)


def expected_reward(p, r=R):
    return sum(p[a] * r[a] for a in range(len(r)))


def advantage(g, r=R):
    eg = expected_reward(g, r)
    return tuple(r[a] - eg for a in range(len(r)))


def generator_action_value(g, r=R):
    """g_a * (r_a - E_g[r]): the centred drift, independent of p."""
    adv = advantage(g, r)
    return tuple(g[a] * adv[a] for a in range(len(r)))


def drift(p, g, ref, mode="crema", beta=F(1, 10), r=R):
    eg = expected_reward(g, r)
    if mode == "plain":
        return tuple(g[a] * r[a] - p[a] * eg for a in range(len(r)))
    if mode in ("centered", "crema_fixed", "crema"):
        v = list(generator_action_value(g, r))
    elif mode == "kl_only":
        v = [g[a] * r[a] - p[a] * eg for a in range(len(r))]
    else:
        raise ValueError(mode)
    if mode in ("kl_only", "crema_fixed", "crema"):
        v = [v[a] - beta * (p[a] / ref[a] - 1) for a in range(len(r))]
    return tuple(v)


def tv(p, q):
    return sum(abs(p[a] - q[a]) for a in range(len(p))) / 2


def simulate(mode="crema", steps=48, eta=F(1, 2), beta=F(1, 10),
             alpha=F(1, 20), refresh=None, lag=None, p_start=P0,
             g_start=G0, ref_start=REF0, r=R):
    """Run the exact dynamics.  refresh=G: generator := trainer every
    G steps.  lag=L: generator is the trainer delayed by L steps
    (queue seeded with the stale generator).  alpha: EMA rate of the
    reference (crema mode only; alpha=1 makes ref == p, penalty 0)."""
    p, ref, g = quantise(p_start), quantise(ref_start), tuple(g_start)
    queue = [g] * lag if lag else []
    collapse_step = None
    for t in range(steps):
        if refresh and t > 0 and t % refresh == 0:
            g = p
        gg = queue.pop(0) if lag else g
        v = drift(p, gg, ref, mode, beta, r)
        w = [p[a] * (1 + eta * v[a]) for a in range(len(r))]
        if min(w) <= 0:
            raise ValueError("non-positive multiplicative factor; lower eta")
        p = quantise(norm(w))
        if lag:
            queue.append(p)
        if mode == "crema":
            ref = quantise(norm([(1 - alpha) * ref[a] + alpha * p[a]
                                 for a in range(len(r))]))
        if collapse_step is None and max(p) > F(9, 10):
            collapse_step = t + 1
    return {"p": p, "ref": ref, "g": g, "reward": expected_reward(p, r),
            "p_max": max(p), "tv_ref": tv(p, ref),
            "collapse_step": collapse_step}


def plain_fixed_point(g=G0, r=R):
    """Plain REINFORCE equilibrium p_a proportional to g_a r_a."""
    return norm([g[a] * r[a] for a in range(len(r))])


def centred_kl_fixed_point(beta=F(1, 10), ref=REF0, g=G0, r=R):
    """Interior fixed point of centred drift + chi-square KL surrogate:
    p_a = ref_a (1 + (gA_a - c)/beta) with c = sum ref_a gA_a.
    Entries may go negative for small beta: then no interior fixed
    point exists and the dynamics run to the boundary."""
    ga = generator_action_value(g, r)
    c = sum(ref[a] * ga[a] for a in range(len(r)))
    p = tuple(ref[a] * (1 + (ga[a] - c) / beta) for a in range(len(r)))
    return p


def beta_threshold(ref=REF0, g=G0, r=R):
    """Smallest beta keeping the affine tilt strictly positive."""
    ga = generator_action_value(g, r)
    c = sum(ref[a] * ga[a] for a in range(len(r)))
    return max([c - ga[a] for a in range(len(r))] + [F(0)])


def onpolicy_gradient(p, r=R):
    ep = expected_reward(p, r)
    return tuple(p[a] * (r[a] - ep) for a in range(len(r)))


def estimator_moments(p, g, mode="centered", clip=None, r=R):
    """Mean vector and trace variance of the per-sample gradient
    estimator when samples come from the generator g.
    mode: plain | centered | ratio (importance ratio p_a/g_a clipped
    at `clip`; clip=None means unclipped)."""
    eg = expected_reward(g, r)
    samples = []
    for a in range(len(r)):
        base = [(F(1) if i == a else F(0)) - p[i] for i in range(len(r))]
        if mode == "plain":
            coef = r[a]
        elif mode == "centered":
            coef = r[a] - eg
        elif mode == "ratio":
            ratio = p[a] / g[a]
            if clip is not None:
                ratio = min(ratio, clip)
            coef = ratio * r[a]
        else:
            raise ValueError(mode)
        samples.append([coef * x for x in base])
    mean = tuple(sum(g[a] * samples[a][i] for a in range(len(r)))
                 for i in range(len(r)))
    var = sum(g[a] * sum((samples[a][i] - mean[i]) ** 2
                         for i in range(len(r))) for a in range(len(r)))
    target = onpolicy_gradient(p, r)
    bias2 = sum((mean[i] - target[i]) ** 2 for i in range(len(r)))
    return {"mean": mean, "trace_var": var, "bias2_vs_onpolicy": bias2}


def ratio_second_moment(p, g):
    """E_g[(p/g)^2] = 1 + chi-square(p || g): the variance inflation
    an unclipped importance ratio pays for trainer/generator mismatch."""
    return sum(p[a] ** 2 / g[a] for a in range(len(p)))


def sequence_metrics(p, ref, horizon, r=R):
    """IID tokens: all-best sequence probability, per-token reward,
    and how token-level divergence compounds over a sequence."""
    chi2 = sum((p[a] - ref[a]) ** 2 / ref[a] for a in range(len(r)))
    return {"success": p[0] ** horizon,
            "reward_per_token": expected_reward(p, r),
            "chi2_token": chi2,
            "chi2_sequence": (1 + chi2) ** horizon - 1,
            "tv_token": tv(p, ref)}


def census(alphas, betas, refreshes, steps=32, eta=F(1, 2)):
    """Grid over (EMA rate, KL strength, generator refresh period) for
    crema mode.  Returns per-cell results plus win/collapse counts."""
    cells = {}
    for alpha in alphas:
        for beta in betas:
            for refresh in refreshes:
                cells[(alpha, beta, refresh)] = simulate(
                    "crema", steps=steps, eta=eta, beta=beta,
                    alpha=alpha, refresh=refresh)
    best = max(cells.items(), key=lambda kv: kv[1]["reward"])
    collapsed = sum(1 for v in cells.values() if v["p_max"] > F(9, 10))
    return {"cells": cells, "best": best, "collapsed": collapsed,
            "total": len(cells)}
