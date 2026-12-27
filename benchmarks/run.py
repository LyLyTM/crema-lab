"""Benchmark tables for crema-lab (exact Fraction arithmetic).

Run: python3 -m benchmarks.run
Calibration: rewards (1, 3/4, 0), stale generator (1/10, 4/5, 1/10),
trainer/reference start uniform, eta=1/2, beta=1/10, alpha=1/20
unless a table says otherwise.
"""

from fractions import Fraction as F

from crema.core import (
    G0, P0, REF0, advantage, beta_threshold, census,
    centred_kl_fixed_point, drift, estimator_moments,
    generator_action_value, onpolicy_gradient, plain_fixed_point,
    ratio_second_moment, sequence_metrics, simulate,
)


def show(title, header, rows):
    print(f"\n== {title} ==")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(str(c) for c in row))


def num(x):
    if x is None:
        return "-"
    if abs(x) >= 10000 or (x != 0 and abs(x) < F(1, 10000)):
        return f"{float(x):.3e}"
    return f"{float(x):.4f}"


def dist(p):
    return "(" + ", ".join(num(x) for x in p) + ")"


def main():
    show("1. Centred drift is constant: g_a (r_a - E_g[r]), any trainer p",
         ["E_g[r]", "advantage", "drift gA", "argmax"],
         [(num(sum(G0[a] * (F(1), F(3, 4), F(0))[a] for a in range(3))),
           dist(advantage(G0)), dist(generator_action_value(G0)),
           "mediocre (r=3/4), not best (r=1)")])

    show("2. Five ablations, 48 steps, stale generator, no refresh",
         ["mode", "final p", "reward", "p_max", "TV(p,ref)"],
         [(mode, dist(s["p"]), num(s["reward"]), num(s["p_max"]),
           num(s["tv_ref"]))
          for mode in ("plain", "centered", "kl_only", "crema_fixed",
                       "crema")
          for s in [simulate(mode)]])

    show("3. Fixed points: plain p ~ g*r vs centred+KL affine tilt of ref",
         ["beta", "tilt p", "reward", "positive?"],
         [(str(beta), dist(centred_kl_fixed_point(beta)),
           num(sum(centred_kl_fixed_point(beta)[a] *
                   (F(1), F(3, 4), F(0))[a] for a in range(3))),
           min(centred_kl_fixed_point(beta)) > 0)
          for beta in (F(1, 20), F(7, 100), F(1, 10), F(1, 4), F(1, 2))])
    print("plain fixed point", dist(plain_fixed_point()),
          "| beta threshold for interior tilt", beta_threshold())

    show("4. EMA rate alpha (crema, beta=1/10, 48 steps, no refresh)",
         ["alpha", "final p", "reward", "TV(p,ref)"],
         [(str(alpha), dist(s["p"]), num(s["reward"]), num(s["tv_ref"]))
          for alpha in (F(0), F(1, 100), F(1, 20), F(1, 5), F(1, 2), F(1))
          for s in [simulate("crema", alpha=alpha)]])

    show("5. Generator refresh period G (crema, alpha=1/20, 48 steps)",
         ["G", "final p", "reward", "p_max"],
         [(str(g), dist(s["p"]), num(s["reward"]), num(s["p_max"]))
          for g in (None, 48, 20, 10, 5, 1)
          for s in [simulate("crema", refresh=g)]])

    show("6. Async lag L: generator = trainer delayed L steps (48 steps)",
         ["L", "final p", "reward"],
         [(str(lag), dist(s["p"]), num(s["reward"]))
          for lag in (1, 2, 5, 10, 20)
          for s in [simulate("crema", lag=lag)]])

    show("7. Per-sample gradient estimator under generator sampling (p uniform)",
         ["estimator", "mean", "trace var", "bias^2 vs on-policy"],
         [(name, dist(m["mean"]), num(m["trace_var"]),
           num(m["bias2_vs_onpolicy"]))
          for name, m in [
              ("plain", estimator_moments(P0, G0, "plain")),
              ("centered", estimator_moments(P0, G0, "centered")),
              ("ratio clip=1/2", estimator_moments(P0, G0, "ratio", F(1, 2))),
              ("ratio clip=1", estimator_moments(P0, G0, "ratio", F(1))),
              ("ratio clip=2", estimator_moments(P0, G0, "ratio", F(2))),
              ("ratio unclipped", estimator_moments(P0, G0, "ratio"))]])
    print("on-policy gradient", dist(onpolicy_gradient(P0)))

    show("8. Importance-ratio variance inflation as trainer leaves generator",
         ["trainer p", "max p/g", "E_g[(p/g)^2] = 1+chi2"],
         [(dist(p), num(max(p[a] / G0[a] for a in range(3))),
           num(ratio_second_moment(p, G0)))
          for p in (P0, (F(3, 5), F(3, 10), F(1, 10)),
                    (F(9, 10), F(9, 100), F(1, 100)),
                    (F(99, 100), F(9, 1000), F(1, 1000)))])

    cen = census([F(0), F(1, 20), F(1, 5), F(1)],
                 [F(1, 20), F(1, 10), F(1, 4)],
                 [None, 10, 1], steps=32)
    show("9. Census alpha x beta x refresh (36 cells, 32 steps)",
         ["best cell (alpha,beta,G)", "best reward", "collapsed p_max>9/10"],
         [((str(cen["best"][0][0]), str(cen["best"][0][1]),
            str(cen["best"][0][2])),
           num(cen["best"][1]["reward"]),
           f"{cen['collapsed']}/{cen['total']}")])
    for refresh in (None, 10, 1):
        row = [num(cen["cells"][(a, F(1, 10), refresh)]["reward"])
               for a in (F(0), F(1, 20), F(1, 5), F(1))]
        print(f"reward beta=1/10 G={refresh} alpha=0,1/20,1/5,1:", row)

    show("10. Long horizon 2000 steps: who collapses, and onto what",
         ["mode", "collapse step p_max>9/10", "final p", "reward"],
         [(name, s["collapse_step"], dist(s["p"]), num(s["reward"]))
          for name, kw in [("plain", {}), ("centered", {}),
                           ("crema_fixed", {}),
                           ("crema alpha=1/100", {"alpha": F(1, 100)}),
                           ("crema alpha=1/20", {"alpha": F(1, 20)}),
                           ("crema alpha=1/5", {"alpha": F(1, 5)}),
                           ("crema G=10", {"refresh": 10})]
          for s in [simulate(name.split()[0], steps=2000, **kw)]])

    s = simulate("crema", refresh=10)
    show("11. Sequence compounding (crema G=10 final p vs reference)",
         ["T", "P(all best)", "chi2 token", "chi2 sequence"],
         [(t, num(m["success"]), num(m["chi2_token"]),
           num(m["chi2_sequence"]))
          for t in (1, 2, 4, 8, 16)
          for m in [sequence_metrics(s["p"], REF0, t)]])


if __name__ == "__main__":
    main()
