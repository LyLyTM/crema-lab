import unittest
from fractions import Fraction as F

from crema.core import (
    G0, P0, REF0, advantage, beta_threshold, census,
    centred_kl_fixed_point, drift, estimator_moments, expected_reward,
    generator_action_value, onpolicy_gradient, plain_fixed_point,
    ratio_second_moment, sequence_metrics, simulate, tv,
)

R = (F(1), F(3, 4), F(0))


class TestDrift(unittest.TestCase):
    def test_generator_expectation_and_advantage(self):
        self.assertEqual(expected_reward(G0), F(7, 10))
        self.assertEqual(advantage(G0), (F(3, 10), F(1, 20), F(-7, 10)))

    def test_centred_drift_exact_values(self):
        self.assertEqual(generator_action_value(G0),
                         (F(3, 100), F(1, 25), F(-7, 100)))

    def test_centred_drift_argmax_is_mediocre_not_best(self):
        ga = generator_action_value(G0)
        self.assertEqual(max(range(3), key=lambda a: ga[a]), 1)

    def test_centred_drift_independent_of_trainer(self):
        for p in (P0, (F(9, 10), F(1, 20), F(1, 20)),
                  (F(1, 100), F(1, 100), F(49, 50))):
            self.assertEqual(drift(p, G0, REF0, "centered"),
                             generator_action_value(G0))

    def test_centred_drift_sums_to_zero(self):
        self.assertEqual(sum(generator_action_value(G0)), 0)

    def test_plain_drift_depends_on_trainer(self):
        self.assertNotEqual(drift(P0, G0, REF0, "plain"),
                            drift((F(9, 10), F(1, 20), F(1, 20)),
                                  G0, REF0, "plain"))

    def test_kl_term_zero_at_reference(self):
        self.assertEqual(drift(REF0, G0, REF0, "crema_fixed"),
                         generator_action_value(G0))

    def test_kl_term_restores_towards_reference(self):
        p = (F(3, 5), F(1, 5), F(1, 5))
        v = drift(p, G0, REF0, "crema_fixed", beta=F(1, 10))
        ga = generator_action_value(G0)
        self.assertLess(v[0], ga[0])       # over-represented: pushed down
        self.assertGreater(v[1], ga[1])    # under-represented: pushed up


class TestFixedPoints(unittest.TestCase):
    def test_plain_fixed_point(self):
        self.assertEqual(plain_fixed_point(), (F(1, 7), F(6, 7), F(0)))

    def test_plain_fixed_point_is_equilibrium(self):
        p = plain_fixed_point()
        v = drift(p, G0, REF0, "plain")
        self.assertTrue(all(x == 0 for x in v))

    def test_affine_tilt_default_beta(self):
        self.assertEqual(centred_kl_fixed_point(F(1, 10)),
                         (F(13, 30), F(7, 15), F(1, 10)))

    def test_affine_tilt_sums_to_one(self):
        for beta in (F(1, 20), F(1, 10), F(1, 2), F(2)):
            self.assertEqual(sum(centred_kl_fixed_point(beta)), 1)

    def test_affine_tilt_is_equilibrium(self):
        p = centred_kl_fixed_point(F(1, 10))
        v = drift(p, G0, REF0, "crema_fixed", beta=F(1, 10))
        self.assertTrue(all(x == v[0] for x in v))  # common shift only

    def test_beta_threshold(self):
        self.assertEqual(beta_threshold(), F(7, 100))
        self.assertEqual(min(centred_kl_fixed_point(F(7, 100))), 0)
        self.assertLess(min(centred_kl_fixed_point(F(1, 20))), 0)
        self.assertGreater(min(centred_kl_fixed_point(F(1, 10))), 0)

    def test_stronger_beta_stays_closer_to_reference(self):
        tvs = [tv(centred_kl_fixed_point(b), REF0)
               for b in (F(1, 10), F(1, 4), F(1, 2), F(2))]
        self.assertEqual(tvs, sorted(tvs, reverse=True))


class TestDynamics(unittest.TestCase):
    def test_simulate_normalised(self):
        for mode in ("plain", "centered", "kl_only", "crema_fixed",
                     "crema"):
            s = simulate(mode, steps=24)
            self.assertEqual(sum(s["p"]), 1)
            self.assertTrue(all(x > 0 for x in s["p"]))

    def test_alpha_one_ema_equals_centered(self):
        # ref tracks p exactly -> penalty identically zero
        a = simulate("crema", steps=24, alpha=F(1))
        b = simulate("centered", steps=24)
        self.assertEqual(a["p"], b["p"])

    def test_alpha_zero_ema_equals_fixed_reference(self):
        a = simulate("crema", steps=24, alpha=F(0))
        b = simulate("crema_fixed", steps=24)
        self.assertEqual(a["p"], b["p"])

    def test_refresh_beats_stale_generator(self):
        stale = simulate("crema", steps=48)
        fresh = simulate("crema", steps=48, refresh=10)
        self.assertGreater(fresh["reward"], stale["reward"])
        self.assertGreater(fresh["p"][0], stale["p"][0])

    def test_centered_eventually_concentrates_on_mediocre(self):
        s = simulate("centered", steps=48)
        self.assertGreater(s["p"][1], s["p"][0])
        self.assertGreater(s["p"][0], s["p"][2])

    def test_fixed_reference_bounds_tv(self):
        s = simulate("crema_fixed", steps=48)
        self.assertLess(s["tv_ref"], F(1, 5))

    def test_lag_simulation_runs_and_normalised(self):
        s = simulate("crema", steps=32, lag=5)
        self.assertEqual(sum(s["p"]), 1)


class TestEstimators(unittest.TestCase):
    def test_centered_mean_equals_drift(self):
        m = estimator_moments(P0, G0, "centered")
        self.assertEqual(m["mean"], generator_action_value(G0))

    def test_plain_mean_equals_plain_drift(self):
        m = estimator_moments(P0, G0, "plain")
        self.assertEqual(m["mean"], drift(P0, G0, REF0, "plain"))

    def test_centering_cuts_variance(self):
        plain = estimator_moments(P0, G0, "plain")["trace_var"]
        centred = estimator_moments(P0, G0, "centered")["trace_var"]
        self.assertLess(centred, plain / 4)

    def test_unclipped_ratio_unbiased_but_high_variance(self):
        m = estimator_moments(P0, G0, "ratio")
        self.assertEqual(m["mean"], onpolicy_gradient(P0))
        self.assertEqual(m["bias2_vs_onpolicy"], 0)
        self.assertGreater(m["trace_var"],
                           estimator_moments(P0, G0, "centered")["trace_var"] * 10)

    def test_clipping_trades_bias_for_variance(self):
        vars_ = [estimator_moments(P0, G0, "ratio", c)["trace_var"]
                 for c in (F(1, 2), F(1), F(2))]
        biases = [estimator_moments(P0, G0, "ratio", c)["bias2_vs_onpolicy"]
                  for c in (F(1, 2), F(1), F(2))]
        self.assertEqual(vars_, sorted(vars_))
        self.assertEqual(biases, sorted(biases, reverse=True))

    def test_ratio_second_moment_grows_with_mismatch(self):
        vals = [ratio_second_moment(p, G0) for p in (
            P0, (F(3, 5), F(3, 10), F(1, 10)),
            (F(9, 10), F(9, 100), F(1, 100)))]
        self.assertEqual(vals, sorted(vals))
        self.assertEqual(ratio_second_moment(G0, G0), 1)


class TestSequenceAndCensus(unittest.TestCase):
    def test_sequence_chi2_compounds(self):
        m1 = sequence_metrics(P0, G0, 1)
        m4 = sequence_metrics(P0, G0, 4)
        self.assertEqual(m4["chi2_sequence"],
                         (1 + m1["chi2_token"]) ** 4 - 1)
        self.assertEqual(m4["success"], P0[0] ** 4)

    def test_census_shape(self):
        cen = census([F(0), F(1)], [F(1, 10)], [None, 1], steps=16)
        self.assertEqual(cen["total"], 4)
        self.assertLessEqual(cen["collapsed"], 4)


if __name__ == "__main__":
    unittest.main()
