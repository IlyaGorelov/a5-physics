"""Независимые проверки задачи A5. Запуск: python -m unittest -v."""
import math
import unittest

from model import (BASE, CAPACITY, R, STAGES, Setup, amplification, apparent,
                   exact, simulate, threshold)


class ModelTests(unittest.TestCase):
    def test_piecewise_reference(self):
        for mode in CAPACITY:
            for profile in ("constant", "cosine"):
                points = simulate(mode, profile=profile)
                error = max(abs(pt.temperature - BASE.ambient -
                                exact(pt.t, mode, profile=profile)) for pt in points)
                self.assertLess(error / 40, 1e-9)
                self.assertAlmostEqual(points[-1].heat, 120, places=10)

    def test_switch_between_grid_nodes(self):
        for method in STAGES:
            points = simulate("V", method, step=7., duration=60.3, end=78.)
            at_switch, = [pt for pt in points if pt.t == 60.3]
            self.assertAlmostEqual(at_switch.heat, 120.6)
            self.assertEqual(points[-1].heat, at_switch.heat)
            self.assertEqual(points[-1].t, 78.)
            self.assertLess(points[-1].temperature, at_switch.temperature)

    def test_no_loss(self):
        s = Setup(k=0)
        for mode in CAPACITY:
            for method in STAGES:
                for profile in ("constant", "cosine"):
                    data = simulate(mode, method, profile=profile, setup=s)
                    pt = data[-1]
                    self.assertEqual(pt.loss, 0)
                    self.assertAlmostEqual(pt.temperature, 300 + 120/s.capacity(mode))
                    self.assertEqual(data[240].temperature, pt.temperature)
                    self.assertAlmostEqual(apparent(pt.temperature-300, pt.heat, s),
                                           CAPACITY[mode])
                    if method == "rk4":
                        for row in data:
                            self.assertAlmostEqual(row.temperature-300,
                                                   exact(row.t, mode, profile=profile, setup=s),
                                                   delta=1e-8)

    def test_first_law_and_state_equation(self):
        for mode in CAPACITY:
            for method in STAGES:
                for profile in ("constant", "cosine"):
                    for pt in simulate(mode, method, step=1.7, profile=profile):
                        rise = pt.temperature-BASE.ambient
                        net = pt.heat-pt.loss
                        self.assertAlmostEqual(pt.pressure*pt.volume, BASE.n*R*pt.temperature)
                        self.assertAlmostEqual(pt.work, BASE.pressure*(pt.volume-BASE.volume))
                        self.assertLess(abs(BASE.capacity("V")*rise + pt.work - net)/120, 1e-11)
                        self.assertLess(abs(BASE.capacity(mode)*rise - net)/120, 1e-11)

    def test_threshold(self):
        for mode in CAPACITY:
            c = BASE.capacity(mode)
            for k in (0., 0.05):
                ref = 10*c if k == 0 else c*math.log(2)/k
                answer = threshold(mode, setup=Setup(k=k))
                self.assertTrue(ref <= answer <= ref+1e-7)
            self.assertIsNone(threshold(mode, setup=Setup(k=0.1)))
            self.assertIsNone(threshold(mode, setup=Setup(k=0.11)))
            self.assertIsNone(threshold(mode, hi=50))
            self.assertEqual(threshold(mode, lo=80), 80)
            s = Setup(k=0, power=c)
            self.assertEqual(threshold(mode, hi=20, setup=s), 20)
            self.assertEqual(threshold(mode, lo=20, setup=s), 20)

    def test_convergence(self):
        for mode in CAPACITY:
            for method in STAGES:
                errors = [max(abs(pt.temperature-300-exact(pt.t, mode))
                              for pt in simulate(mode, method, step=h)) for h in (2., 1.)]
                order = math.log2(errors[0]/errors[1])
                self.assertAlmostEqual(order, 4 if method == "rk4" else 1, delta=0.06)

    def test_stability(self):
        for method in STAGES:
            for z in (0.5, 1.5, 2.5, 3., 5.):
                h = z*BASE.capacity("V")/BASE.k
                pt = simulate("V", method, step=h, duration=h, end=h)[1]
                self.assertAlmostEqual(1-(pt.temperature-300)/40, amplification(method, z))
                self.assertEqual(abs(amplification(method, z)) < 1,
                                 method == "implicit" or z < (2.785 if method == "rk4" else 2))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            apparent(0, 120)
        with self.assertRaises(ValueError):
            simulate("V", step=0)
        with self.assertRaises(ValueError):
            threshold("p", lo=2, hi=1)
