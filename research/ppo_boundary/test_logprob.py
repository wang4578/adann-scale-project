"""CPU-only analytic and finite-difference checks of the changed action score."""
import math
import unittest

import torch
from logprob import clipped_normal_logprob, clipped_normal_terms


class LogprobTests(unittest.TestCase):
    def test_exact_normalized_mixed_measure(self):
        means = torch.tensor([.0, .17, .5, .86, 1.])[:, None]
        eps = 1e-6
        x = torch.linspace(eps, 1 - eps, 50001)[None]
        for sigma in (.10, .25):
            p0 = clipped_normal_terms(torch.zeros_like(means), means, sigma).exp()[:, 0]
            p1 = clipped_normal_terms(torch.ones_like(means), means, sigma).exp()[:, 0]
            middle = torch.trapezoid(clipped_normal_terms(x, means, sigma).exp(), x[0], dim=-1)
            torch.testing.assert_close(p0 + middle + p1, torch.ones_like(p0), atol=1e-5, rtol=0)

    def test_gradient_matches_independent_scipy_free_finite_difference(self):
        means = torch.tensor([.2, .7, .45], requires_grad=True)
        actions = torch.tensor([0., 1., .6])
        sigma = .18
        actual = clipped_normal_logprob(actions, means, sigma)
        actual.backward()

        def scalar(a, m):
            z = (a - m) / sigma
            if a == 0 or a == 1:
                tail_distance = m if a == 0 else 1 - m
                return math.log(.5 * math.erfc(tail_distance / (sigma * math.sqrt(2))))
            return -.5 * z * z - math.log(sigma * math.sqrt(2 * math.pi))

        h = 1e-5
        expect = [(scalar(float(a), float(m) + h) - scalar(float(a), float(m) - h)) / (2 * h)
                  for a, m in zip(actions, means.detach(), strict=True)]
        torch.testing.assert_close(means.grad, torch.tensor(expect), rtol=1e-5, atol=1e-5)
        self.assertLess(float(means.grad[0]), 0.)
        self.assertGreater(float(means.grad[1]), 0.)

    def test_interiors_match_release_and_boundaries_choose_their_own_measure(self):
        mean = torch.tensor([[.25, .47], [.36, .79]])
        sigma = .25
        a = torch.tensor([[.23, .25], [.61, .91]])
        release = torch.distributions.MultivariateNormal(mean, scale_tril=torch.eye(2) * sigma)
        torch.testing.assert_close(clipped_normal_logprob(a, mean, sigma), release.log_prob(a))
        a = torch.tensor([[0., 1.], [1., 0.]])
        self.assertTrue(torch.isfinite(clipped_normal_logprob(a, mean, sigma)).all())
        for row, m, s in zip(a, mean, clipped_normal_logprob(a, mean, sigma), strict=True):
            reference = sum(math.log(.5 * math.erfc((float(x) if v == 0 else 1 - float(x)) / (sigma * math.sqrt(2))))
                            for v, x in zip(row, m, strict=True))
            self.assertAlmostEqual(float(s), reference, places=5)
        self.assertTrue(torch.all(clipped_normal_logprob(a, mean, sigma) < release.log_prob(a)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
