import numpy as np
import numpy.testing as npt
import pytest
from jaxtronomy.Sampling.Samplers.nuts import NUTS_Sampler


class TestNUTS(object):
    """Tests the NUTS sampler."""

    def _logL(self, x):
        # Minimum at x = 0.6
        return -np.sum((x - 0.6) ** 2)

    def setup_method(self):
        args_mean = np.array([0.7])
        args_sigma = np.array([0.2])
        args_lower = np.array([0.0])
        args_upper = np.array([0.9])
        args = (args_mean, args_sigma, args_lower, args_upper)
        self.minimizer = NUTS_Sampler(self._logL, *args)
        self.minimizer2 = NUTS_Sampler(
            self._logL, *args, use_bounded_distribution=False
        )
        self.args_mean = args_mean

    def test_run(self):
        samples, logL = self.minimizer.run(
            n_burn=200,
            n_run=1000,
            chains_per_batch=2,
            num_batches=1,
            init_strategy="mean",
            max_tree_depth=5,
            step_size=0.05,
            adapt_step_size=False,
            target_acceptance_prob=0.7,
            covariance_matrix=None,
            adapt_mass_matrix=True,
            rng_seed=42,
        )
        assert samples.shape[0] == len(logL)
        best_logL = np.max(logL)
        best_sample = samples[np.argmax(logL)]
        npt.assert_array_almost_equal(best_logL, 0, decimal=4)
        npt.assert_array_almost_equal(best_sample, [0.6], decimal=4)

        # wrong init strategy
        with pytest.raises(ValueError):
            samples, logL = self.minimizer.run(
                n_burn=200,
                n_run=1000,
                chains_per_batch=2,
                num_batches=1,
                init_strategy="wrong",
                max_tree_depth=5,
                step_size=0.05,
                adapt_step_size=False,
                target_acceptance_prob=0.7,
                covariance_matrix=None,
                adapt_mass_matrix=True,
                rng_seed=42,
            )

    def test_covariance_matrix_from_samples(self):
        samples, logL = self.minimizer2.run(
            n_burn=200,
            n_run=1000,
            chains_per_batch=2,
            num_batches=1,
            init_strategy="mean",
            max_tree_depth=5,
            step_size=0.05,
            adapt_step_size=False,
            target_acceptance_prob=0.7,
            covariance_matrix=None,
            adapt_mass_matrix=True,
            rng_seed=42,
        )
        cov = self.minimizer2.covariance_matrix_from_samples(samples)
        samples = np.asarray(samples).flatten()
        mean = np.mean(samples)
        var = np.sum((samples - mean) ** 2) / (len(samples) - 1)
        npt.assert_allclose(var, cov, atol=1e-8, rtol=1e-8)  # for one variable


if __name__ == "__main__":
    pytest.main()
