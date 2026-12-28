__author__ = "ahuang314"

from functools import partial
from jax import default_backend, devices, jit, numpy as jnp, random, vmap
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_sample, init_to_value
from numpyro.infer.util import unconstrain_fn


class NUTS_Sampler:
    """Posterior sampling using Numpyro's NUTS sampler.

    Parameter means, sigmas, and bounds are defined in the original paramater space called the
    "constrained space". Under the hood, Numpyro performs bijections to convert constrained space
    parameters into unconstrained space. Parameter sampling occurs in unconstrained space, and
    results are converted back into the original space. The type of bijection used depends on
    the support of the distribution. One can check which bijection corresponds to which constraint
    type in the Constraint Registry:
    https://num.pyro.ai/en/stable/_modules/numpyro/distributions/transforms.html

    One can also directly obtain the bijection used for specific choice of distribution.

    .. code-block:: python
        d = dist.TruncatedNormal(loc=0.0, scale=1.0, low=-5.0, high=5.0)
        transform = biject_to(d.support)
        print(d.support) # the support type of the distribution
        print(transform) # the transformation specific to the support type; maps from constrained to unconstrained space
        print(transform.inv) # the inverse; maps from unconstrained to constrained space

    Some errors that can cause chains to become stuck:
        1. Energy divergences if the likelihood changes too steeply for small changes in parameters. This requires
            adjusting parameter scaling or the custom likelihood (e.g. source_position_likelihood with too small of a sigma).
        2. Gradient divergences if the likelihood is not differentiable.
        3. NaNs can appear when converting from constrained space to unconstrained space if the parameters are outside of
            the supplied bounds.
    """

    def __init__(
        self,
        logL_func,
        args_mean,
        args_sigma,
        args_lower,
        args_upper,
        use_bounded_distribution=True,
    ):
        """
        :param logL_func: callable function, usually the logL function from the likelihood module
        :param args_mean: array of args, to be used as the mean of a normal distribution
            obtained by using Param.kwargs2args
        :param args_sigma: array of args, to be used as the std of a normal distribution
            obtained by using Param.kwargs2args
        :param args_lower: array of args, to be used as the lower bound of a normal distribution
            obtained by using Param.kwargs2args
        :param args_upper: array of args, to be used as the upper bound of a normal distribution
            obtained by using Param.kwargs2args
        :param use_bounded_distribution: bool, if True, uses a TruncatedNormal distribution for all parameters.
            If False, uses a Normal distribution instead. For a Normal distribution, the unconstrained space
            is identical to the constrained space. For a TruncatedNormal, the unconstrained space is mapped
            back to the constrained space by applying a sigmoid transformation (-infty, infty) -> (0, 1)
            followed by a linear transformation (0, 1) -> (lower_bound, upper_bound). Setting this to True
            is recommended if one wishes to enforce hard bounds in a differentiable manner.
        """
        if use_bounded_distribution:
            self.dist = dist.TruncatedNormal(
                args_mean, args_sigma, low=args_lower, high=args_upper
            )
        else:
            self.dist = dist.Normal(
                args_mean,
                args_sigma,
            )

        self.logL = logL_func
        self.num_param = len(args_mean)
        self.mean = args_mean

        self._unconstrain_fn = jit(
            vmap(
                partial(
                    unconstrain_fn,
                    model=self.model,
                    model_args=(),
                    model_kwargs={},
                ),
                in_axes=0,
            )
        )

    def model(self):
        """Defines the Numpyro model, including the prior distribution of all arguments
        and a custom likelihood function."""
        args = numpyro.sample("args", self.dist)
        logL = self.logL(args)
        numpyro.factor("_logL", logL)  # numpyro.factor sets a custom log likelihood
        numpyro.deterministic(
            "logL", logL
        )  # numpyro.deterministic allows logL values to be extracted for post-processing

    def run(
        self,
        n_burn,
        n_run,
        chains_per_batch,
        num_batches,
        init_strategy,
        max_tree_depth,
        step_size,
        adapt_step_size,
        target_acceptance_prob,
        covariance_matrix,
        adapt_mass_matrix,
        rng_seed,
    ):
        """Runs the NUTS sampler.

        :param n_burn: int, number of warmup iterations per chain
        :param n_run: int, number of post-warmup iterations per chain
        :param chains_per_batch: int, number of chains to run per batch.
            On CPU: Chains in each batch are parallelized over CPU threads, so this argument is equivalent to the number of threads to use.
            On single GPU: Chains on each batch are vectorized; adjust for optimal GPU usage.
        :param num_batches: int, number of batches of chains to run. Total num chains = chains_per_batch * num_batches
        :param init_strategy: string, determines how the initial starting points of the chains are generated. The options are:
            "mean" - All chains start at the mean of the distribution set at initialization
            "sample" - Chain starting points are sampled from the distribution set at initialization
        :param max_tree_depth: int, determines the maximum number of sites that are explored per iteration.
            A max tree depth of N means that each chain can explore 2^N - 1 candidate new positions.
        :param step_size: float, determines the step size in unconstrained space between two adjacent candidate sites
        :param adapt_step_size: bool, determines whether or not step size is adapted during warmup
        :param target_acceptance_prob: float between 0 and 1, only applies when step size adaptation is enabled. The sampler adapts
            the step size such that the ratio of viable candidate positions to explored positions converges towards the targeted acceptance.
            A higher targeted acceptance will result in a smaller step size.
        :param covariance_matrix: 2D array, pre-computed covariance matrix to set unconstrained space parameter scaling.
            For example, one can take a set of previous MCMC samples and call NUTS_Sampler.covariance_matrix_from_samples().
            If None, uses the identity matrix.
        :param adapt_mass_matrix: bool, determines whether the mass matrix is adapted during warm-up. Typically requires a
            very long warmup, otherwise the mass matrix may be adapted to a small part of the geometry not representative of
            the whole paramater space.
        :param rng_seed: integer rng seed
        :return: tuple(samples, logL).
            -samples: flattened array of all samples, with shape [total_samples, num_param] where the total
                number of samples is n_run * chains_per_batch * num_batches. Warmup samples are not included.
            -logL: the corresponding logL for all samples
        """

        chain_method = "vectorized"
        if default_backend() == "cpu":
            chain_method = "parallel"
            num_devices = len(devices(backend="cpu"))
            if num_devices < chains_per_batch:
                print(
                    f"Number of cpu devices {num_devices} is less than the desired chains per batch {chains_per_batch}. Automatically adjusting chain batch size to match the number of devices."
                )
                chains_per_batch = num_devices

        if chains_per_batch == 1:
            chain_method = "sequential"

        total_num_samples = n_run * num_batches * chains_per_batch
        samples = jnp.zeros((total_num_samples, self.num_param))
        logL = jnp.zeros(total_num_samples)

        key = random.key(rng_seed)

        if init_strategy == "mean":
            _init_strategy = init_to_value(values={"args": self.mean})
        elif init_strategy == "sample":
            _init_strategy = init_to_sample()
        else:
            raise ValueError(
                "Initialization strategy must be chosen from 'mean' or 'sample'."
            )

        kernel = NUTS(
            self.model,
            init_strategy=_init_strategy,
            max_tree_depth=max_tree_depth,
            step_size=step_size,
            adapt_step_size=adapt_step_size,
            inverse_mass_matrix=covariance_matrix,
            adapt_mass_matrix=adapt_mass_matrix,
            dense_mass=True,
            target_accept_prob=target_acceptance_prob,
        )

        mcmc = MCMC(
            kernel,
            num_warmup=n_burn,
            num_samples=n_run,
            num_chains=chains_per_batch,
            chain_method=chain_method,
        )

        for i in range(num_batches):
            key, subkey = random.split(key)
            mcmc.run(subkey)

            output = mcmc.get_samples(group_by_chain=False)
            i1 = i * n_run * chains_per_batch
            i2 = (i + 1) * n_run * chains_per_batch
            samples = samples.at[i1:i2].set(output["args"])
            logL = logL.at[i1:i2].set(output["logL"])

        return samples, logL

    @partial(jit, static_argnums=0)
    def covariance_matrix_from_samples(self, samples):
        """Takes a set of samples in constrained parameter space and converts to
        unconstrained space. Then computes covariance matrix.

        :param samples: samples from a previous MCMC run (can be flattened 2D array or
            unflattened 3D array)
        :return covariance_matrix: 2D array, covariance matrix of samples in
            unconstrained space
        """

        samples = jnp.array(samples)
        if samples.ndim == 3:
            samples = samples.reshape((-1, samples.shape[-1]))

        unconstrained_samples = self._unconstrain_fn(params={"args": samples})["args"]
        return jnp.cov(unconstrained_samples, rowvar=False)
