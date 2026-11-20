import numpy as np
import torch
import torch.nn as nn
import gpytorch
from gpytorch.likelihoods import _OneDimensionalLikelihood
from gpytorch.distributions import base_distributions
from sklearn.base import BaseEstimator
from skorch.probabilistic import ExactGPRegressor, GPRegressor, GPBinaryClassifier


# Custom Censored (Tobit) likelihood for assay detection limits
class CensoredGaussianLikelihood(_OneDimensionalLikelihood):
    """
    Tobit / Censored Gaussian Likelihood for variational GPs.
    Targets are passed as 2-column-tensor [y_value, censor_flag]
    - censor_flag = 0: exact measurement (y=y_value)
    - censor_flag = 1: right-censored measurement (y>=y_value e.g., pIC50 <=threshold)
    - censor_flag = -1: left-censored measurement (y<=y_value e.g., pIC50 >=threshold)
    """

    def __init__(self, noise_constraint=None):
        super().__init__()
        self.noise_covar = gpytorch.likelihoods.noise_models.HomoskedasticNoise(
            noise_constraint=noise_constraint
        )

    @property
    def noise(self):
        return self.noise_covar.noise

    @noise.setter
    def noise(self, value):
        return self.noise_covar.initialize(noise=value)

    def forward(self, function_samples, **kwargs):
        noise = self.noise_covar(shape=function_samples.shape)
        return base_distributions.Normal(function_samples, noise.sqrt())

    def expected_log_prob(self, target, input, **kwargs):
        #target shape (batch_size, 2) -> [y_val, censor_flag]
        y_val = target[...,0]
        censor = target[...,1]

        mean, variance = input.mean, input.variance
        noise = self.noise_covar(shape=mean.shape).clamp_min(1e-6)
        sigma = noise.sqrt()

        #Gauss-Hermite quadrature over q(f) = N(mean, variance)
        def log_lik_fn(f_samples):
            dist = base_distributions.Normal(f_samples, sigma)
            #Exact: log p(y|f)
            log_pdf = dist.log_prob(y_val)
            # Left-censored (Y <= y_val): log Phi ((y_val-f)/sigma)
            log_cdf_left = torch.special.log_ndtr((y_val-f_samples)/sigma)
            #Right-censored (Y>= y_val): log(1-Phi((y_val-f)/sigma))
            log_sf_right = torch.special.log_ndtr((f_samples-y_val)/sigma)

            return torch.where(
                censor == 0,
                log_pdf,
                torch.where(censor < 0, log_cdf_left, log_sf_right)
            )
        return self.quadrature(log_lik_fn, (mean, variance))


# 2. Monotonic Tanh Warping Layer & Jacobian-Adjusted Exact MLL

class TanhWarping(nn.Module):
    """
    Monotonic parameteric warping z=g(y) = y+sum_k a_k*tanh(b_k*(y+c_k))
    with positive constraints on a_k and b_k to guarantee strict monotonicity.
    """

    def __init__(self, n_terms: int = 3):
        super().__init__()
        self.n_terms = n_terms
        self.raw_a = nn.Parameter(torch.full((n_terms,), -2.0))
        self.raw_b = nn.Parameter(torch.linspace(-0.5, 0.5, n_terms))
        self.raw_c = nn.Parameter(torch.linspace(-1.0, 1.0, n_terms))

    @property
    def a(self):
        return torch.nn.functional.softplus(self.raw_a)

    @property
    def b(self):
        return torch.nn.functional.softplus(self.raw_b)

    @property
    def c(self):
        return self.raw_c

    def forward(self, y):
        # y: (N,) -> returns warped z: (N,) and log|dz/dy|: (N,)
        y_exp = y.unsqueeze(-1)
        inner = self.b * (y_exp + self.c)
        tanh_val = torch.tanh(inner)
        z = y + (self.a * tanh_val).sum(dim=-1)

        #dz/dy = 1 + sum_k a_k*b_k * sech()^2(inner)
        sech2 = 1.0 - tanh_val ** 2
        dz_dy = 1.0 + (self.a * self.b * sech2).sum(dim=-1)
        log_jac = torch.log(dz_dy.clamp_min(1e-8))
        return z, log_jac

    @torch.no_grad()
    def inverse(self, z_target, n_iter: int = 30):
        """ Newton-Raphson inversion to map latent GP predictions back to assay space. """
        y = z_target.clone()
        for _ in range(n_iter):
            z_curr, log_jac = self.forward(y)
            dz_dy = torch.exp(log_jac)
            y = y - (z_curr - z_target) / dz_dy
        return y

class WarpedExactML(gpytorch.mlls.ExactMarginalLogLikelihood):
    """ Exact MLL + sum(log |dg(y)/dy|) for Warped Gaussian Processes."""

    def forward(self, function_dist, target, *args, **kwargs):
        if self.model.warping is None:
            # No warping; use standard exact MLL
            return super().forward(function_dist, target, *args, **kwargs)

        z, log_jac = self.model.warping(target)
        # Update model's stored targets to warped targets for GP conditioning
        self.model.set_training_data(inputs=self.model.train_inputs[0], targets=z, strict=False)
        mll = super().forward(function_dist, z, *args, **kwargs)
        return mll + log_jac.mean()


## Kernels and GP modules

class TanimotoKernel(gpytorch.kernels.Kernel):
    is_stationary = False
    has_lengthscale = False

    def forward(self, x1, x2, diag=False, **params):
        if diag:
            return torch.ones(x1.shape[:-1], dtype=x1.dtype, device=x1.device)
        dot_prod = torch.matmul(x1, x2.transpose(-1, -2))
        x1_sq = (x1**2).sum(dim=-1, keepdim=True)
        x2_sq = (x2**2).sum(dim=-1, keepdim=True).transpose(-1, -2)
        return dot_prod / (x1_sq + x2_sq - dot_prod + 1e-8)


def build_kernel(kernel_type: str = 'tanimoto', ard_num_dims: int = None):
    if kernel_type == 'tanimoto':
        base = TanimotoKernel()
    elif kernel_type == 'rbf':
        base = gpytorch.kernels.RBFKernel(ard_num_dims=ard_num_dims)
    elif kernel_type == 'matern':
        base = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=ard_num_dims)
    else:
        raise ValueError(f'Unsupported kernel_type: {kernel_type}')
    return gpytorch.kernels.ScaleKernel(base)


class WarpedExactGPModule(gpytorch.models.ExactGP):
    def __init__(self, likelihood, kernel_type='tanimoto', ard_num_dims=None, warp_terms=3):
        super().__init__(train_inputs=None, train_targets=None, likelihood=likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_kernel(kernel_type, ard_num_dims)
        self.warping = TanhWarping(n_terms=warp_terms) if warp_terms > 0 else None

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )

class VariationalGPModule(gpytorch.models.ApproximateGP):

    def __init__(self, inducing_points, kernel_type='tanimoto', ard_num_dims=None):
        q_dist = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, q_dist, learn_inducing_locations=True
        )
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_kernel(kernel_type, ard_num_dims)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )






