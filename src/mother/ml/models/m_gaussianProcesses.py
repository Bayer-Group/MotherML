from typing import Any, Optional

import numpy as np
import pandas as pd
from optuna.trial import Trial
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError

try:
    import gpytorch
    import torch
    import torch.nn as nn
    from gpytorch.distributions import base_distributions
    from gpytorch.likelihoods import _OneDimensionalLikelihood
    from skorch.probabilistic import ExactGPRegressor, GPRegressor
except ImportError as import_error:
    raise ExtrasDependencyImportError("gp", import_error) from import_error

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils


# Custom Censored (Tobit) likelihood for assay detection limits
class CensoredGaussianLikelihood(_OneDimensionalLikelihood):
    """
    Tobit / Censored Gaussian Likelihood for variational GPs.
    Targets are passed as 2-column-tensor [y_value, censor_flag]
    - censor_flag = 0: exact measurement (y=y_value)
    - censor_flag = 1: right-censored measurement (true y >= y_value, e.g. pIC50 reported as ">8")
    - censor_flag = -1: left-censored measurement (true y <= y_value, e.g. pIC50 reported as "<5")
    """

    def __init__(self, noise_constraint: Any = None) -> None:
        super().__init__()
        self.noise_covar = gpytorch.likelihoods.noise_models.HomoskedasticNoise(noise_constraint=noise_constraint)

    @property
    def noise(self) -> torch.Tensor:
        return self.noise_covar.noise

    @noise.setter
    def noise(self, value: torch.Tensor) -> None:
        self.noise_covar.initialize(noise=value)

    def forward(self, function_samples: torch.Tensor, **kwargs: Any) -> Any:
        return base_distributions.Normal(function_samples, self.noise.clamp_min(1e-6).sqrt())

    def expected_log_prob(self, target: torch.Tensor, input: Any, **kwargs: Any) -> torch.Tensor:
        # target shape (batch_size, 2) -> [y_val, censor_flag]
        y_val = target[..., 0]
        censor = target[..., 1]

        sigma = self.noise.clamp_min(1e-6).sqrt()

        # Gauss-Hermite quadrature over q(f) = N(mean, variance)
        def log_lik_fn(f_samples: torch.Tensor) -> torch.Tensor:
            dist = base_distributions.Normal(f_samples, sigma)
            # Exact: log p(y|f)
            log_pdf = dist.log_prob(y_val)
            # Left-censored (Y <= y_val): log Phi ((y_val-f)/sigma)
            log_cdf_left = torch.special.log_ndtr((y_val - f_samples) / sigma)
            # Right-censored (Y>= y_val): log(1-Phi((y_val-f)/sigma))
            log_sf_right = torch.special.log_ndtr((f_samples - y_val) / sigma)

            return torch.where(censor == 0, log_pdf, torch.where(censor < 0, log_cdf_left, log_sf_right))

        return self.quadrature(log_lik_fn, input)


# 2. Monotonic Tanh Warping Layer & Jacobian-Adjusted Exact MLL


class TanhWarping(nn.Module):
    """
    Monotonic parameteric warping z=g(y) = y+sum_k a_k*tanh(b_k*(y+c_k))
    with positive constraints on a_k and b_k to guarantee strict monotonicity.
    """

    def __init__(self, n_terms: int = 3) -> None:
        super().__init__()
        self.n_terms = n_terms
        self.raw_a = nn.Parameter(torch.full((n_terms,), -2.0))
        self.raw_b = nn.Parameter(torch.linspace(-0.5, 0.5, n_terms))
        self.raw_c = nn.Parameter(torch.linspace(-1.0, 1.0, n_terms))

    @property
    def a(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_a)

    @property
    def b(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_b)

    @property
    def c(self) -> torch.Tensor:
        return self.raw_c

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # y: (N,) -> returns warped z: (N,) and log|dz/dy|: (N,)
        y_exp = y.unsqueeze(-1)
        inner = self.b * (y_exp + self.c)
        tanh_val = torch.tanh(inner)
        z = y + (self.a * tanh_val).sum(dim=-1)

        # dz/dy = 1 + sum_k a_k*b_k * sech()^2(inner)
        sech2 = 1.0 - tanh_val**2
        dz_dy = 1.0 + (self.a * self.b * sech2).sum(dim=-1)
        log_jac = torch.log(dz_dy.clamp_min(1e-8))
        return z, log_jac

    @torch.no_grad()
    def inverse(self, z_target: torch.Tensor, n_iter: int = 30) -> torch.Tensor:
        """Newton-Raphson inversion to map latent GP predictions back to assay space."""
        y = z_target.clone()
        for _ in range(n_iter):
            z_curr, log_jac = self.forward(y)
            dz_dy = torch.exp(log_jac)
            y = y - (z_curr - z_target) / dz_dy
        return y


class WarpedExactMLL(gpytorch.mlls.ExactMarginalLogLikelihood):
    """Exact MLL + sum(log |dg(y)/dy|) for Warped Gaussian Processes."""

    def forward(self, function_dist: Any, target: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.model.warping is None:
            # No warping; use standard exact MLL
            return super().forward(function_dist, target, *args, **kwargs)

        z, log_jac = self.model.warping(target)
        mll = super().forward(function_dist, z, *args, **kwargs)
        return mll + log_jac.mean()


## Kernels and GP modules


class TanimotoKernel(gpytorch.kernels.Kernel):
    """Tanimoto kernel; inputs must be non-negative (binary or count fingerprints)."""

    is_stationary = False
    has_lengthscale = False

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params: Any) -> torch.Tensor:
        if diag:
            dot_diag = (x1 * x2).sum(dim=-1)
            return dot_diag / ((x1**2).sum(dim=-1) + (x2**2).sum(dim=-1) - dot_diag + 1e-8)
        dot_prod = torch.matmul(x1, x2.transpose(-1, -2))
        x1_sq = (x1**2).sum(dim=-1, keepdim=True)
        x2_sq = (x2**2).sum(dim=-1, keepdim=True).transpose(-1, -2)
        return dot_prod / (x1_sq + x2_sq - dot_prod + 1e-8)


def build_kernel(kernel_type: str = "tanimoto", ard_num_dims: Optional[int] = None) -> Any:
    if kernel_type == "tanimoto":
        base = TanimotoKernel()
    elif kernel_type == "rbf":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=ard_num_dims)
    elif kernel_type == "matern":
        base = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=ard_num_dims)
    else:
        raise ValueError(f"Unsupported kernel_type: {kernel_type}")
    return gpytorch.kernels.ScaleKernel(base)


class WarpedExactGPModule(gpytorch.models.ExactGP):
    def __init__(
        self, likelihood: Any, kernel_type: str = "tanimoto", ard_num_dims: Optional[int] = None, warp_terms: int = 3
    ) -> None:
        super().__init__(train_inputs=None, train_targets=None, likelihood=likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_kernel(kernel_type, ard_num_dims)
        self.warping = TanhWarping(n_terms=warp_terms) if warp_terms > 0 else None

    def forward(self, x: torch.Tensor) -> Any:
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class VariationalGPModule(gpytorch.models.ApproximateGP):
    def __init__(
        self, inducing_points: torch.Tensor, kernel_type: str = "tanimoto", ard_num_dims: Optional[int] = None
    ) -> None:
        q_dist = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, q_dist, learn_inducing_locations=True
        )
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_kernel(kernel_type, ard_num_dims)

    def forward(self, x: torch.Tensor) -> Any:
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def select_inducing_points(
    X: np.ndarray, m: int, method: str = "maxmin", fp_dim: Optional[Any] = None, seed: int = 42
) -> torch.Tensor:
    """
    Select m inducing points via MaxMin Tanimoto diversity or random subsampling.
    """
    if method not in ("maxmin", "random"):
        raise ValueError(f"Unsupported inducing_method: {method}")
    n = X.shape[0]
    m = min(m, n)
    rng = np.random.default_rng(seed)
    if method == "random" or m == n:
        return torch.tensor(X[rng.choice(n, size=m, replace=False)], dtype=torch.float32)

    X_fp = X[:, fp_dim] if fp_dim is not None else X
    norms_sq = np.sum(X_fp**2, axis=1)
    selected = [int(rng.integers(0, n))]
    min_dist = np.full(n, np.inf, dtype=np.float32)

    for _ in range(1, m):
        last = X_fp[selected[-1]]
        dot = X_fp @ last
        sim = dot / (norms_sq + norms_sq[selected[-1]] - dot + 1e-8)
        min_dist = np.minimum(min_dist, 1.0 - sim)
        selected.append(int(np.argmax(min_dist)))

    return torch.tensor(X[selected], dtype=torch.float32)


# Standalone Gaussian Process Regressor


class GaussianProcessesRegressorMother(RegressorMixin, BaseEstimator, AbstractMotherPipeline):
    """
    Skorch-backed Gaussian Process Regressor.
    Supports Exact GP, Warped Exact GP, and Variational GP(Gaussian, Censored, Student-t).
    A 2-D ``y`` with several columns fits one independent GP per target (not with ``likelihood_type="censored"``).
    """

    def __init__(
        self,
        approximate: bool = False,
        likelihood_type: str = "gaussian",
        warped: bool = False,
        warp_terms: int = 3,
        kernel_type: str = "tanimoto",
        use_ard: bool = False,
        loss_type: str = "mll",
        num_inducing: int = 128,
        inducing_method: str = "maxmin",
        standardize_y: bool = True,
        beta: float = 1.0,
        lr: float = 0.05,
        max_epochs: int = 100,
        batch_size: int = 64,
        callbacks: Optional[list] = None,
        device: Optional[str] = None,
        verbose: int = 0,
        random_state: int = 42,
    ) -> None:
        self.approximate = approximate
        self.likelihood_type = likelihood_type
        self.warped = warped
        self.warp_terms = warp_terms
        self.kernel_type = kernel_type
        self.use_ard = use_ard
        self.loss_type = loss_type
        self.num_inducing = num_inducing
        self.inducing_method = inducing_method
        self.standardize_y = standardize_y
        self.beta = beta
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.callbacks = callbacks
        self.device = device
        self.verbose = verbose
        self.random_state = random_state

    def _build_likelihood(self) -> Any:

        if self.likelihood_type == "gaussian":
            return gpytorch.likelihoods.GaussianLikelihood()
        elif self.likelihood_type == "censored":
            return CensoredGaussianLikelihood()
        elif self.likelihood_type == "student_t":
            return gpytorch.likelihoods.StudentTLikelihood()
        raise ValueError(f"Unsupported regression likelihood_type: {self.likelihood_type}")

    def _init_estimator(self, X: np.ndarray) -> Any:
        ard_dims = X.shape[1] if self.use_ard else None
        likelihood = self._build_likelihood()
        skorch_callbacks = self.callbacks if self.callbacks is not None else "disable"

        if self.warped and self.approximate:
            raise ValueError("warped=True is only supported with approximate=False")
        if self.warped and self.warp_terms <= 0:
            raise ValueError("warped=True requires warp_terms > 0")
        if self.use_ard and self.kernel_type == "tanimoto":
            raise ValueError("use_ard is not supported with the tanimoto kernel")

        if not self.approximate:
            if self.likelihood_type != "gaussian":
                raise ValueError("Censored and Student-t likelihoods require approximate=True")
            if self.loss_type != "mll":
                raise ValueError("Exact GP regression requires loss_type = 'mll'")
            criterion_cls = WarpedExactMLL if self.warped else gpytorch.mlls.ExactMarginalLogLikelihood
            return ExactGPRegressor(
                module=WarpedExactGPModule,
                module__kernel_type=self.kernel_type,
                module__ard_num_dims=ard_dims,
                module__warp_terms=self.warp_terms if self.warped else 0,
                likelihood=likelihood,
                criterion=criterion_cls,
                optimizer=torch.optim.Adam,
                lr=self.lr,
                max_epochs=self.max_epochs,
                batch_size=-1,
                train_split=None,
                callbacks=skorch_callbacks,
                device=self.device_,
                verbose=self.verbose,
            )

        inducing_points = select_inducing_points(
            X, self.num_inducing, method=self.inducing_method, seed=self.random_state
        )
        criterion_cls = (
            gpytorch.mlls.PredictiveLogLikelihood if self.loss_type == "pll" else gpytorch.mlls.VariationalELBO
        )
        return GPRegressor(
            module=VariationalGPModule,
            module__inducing_points=inducing_points,
            module__kernel_type=self.kernel_type,
            module__ard_num_dims=ard_dims,
            likelihood=likelihood,
            criterion=criterion_cls,
            criterion__num_data=X.shape[0],
            criterion__beta=self.beta,
            optimizer=torch.optim.Adam,
            lr=self.lr,
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            train_split=None,
            callbacks=skorch_callbacks,
            device=self.device_,
            verbose=self.verbose,
        )

    def fit(self, X: Any, y: Any, censor_flags: Any = None) -> "GaussianProcessesRegressorMother":
        torch.manual_seed(self.random_state)
        self.device_ = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]

        if self.kernel_type == "tanimoto" and X.min() < 0:
            raise ValueError("The tanimoto kernel requires non-negative features.")

        y_arr = np.asarray(y)
        if self.likelihood_type != "censored" and y_arr.ndim == 2 and y_arr.shape[1] > 1:
            self.models_ = [clone(self).fit(X, y_arr[:, i]) for i in range(y_arr.shape[1])]
            return self
        self.models_ = None

        if self.likelihood_type == "censored":
            if censor_flags is not None:
                y_val = np.asarray(y, dtype=np.float32).ravel()
                c_flag = np.asarray(censor_flags, dtype=np.float32).ravel()
            else:
                y_2d = np.asarray(y, dtype=np.float32)
                if y_2d.ndim != 2 or y_2d.shape[1] != 2:
                    raise ValueError("For censored likelihood pass y as (N,2) or provide censor_flags.")
                y_val, c_flag = y_2d[:, 0], y_2d[:, 1]
        else:
            y_val = np.asarray(y, dtype=np.float32).ravel()

        self.y_mean_ = float(np.mean(y_val)) if self.standardize_y else 0.0
        self.y_std_ = float(np.std(y_val) + 1e-8) if self.standardize_y else 1.0
        y_scaled = ((y_val - self.y_mean_) / self.y_std_).astype(np.float32)

        if self.likelihood_type == "censored":
            y_train = np.column_stack([y_scaled, c_flag]).astype(np.float32)
        else:
            y_train = y_scaled

        self._estimator_ = self._init_estimator(X)
        self._estimator_.fit(X, y_train)

        if self.warped:
            # skorch conditions on raw targets; swap in the warped ones for prediction
            with torch.no_grad():
                y_t = torch.tensor(y_scaled, dtype=torch.float32, device=self.device_)
                z_t, _ = self._estimator_.module_.warping(y_t)
                self._estimator_.module_.set_train_data(targets=z_t.detach(), strict=False)
        return self

    def _predict(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return mean, total std (original target units) and the share of variance that is observation noise."""
        check_is_fitted(self, "models_")
        if self.models_ is not None:
            parts = [m._predict(X) for m in self.models_]
            mean, std, noise_fraction = (np.column_stack(arrays) for arrays in zip(*parts))
            return mean, std, noise_fraction
        X = np.asarray(X, dtype=np.float32)
        means, variances = [], []
        for output in self._estimator_.forward_iter(X, training=False):
            posterior = output[0] if isinstance(output, tuple) else output
            mean, variance = posterior.mean.detach().cpu().numpy(), posterior.variance.detach().cpu().numpy()
            if mean.ndim == 2:
                # Non-Gaussian likelihoods return Monte Carlo samples along dim 0; apply the law of total variance.
                variance = variance.mean(axis=0) + mean.var(axis=0)
                mean = mean.mean(axis=0)
            means.append(mean)
            variances.append(variance)
        mean_raw, std_raw = np.concatenate(means), np.sqrt(np.concatenate(variances))
        noise_var = float(self._estimator_.likelihood_.noise.detach().mean())
        noise_fraction = np.clip(noise_var / np.square(std_raw), 0.0, 1.0)

        if self.warped:
            warp = self._estimator_.module_.warping
            z_t = torch.tensor(mean_raw, dtype=torch.float32, device=self.device_)
            s_t = torch.tensor(std_raw, dtype=torch.float32, device=self.device_)
            mean = warp.inverse(z_t).cpu().numpy() * self.y_std_ + self.y_mean_
            low = warp.inverse(z_t - s_t).cpu().numpy() * self.y_std_ + self.y_mean_
            high = warp.inverse(z_t + s_t).cpu().numpy() * self.y_std_ + self.y_mean_
            return mean, 0.5 * (high - low), noise_fraction
        return mean_raw * self.y_std_ + self.y_mean_, std_raw * self.y_std_, noise_fraction

    def predict(self, X: Any, return_std: bool = False) -> Any:
        mean, std, _ = self._predict(X)
        return (mean, std) if return_std else mean

    def predict_uncertainty(self, X: Any, uncertainty_for_opt: bool = False, **kwargs: Any) -> pd.DataFrame:
        """
        Predict with uncertainty as standard deviations. ``total_uncertainty`` is the predictive std of a new
        observation; ``data_uncertainty`` is its observation-noise part and ``knowledge_uncertainty`` the
        remaining latent-function part. A 2-D ``y`` in ``fit`` gives one independent GP per column and
        ``target_{i}_{field}`` columns; ``uncertainty_for_opt`` then returns the maximum over the targets.
        """
        mean, total, noise_fraction = self._predict(X)
        sections = {
            "pred": mean,
            "mean_predictions": mean,
            "knowledge_uncertainty": total * np.sqrt(1.0 - noise_fraction),
            "data_uncertainty": total * np.sqrt(noise_fraction),
            "total_uncertainty": total,
        }
        if mean.ndim == 2:
            sections = {
                f"target_{i}_{field}": values[:, i]
                for field, values in sections.items()
                for i in range(values.shape[1])
            }
        index = X.index if isinstance(X, pd.DataFrame) else None
        if uncertainty_for_opt:
            opt_total = np.max(total, axis=-1) if total.ndim == 2 else total
            return pd.DataFrame({"total_uncertainty": opt_total}, index=index)
        return pd.DataFrame(sections, index=index)

    def get_hyperparameter_space(self, X: Any, y: Any, trial: Trial, prefix: str = "") -> dict:
        # The tanimoto kernel is only defined for non-negative features.
        kernels = ["tanimoto", "rbf", "matern"] if np.min(np.asarray(X)) >= 0 else ["rbf", "matern"]
        return utils.add_prefix_to_dict_keys(
            {
                "kernel_type": trial.suggest_categorical(prefix + "kernel_type", kernels),
                "lr": trial.suggest_float(prefix + "lr", 1e-3, 2e-1, log=True),
            },
            prefix=prefix,
        )

    def default_parameters(self, prefix: str = "") -> dict:
        return utils.add_prefix_to_dict_keys({"kernel_type": "tanimoto", "lr": 0.05}, prefix=prefix)
