"""PyTorch implementation of scikit-learn's MLPClassifier with GPU acceleration."""

from __future__ import annotations

import math
import warnings
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLPModule(nn.Module):
    """Internal PyTorch multi-layer perceptron architecture.

    Constructs fully connected hidden layers followed by an output projection layer,
    initialized using scikit-learn's Glorot/Xavier uniform scaling rule.

    Args:
        layer_sizes: Sequence of layer widths `[n_features, *hidden_layers, n_outputs]`.
        activation: Hidden layer activation name ('identity', 'logistic', 'tanh', 'relu').
    """

    def __init__(self, layer_sizes: Sequence[int], activation: str) -> None:
        super().__init__()
        self.activation_name = activation
        self.linear_layers = nn.ModuleList(
            [
                nn.Linear(layer_sizes[i], layer_sizes[i + 1])
                for i in range(len(layer_sizes) - 1)
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights and biases following sklearn.neural_network._init_coef."""
        # Scikit-learn uses factor=2.0 for logistic activation and 6.0 for all others
        factor = 2.0 if self.activation_name == "logistic" else 6.0
        for idx, layer in enumerate(self.linear_layers):
            fan_in, fan_out = layer.in_features, layer.out_features
            # Output layer uses factor=2.0 if binary/logistic or 6.0 otherwise;
            # keeping consistent Glorot uniform bounds per layer.
            layer_factor = factor if idx < len(self.linear_layers) - 1 else 6.0
            bound = math.sqrt(layer_factor / (fan_in + fan_out))
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.uniform_(layer.bias, -bound, bound)

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the configured hidden layer activation function."""
        if self.activation_name == "relu":
            return F.relu(x)
        if self.activation_name == "tanh":
            return torch.tanh(x)
        if self.activation_name == "logistic":
            return torch.sigmoid(x)
        if self.activation_name == "identity":
            return x
        raise ValueError(f"Unsupported activation: {self.activation_name!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw output logits (before sigmoid/softmax)."""
        for layer in self.linear_layers[:-1]:
            x = self._apply_activation(layer(x))
        return self.linear_layers[-1](x)


class TorchMLPClassifier:
    """Multi-layer Perceptron classifier in PyTorch mirroring sklearn's MLPClassifier.

    Optimizes log-loss using L-BFGS, SGD, or Adam, with optional GPU acceleration.
    Supports binary, multiclass, and multilabel (2D binary indicator) classification.

    Args:
        hidden_layer_sizes: Tuple specifying the number of neurons in each hidden layer.
        activation: Activation function for hidden layers.
            One of {'identity', 'logistic', 'tanh', 'relu'}.
        solver: Optimizer for weight updates. One of {'lbfgs', 'sgd', 'adam'}.
        alpha: Strength of the L2 regularization term (applied to weights only).
        batch_size: Size of minibatches for stochastic optimizers.
            If 'auto', set to `min(200, n_samples)`.
        learning_rate: Learning rate schedule for weight updates (used only when
            `solver='sgd'`). One of {'constant', 'invscaling', 'adaptive'}.
        learning_rate_init: Initial learning rate for 'sgd' and 'adam'.
        power_t: Exponent for inverse scaling learning rate (`solver='sgd'`).
        max_iter: Maximum number of epochs ('sgd', 'adam') or iterations ('lbfgs').
        shuffle: Whether to shuffle samples in each epoch ('sgd', 'adam').
        random_state: Seed for reproducible weight initialization and shuffling.
        tol: Optimization tolerance for stopping and adaptive LR reduction.
        verbose: Whether to print progress messages to stdout.
        warm_start: If True, reuse the solution of the previous `fit` call.
        momentum: Momentum for gradient descent update (`solver='sgd'`).
        nesterovs_momentum: Whether to use Nesterov's momentum (`solver='sgd'`).
        early_stopping: Whether to hold out a validation split for early stopping
            ('sgd' and 'adam' only).
        validation_fraction: Proportion of training data reserved for early stopping.
        beta_1: Exponential decay rate for 1st moment vector in Adam.
        beta_2: Exponential decay rate for 2nd moment vector in Adam.
        epsilon: Numerical stability constant in Adam.
        n_iter_no_change: Maximum epochs without improvement >= `tol` before stopping
            (or decreasing LR when `learning_rate='adaptive'`).
        max_fun: Maximum number of loss function evaluations (`solver='lbfgs'`).
        device: Torch device ('cuda', 'mps', 'cpu', or `torch.device`). If None,
            automatically selects CUDA, then MPS, then CPU.
        dtype: Floating-point precision for tensors (defaults to `torch.float32`).
    """

    def __init__(
        self,
        hidden_layer_sizes: Union[int, Sequence[int]] = (100,),
        activation: str = "relu",
        *,
        solver: str = "adam",
        alpha: float = 0.0001,
        batch_size: Union[int, str] = "auto",
        learning_rate: str = "constant",
        learning_rate_init: float = 0.001,
        power_t: float = 0.5,
        max_iter: int = 200,
        shuffle: bool = True,
        random_state: Optional[int] = None,
        tol: float = 1e-4,
        verbose: bool = False,
        warm_start: bool = False,
        momentum: float = 0.9,
        nesterovs_momentum: bool = True,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        n_iter_no_change: int = 10,
        max_fun: int = 15000,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.power_t = power_t
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state
        self.tol = tol
        self.verbose = verbose
        self.warm_start = warm_start
        self.momentum = momentum
        self.nesterovs_momentum = nesterovs_momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.n_iter_no_change = n_iter_no_change
        self.max_fun = max_fun
        self.dtype = dtype

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Fitted state placeholders
        self._model: Optional[_MLPModule] = None
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self._is_fitted: bool = False
        self._is_multilabel: bool = False
        self._class_to_idx: dict[Any, int] = {}
        self._best_state_dict: Optional[dict[str, torch.Tensor]] = None
        self._no_improvement_count: int = 0
        self._current_lr: float = learning_rate_init

        # Scikit-learn compatible fitted attributes
        self.classes_: Optional[np.ndarray] = None
        self.loss_: Optional[float] = None
        self.best_loss_: Optional[float] = None
        self.loss_curve_: List[float] = []
        self.validation_scores_: Optional[List[float]] = None
        self.best_validation_score_: Optional[float] = None
        self.t_: int = 0
        self.n_features_in_: Optional[int] = None
        self.n_iter_: int = 0
        self.n_layers_: Optional[int] = None
        self.n_outputs_: Optional[int] = None
        self.out_activation_: Optional[str] = None

    @property
    def coefs_(self) -> List[np.ndarray]:
        """Weight matrices in sklearn shape `(n_in, n_out)` for each layer."""
        self._check_is_fitted()
        assert self._model is not None
        return [
            layer.weight.detach().cpu().numpy().T.copy()
            for layer in self._model.linear_layers
        ]

    @property
    def intercepts_(self) -> List[np.ndarray]:
        """Bias vectors of shape `(n_out,)` for each layer."""
        self._check_is_fitted()
        assert self._model is not None
        return [
            layer.bias.detach().cpu().numpy().copy()
            for layer in self._model.linear_layers
        ]

    def _validate_hyperparameters(self) -> Tuple[int, ...]:
        """Validate initialization parameters and return normalized hidden layer sizes."""
        if isinstance(self.hidden_layer_sizes, int):
            hidden_sizes = (self.hidden_layer_sizes,)
        else:
            hidden_sizes = tuple(int(h) for h in self.hidden_layer_sizes)
        if any(h <= 0 for h in hidden_sizes):
            raise ValueError("hidden_layer_sizes must contain positive integers.")

        if self.activation not in {"identity", "logistic", "tanh", "relu"}:
            raise ValueError(f"Invalid activation: {self.activation!r}")
        if self.solver not in {"lbfgs", "sgd", "adam"}:
            raise ValueError(f"Invalid solver: {self.solver!r}")
        if self.learning_rate not in {"constant", "invscaling", "adaptive"}:
            raise ValueError(f"Invalid learning_rate: {self.learning_rate!r}")
        if self.alpha < 0.0:
            raise ValueError("alpha must be >= 0.")
        if self.learning_rate_init <= 0.0:
            raise ValueError("learning_rate_init must be > 0.")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0.")
        if not (0.0 <= self.momentum <= 1.0):
            raise ValueError("momentum must be in [0, 1].")
        if not (0.0 < self.validation_fraction < 1.0):
            raise ValueError("validation_fraction must be in (0, 1).")
        if not (0.0 <= self.beta_1 < 1.0) or not (0.0 <= self.beta_2 < 1.0):
            raise ValueError("beta_1 and beta_2 must be in [0, 1).")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be > 0.")
        if self.n_iter_no_change <= 0:
            raise ValueError("n_iter_no_change must be > 0.")
        if self.batch_size != "auto" and (
            not isinstance(self.batch_size, int) or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be 'auto' or a positive integer.")

        return hidden_sizes

    def _seed_everything(self) -> np.random.RandomState:
        """Seed PyTorch and return a NumPy RandomState for reproducible runs."""
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_state)
            return np.random.RandomState(self.random_state)
        return np.random.RandomState()

    @staticmethod
    def _to_numpy(arr: Any) -> np.ndarray:
        """Convert array-like or torch.Tensor inputs to a NumPy array."""
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def _check_is_fitted(self) -> None:
        """Raise an error if the estimator has not been fitted yet."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "This TorchMLPClassifier instance is not fitted yet. "
                "Call 'fit' or 'partial_fit' before using this estimator."
            )

    def _encode_targets(
        self, y: np.ndarray, classes: Optional[np.ndarray] = None, init: bool = True
    ) -> torch.Tensor:
        """Encode raw target labels into tensors matching the output activation."""
        # Squeeze (n_samples, 1) targets to 1D to match sklearn convention
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()

        if init:
            if y.ndim == 2:
                self._is_multilabel = True
                self.n_outputs_ = y.shape[1]
                self.classes_ = np.arange(self.n_outputs_)
                self.out_activation_ = "logistic"
            elif y.ndim == 1:
                self._is_multilabel = False
                self.classes_ = (
                    np.unique(classes) if classes is not None else np.unique(y)
                )
                if len(self.classes_) < 2:
                    raise ValueError(
                        "The number of classes must be at least 2; "
                        f"got {len(self.classes_)}."
                    )
                self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
                if len(self.classes_) == 2:
                    self.n_outputs_ = 1
                    self.out_activation_ = "logistic"
                else:
                    self.n_outputs_ = len(self.classes_)
                    self.out_activation_ = "softmax"
            else:
                raise ValueError(f"Expected 1D or 2D target array, got shape {y.shape}.")

        if self._is_multilabel:
            return torch.tensor(y, dtype=self.dtype)

        try:
            indices = np.array([self._class_to_idx[val] for val in y], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown class label encountered: {exc}") from exc

        if self.out_activation_ == "logistic":
            return torch.tensor(indices, dtype=self.dtype).unsqueeze(1)
        return torch.tensor(indices, dtype=torch.long)

    def _build_model_and_optimizer(self, n_features: int, hidden_sizes: Tuple[int, ...]) -> None:
        """Instantiate the neural network and optimizer."""
        assert self.n_outputs_ is not None
        layer_sizes = [n_features, *hidden_sizes, self.n_outputs_]
        self.n_features_in_ = n_features
        self.n_layers_ = len(layer_sizes)

        self._model = _MLPModule(layer_sizes, self.activation).to(
            device=self.device, dtype=self.dtype
        )
        self._current_lr = self.learning_rate_init
        self._optimizer = self._create_optimizer()

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create the PyTorch optimizer corresponding to `self.solver`."""
        assert self._model is not None
        params = self._model.parameters()

        if self.solver == "adam":
            return torch.optim.Adam(
                params,
                lr=self.learning_rate_init,
                betas=(self.beta_1, self.beta_2),
                eps=self.epsilon,
            )
        if self.solver == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.learning_rate_init,
                momentum=self.momentum,
                nesterov=(self.nesterovs_momentum and self.momentum > 0.0),
            )
        if self.solver == "lbfgs":
            return torch.optim.LBFGS(
                params,
                lr=1.0,
                max_iter=self.max_iter,
                max_eval=self.max_fun,
                tolerance_grad=self.tol,
                tolerance_change=self.tol,
                history_size=10,
                line_search_fn="strong_wolfe",
            )
        raise ValueError(f"Unsupported solver: {self.solver!r}")

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss plus sklearn's L2 weight penalty.

        Sklearn applies L2 regularization exclusively to weight matrices (not biases)
        scaled by `0.5 * alpha / batch_size`.
        """
        assert self._model is not None
        if self.out_activation_ == "logistic":
            data_loss = F.binary_cross_entropy_with_logits(logits, targets)
        else:
            data_loss = F.cross_entropy(logits, targets)

        if self.alpha > 0.0:
            batch_size = logits.shape[0]
            l2_reg = sum(
                torch.sum(layer.weight.pow(2)) for layer in self._model.linear_layers
            )
            return data_loss + (0.5 * self.alpha / batch_size) * l2_reg
        return data_loss

    def _stratified_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and validation sets using NumPy only.

        Stratifies by class label when possible (1D targets with >= 2 samples per class).
        """
        n_samples = X.shape[0]
        can_stratify = not self._is_multilabel
        if can_stratify:
            unique_vals, counts = np.unique(y, return_counts=True)
            if np.any(counts < 2):
                can_stratify = False

        if can_stratify:
            train_indices: List[np.ndarray] = []
            val_indices: List[np.ndarray] = []
            for cls in unique_vals:
                cls_idx = np.where(y == cls)[0]
                rng.shuffle(cls_idx)
                n_val = max(1, int(round(len(cls_idx) * self.validation_fraction)))
                n_val = min(n_val, len(cls_idx) - 1)
                val_indices.append(cls_idx[:n_val])
                train_indices.append(cls_idx[n_val:])
            train_idx = np.concatenate(train_indices)
            val_idx = np.concatenate(val_indices)
            rng.shuffle(train_idx)
            rng.shuffle(val_idx)
        else:
            perm = rng.permutation(n_samples)
            n_val = max(1, min(n_samples - 1, int(round(n_samples * self.validation_fraction))))
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]

        return X[train_idx], X[val_idx], y[train_idx], y[val_idx]

    def _set_optimizer_lr(self, new_lr: float) -> None:
        """Update learning rate across all optimizer parameter groups."""
        assert self._optimizer is not None
        self._current_lr = new_lr
        for group in self._optimizer.param_groups:
            group["lr"] = new_lr

    def _resolve_batch_size(self, n_samples: int) -> int:
        """Determine effective mini-batch size for stochastic optimizers."""
        if self.batch_size == "auto":
            return min(200, n_samples)
        assert isinstance(self.batch_size, int)
        if self.batch_size > n_samples:
            warnings.warn(
                f"Got batch_size={self.batch_size} larger than sample size ({n_samples}). "
                f"Clipping to {n_samples}.",
                UserWarning,
            )
            return n_samples
        return self.batch_size

    def _run_stochastic_epoch(
        self,
        X_tensor: torch.Tensor,
        y_tensor: torch.Tensor,
        batch_size: int,
        generator: Optional[torch.Generator] = None,
    ) -> float:
        """Execute a single pass over mini-batches and return weighted mean loss.

        Data is moved to the device once and mini-batches are taken by indexing, avoiding a
        per-batch host-to-device copy; the loss is accumulated on the device and read once.
        """
        assert self._model is not None and self._optimizer is not None
        self._model.train()

        X_tensor = X_tensor.to(self.device)
        y_tensor = y_tensor.to(self.device)
        n_samples = X_tensor.shape[0]
        if self.shuffle:
            order = torch.randperm(n_samples, generator=generator).to(self.device)
        else:
            order = torch.arange(n_samples, device=self.device)

        accumulated_loss = torch.zeros((), device=self.device, dtype=self.dtype)
        total_samples = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = order[start : start + batch_size]
            X_batch = X_tensor[batch_idx]
            y_batch = y_tensor[batch_idx]
            current_bs = X_batch.shape[0]

            # Update sample counter and inverse-scaling schedule before step
            self.t_ += current_bs
            if self.solver == "sgd" and self.learning_rate == "invscaling":
                scaled_lr = self.learning_rate_init / (self.t_ ** self.power_t)
                self._set_optimizer_lr(scaled_lr)

            self._optimizer.zero_grad(set_to_none=True)
            logits = self._model(X_batch)
            loss = self._compute_loss(logits, y_batch)
            loss.backward()
            self._optimizer.step()

            accumulated_loss += loss.detach() * current_bs
            total_samples += current_bs

        return float(accumulated_loss.item()) / max(1, total_samples)

    def _fit_lbfgs(self, X_tensor: torch.Tensor, y_tensor: torch.Tensor) -> None:
        """Fit the network using full-batch L-BFGS on the target device."""
        assert self._model is not None and self._optimizer is not None
        self._model.train()

        X_dev = X_tensor.to(self.device)
        y_dev = y_tensor.to(self.device)
        eval_losses: List[float] = []

        def closure() -> torch.Tensor:
            assert self._optimizer is not None and self._model is not None
            self._optimizer.zero_grad(set_to_none=True)
            logits = self._model(X_dev)
            loss = self._compute_loss(logits, y_dev)
            loss.backward()
            eval_losses.append(float(loss.item()))
            return loss

        final_loss = self._optimizer.step(closure)
        self.loss_ = float(final_loss.item()) if final_loss is not None else eval_losses[-1]
        self.loss_curve_.extend(eval_losses)
        self.best_loss_ = min(self.loss_curve_) if self.loss_curve_ else self.loss_

        # Extract iteration count from PyTorch's LBFGS internal state
        state_values = list(self._optimizer.state.values())
        if state_values and "n_iter" in state_values[0]:
            self.n_iter_ += int(state_values[0]["n_iter"])
        else:
            self.n_iter_ += 1
        self.t_ += X_tensor.shape[0]

        if self.verbose:
            print(f"L-BFGS finished in {self.n_iter_} iterations, loss = {self.loss_:.8f}")

    @torch.no_grad()
    def _device_accuracy(
        self, X_dev: torch.Tensor, y_enc_dev: torch.Tensor, infer_batch_size: int = 65536
    ) -> float:
        """Accuracy on device-resident inputs and encoded targets; matches `score`."""
        assert self._model is not None
        was_training = self._model.training
        self._model.eval()
        correct = torch.zeros((), device=self.device, dtype=torch.long)
        for start in range(0, X_dev.shape[0], infer_batch_size):
            logits = self._model(X_dev[start : start + infer_batch_size])
            targets = y_enc_dev[start : start + infer_batch_size]
            if self.out_activation_ == "softmax":
                hits = logits.argmax(dim=1) == targets
            elif self._is_multilabel:
                hits = ((logits >= 0) == (targets > 0.5)).all(dim=1)
            else:
                hits = ((logits > 0) == (targets > 0.5)).squeeze(1)
            correct += hits.sum()
        self._model.train(was_training)
        return float(correct.item()) / max(1, X_dev.shape[0])

    @torch.no_grad()
    def _save_best_state(self) -> None:
        """Snapshot model weights into preallocated device buffers."""
        assert self._model is not None
        state = self._model.state_dict()
        if self._best_state_dict is None:
            self._best_state_dict = {k: v.detach().clone() for k, v in state.items()}
        else:
            for k, v in state.items():
                self._best_state_dict[k].copy_(v)

    def _fit_stochastic(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        rng: np.random.RandomState,
    ) -> None:
        """Fit the network using Adam or SGD with convergence and early-stopping checks."""
        assert self._model is not None
        X_tensor = torch.as_tensor(X_train, dtype=self.dtype).to(self.device)
        y_tensor = self._encode_targets(y_train, init=False).to(self.device)
        batch_size = self._resolve_batch_size(X_tensor.shape[0])

        use_validation = self.early_stopping and X_val is not None and y_val is not None
        if use_validation:
            X_val_dev = torch.as_tensor(X_val, dtype=self.dtype).to(self.device)
            y_val_dev = self._encode_targets(y_val, init=False).to(self.device)

        generator = torch.Generator()
        if self.random_state is not None:
            generator.manual_seed(int(rng.randint(0, 2**31 - 1)))

        converged = False
        for epoch in range(self.max_iter):
            epoch_loss = self._run_stochastic_epoch(X_tensor, y_tensor, batch_size, generator)
            self.loss_ = epoch_loss
            self.loss_curve_.append(epoch_loss)
            self.n_iter_ += 1

            if self.verbose:
                print(f"Iteration {self.n_iter_}, loss = {epoch_loss:.8f}")

            # Evaluate improvement criterion (validation score vs. training loss)
            if use_validation:
                val_score = self._device_accuracy(X_val_dev, y_val_dev)
                assert self.validation_scores_ is not None
                self.validation_scores_.append(val_score)

                if self.verbose:
                    print(f"Validation score: {val_score:.6f}")

                if (
                    self.best_validation_score_ is None
                    or val_score > self.best_validation_score_ + self.tol
                ):
                    self.best_validation_score_ = val_score
                    self._save_best_state()
                    self._no_improvement_count = 0
                else:
                    self._no_improvement_count += 1
            else:
                if self.best_loss_ is None or epoch_loss < self.best_loss_ - self.tol:
                    self.best_loss_ = epoch_loss
                    self._no_improvement_count = 0
                else:
                    self._no_improvement_count += 1

            # Check stopping or adaptive learning rate decay
            if self._no_improvement_count >= self.n_iter_no_change:
                if self.solver == "sgd" and self.learning_rate == "adaptive":
                    if self._current_lr <= 1e-6:
                        if self.verbose:
                            print("Learning rate too small. Stopping.")
                        converged = True
                        break
                    new_lr = self._current_lr / 5.0
                    self._set_optimizer_lr(new_lr)
                    self._no_improvement_count = 0
                    if self.verbose:
                        print(f"Decreasing learning rate to {new_lr:.6e}")
                else:
                    if self.verbose:
                        metric = "Validation score" if self.early_stopping else "Training loss"
                        print(
                            f"{metric} did not improve more than tol={self.tol:f} "
                            f"for {self.n_iter_no_change} consecutive epochs. Stopping."
                        )
                    converged = True
                    break

        if not converged and self.n_iter_ >= self.max_iter:
            warnings.warn(
                f"Stochastic Optimizer: Maximum iterations ({self.max_iter}) reached "
                "and the optimization hasn't converged yet.",
                UserWarning,
            )

        # Restore best weights found on validation set
        if self.early_stopping and self._best_state_dict is not None:
            self._model.load_state_dict(self._best_state_dict)

    def fit(self, X: Any, y: Any) -> "TorchMLPClassifier":
        """Fit the model to data matrix X and target(s) y.

        Args:
            X: Training input samples of shape `(n_samples, n_features)`.
            y: Target values of shape `(n_samples,)` or `(n_samples, n_outputs)`.

        Returns:
            The fitted `TorchMLPClassifier` instance.
        """
        hidden_sizes = self._validate_hyperparameters()
        rng = self._seed_everything()

        X_np = self._to_numpy(X).astype(np.float32 if self.dtype == torch.float32 else np.float64)
        y_np = self._to_numpy(y)
        if X_np.ndim != 2:
            raise ValueError(f"Expected 2D input array X, got shape {X_np.shape}.")
        if X_np.shape[0] != y_np.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        # Initialize model/state unless warm_start=True on an already-fitted model
        if not (self.warm_start and self._is_fitted):
            self._encode_targets(y_np, init=True)
            self._build_model_and_optimizer(X_np.shape[1], hidden_sizes)
            self.loss_curve_ = []
            self.best_loss_ = None
            self.validation_scores_ = [] if self.early_stopping else None
            self.best_validation_score_ = None
            self._best_state_dict = None
            self._no_improvement_count = 0
            self.n_iter_ = 0
            self.t_ = 0
        else:
            if X_np.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {X_np.shape[1]} features, expected {self.n_features_in_}."
                )

        # Mark as fitted before validation scoring inside early stopping
        self._is_fitted = True

        if self.solver == "lbfgs":
            X_tensor = torch.tensor(X_np, dtype=self.dtype)
            y_tensor = self._encode_targets(y_np, init=False)
            self._fit_lbfgs(X_tensor, y_tensor)
        else:
            if self.early_stopping:
                X_train, X_val, y_train, y_val = self._stratified_split(X_np, y_np, rng)
            else:
                X_train, y_train = X_np, y_np
                X_val, y_val = None, None
            self._fit_stochastic(X_train, y_train, X_val, y_val, rng)

        return self

    def partial_fit(
        self, X: Any, y: Any, classes: Optional[Sequence[Any]] = None
    ) -> "TorchMLPClassifier":
        """Perform a single incremental epoch of training on a batch of samples.

        Only supported for stochastic solvers ('sgd' and 'adam').

        Args:
            X: Input samples of shape `(n_samples, n_features)`.
            y: Target values of shape `(n_samples,)` or `(n_samples, n_outputs)`.
            classes: Complete list of possible class labels. Required on the first
                call for 1D classification targets.

        Returns:
            The updated `TorchMLPClassifier` instance.
        """
        if self.solver == "lbfgs":
            raise ValueError("partial_fit is not supported when solver='lbfgs'.")

        hidden_sizes = self._validate_hyperparameters()
        X_np = self._to_numpy(X).astype(np.float32 if self.dtype == torch.float32 else np.float64)
        y_np = self._to_numpy(y)

        if not self._is_fitted:
            self._seed_everything()
            classes_arr = np.asarray(classes) if classes is not None else None
            y_tensor = self._encode_targets(y_np, classes=classes_arr, init=True)
            self._build_model_and_optimizer(X_np.shape[1], hidden_sizes)
            self.loss_curve_ = []
            self.n_iter_ = 0
            self.t_ = 0
            self._is_fitted = True
        else:
            y_tensor = self._encode_targets(y_np, init=False)

        X_tensor = torch.tensor(X_np, dtype=self.dtype)
        batch_size = self._resolve_batch_size(X_tensor.shape[0])
        epoch_loss = self._run_stochastic_epoch(X_tensor, y_tensor, batch_size)

        self.loss_ = epoch_loss
        self.loss_curve_.append(epoch_loss)
        self.best_loss_ = (
            epoch_loss if self.best_loss_ is None else min(self.best_loss_, epoch_loss)
        )
        self.n_iter_ += 1
        return self

    @torch.no_grad()
    def _forward_logits(self, X: Any, infer_batch_size: int = 65536) -> torch.Tensor:
        """Run batched forward pass on device and return logits on CPU."""
        self._check_is_fitted()
        assert self._model is not None
        self._model.eval()

        X_np = np.asarray(
            self._to_numpy(X), dtype=np.float32 if self.dtype == torch.float32 else np.float64
        )
        if X_np.ndim != 2 or X_np.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected X of shape (n_samples, {self.n_features_in_}), got {X_np.shape}."
            )

        X_tensor = torch.from_numpy(X_np)
        outputs: List[torch.Tensor] = []
        for start in range(0, X_tensor.shape[0], infer_batch_size):
            batch = X_tensor[start : start + infer_batch_size].to(self.device)
            outputs.append(self._model(batch))
        return torch.cat(outputs, dim=0).cpu()

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probability estimates for samples in X.

        Args:
            X: Input samples of shape `(n_samples, n_features)`.

        Returns:
            Array of probabilities of shape `(n_samples, n_classes)` for binary and
            multiclass targets, or `(n_samples, n_outputs)` for multilabel targets.
        """
        logits = self._forward_logits(X)
        if self.out_activation_ == "softmax":
            return F.softmax(logits, dim=1).numpy()

        probs_pos = torch.sigmoid(logits).numpy()
        if self._is_multilabel:
            return probs_pos
        # Binary classification: return [P(class 0), P(class 1)]
        return np.hstack([1.0 - probs_pos, probs_pos])

    def predict_log_proba(self, X: Any) -> np.ndarray:
        """Predict log-probabilities for samples in X with numerical stability."""
        logits = self._forward_logits(X)
        if self.out_activation_ == "softmax":
            return F.log_softmax(logits, dim=1).numpy()

        log_pos = F.logsigmoid(logits).numpy()
        if self._is_multilabel:
            return log_pos
        log_neg = F.logsigmoid(-logits).numpy()
        return np.hstack([log_neg, log_pos])

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for samples in X.

        Args:
            X: Input samples of shape `(n_samples, n_features)`.

        Returns:
            Predicted class labels of shape `(n_samples,)` or `(n_samples, n_outputs)`.
        """
        probs = self.predict_proba(X)
        if self._is_multilabel:
            return (probs >= 0.5).astype(int)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        """Return the mean classification accuracy on the given test data and labels.

        Args:
            X: Test samples of shape `(n_samples, n_features)`.
            y: True labels for X.

        Returns:
            Mean accuracy in `[0.0, 1.0]`.
        """
        y_true = self._to_numpy(y)
        y_pred = self.predict(X)
        if self._is_multilabel:
            return float(np.mean(np.all(y_pred == y_true, axis=1)))
        if y_true.ndim == 2 and y_true.shape[1] == 1:
            y_true = y_true.ravel()
        return float(np.mean(y_pred == y_true))


if __name__ == "__main__":
    # Quick end-to-end verification using only NumPy + PyTorch
    rng = np.random.RandomState(42)
    n_samples, n_features, n_classes = 3000, 20, 3

    # Create linearly separable synthetic clusters with noise
    centers = rng.randn(n_classes, n_features) * 2.0
    y_all = rng.randint(0, n_classes, size=n_samples)
    X_all = centers[y_all] + rng.randn(n_samples, n_features)

    X_train, X_test = X_all[:2400], X_all[2400:]
    Y_train, Y_test = y_all[:2400], y_all[2400:]

    clf = TorchMLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=False,
    )

    clf.fit(X_train, Y_train)
    print(f"Device used:      {clf.device}")
    print(f"Epochs trained:   {clf.n_iter_}")
    print(f"Final train loss: {clf.loss_:.5f}")
    print(f"Test accuracy:    {clf.score(X_test, Y_test):.4f}")
    print(f"Weight shapes:    {[w.shape for w in clf.coefs_]}")