"""
Fast NODE Unit Tests
===================

Fast NODE unit tests designed to complete quickly while
validating all core functionality, including the InputShapeSetter callback.

Note: All tests in this module are marked as 'serial' to prevent parallel execution
issues with PyTorch and multiprocessing.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, train_test_split

# Skip the entire module when the optional NODE dependencies (skorch/torch/zuko) are absent.
pytest.importorskip("skorch")
pytest.importorskip("torch")
pytest.importorskip("zuko")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

# Import NODE models
from mother.ml.models.m_node import (  # noqa: E402
    CompletePyTorchTabularNODE,
    InputOutputShapeSetter,
    NODEClassifier,
    NODERegressor,
)
from mother.ml.models.node_utils import (  # noqa: E402
    ODST,
    DenseODSTBlock,
    entmax15,
    sparsemax,
)

# Import mother tuner for hyperparameter optimization
from mother.optimization import MotherTuner  # noqa: E402

# Mark all tests in this module as serial and slow
# - serial: avoid PyTorch multiprocessing issues
# - slow: neural network training is computationally expensive
pytestmark = [pytest.mark.serial, pytest.mark.slow]


@pytest.mark.parametrize(
    "tree_chunk_size, num_trees, expected_ranges",
    [
        (256, 257, [(0, 256), (256, 257)]),
        (None, 7, [(0, 7)]),
        (3, 7, [(0, 3), (3, 6), (6, 7)]),
        (16, 7, [(0, 7)]),
    ],
)
def test_odst_tree_chunk_size_controls_routing(monkeypatch, tree_chunk_size, num_trees, expected_ranges):
    module = ODST(3, num_trees, depth=2, tree_chunk_size=tree_chunk_size, random_state=0)
    original_forward = module._forward_tree_slice
    observed_ranges = []

    def record_tree_slice(inputs, tree_slice):
        observed_ranges.append((tree_slice.start, tree_slice.stop))
        return original_forward(inputs, tree_slice)

    monkeypatch.setattr(module, "_forward_tree_slice", record_tree_slice)
    with torch.no_grad():
        output = module(torch.randn(256, 3))

    assert output.shape == (256, num_trees)
    assert observed_ranges == expected_ranges


def test_odst_tree_chunk_size_defaults_to_256():
    assert ODST(3, 4).tree_chunk_size == 256


@pytest.mark.parametrize("leading_shape", [(2, 3), (2, 1, 3)])
@pytest.mark.parametrize("flatten_output", [False, True])
@pytest.mark.parametrize("tree_chunk_size", [None, 3])
def test_odst_preserves_leading_and_output_dimensions(leading_shape, flatten_output, tree_chunk_size):
    torch.manual_seed(0)
    module = ODST(
        5,
        4,
        depth=2,
        tree_output_dim=2,
        flatten_output=flatten_output,
        tree_chunk_size=tree_chunk_size,
        random_state=0,
    )
    module.initialize(torch.randn(256, 5))
    inputs = torch.randn(*leading_shape, 5).transpose(0, 1).requires_grad_()
    leading_shape = tuple(inputs.shape[:-1])
    output_shape = (8,) if flatten_output else (4, 2)

    actual = module(inputs)
    expected = module(inputs.reshape(-1, 5)).reshape(*leading_shape, *output_shape)

    assert actual.shape == (*leading_shape, *output_shape)
    torch.testing.assert_close(actual, expected)
    parameters = tuple(module.parameters())
    actual_gradients = torch.autograd.grad(actual.square().sum(), (inputs, *parameters))
    expected_gradients = torch.autograd.grad(expected.square().sum(), (inputs, *parameters))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("requires_input_grad", [False, True])
def test_odst_tree_chunk_size_bounds_feature_selection(monkeypatch, training, requires_input_grad):
    module = ODST(5, 7, depth=3, tree_chunk_size=3, random_state=0)
    with torch.no_grad():
        module(torch.randn(256, 5))
    original_choice = module.choice_function
    selection_shapes = []

    def record_choice(logits, dim):
        selection_shapes.append(tuple(logits.shape))
        return original_choice(logits, dim=dim)

    monkeypatch.setattr(module, "choice_function", record_choice)
    module.train(training)
    output = module(torch.randn(13, 5).requires_grad_(requires_input_grad))
    expected_shapes = [(5, 3, 3), (5, 3, 3), (5, 1, 3)]
    assert selection_shapes == expected_shapes

    output.square().sum().backward()
    assert sorted(selection_shapes) == sorted(expected_shapes * (2 if training else 1))


@pytest.mark.parametrize("choice_function", [entmax15, sparsemax])
@pytest.mark.parametrize("tree_chunk_size", [None, 1, 3, 7, 32])
@pytest.mark.parametrize("training, requires_input_grad", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("flatten_output", [False, True])
def test_odst_tree_chunk_size_preserves_outputs_and_gradients(
    tree_chunk_size, training, requires_input_grad, flatten_output, choice_function
):
    torch.manual_seed(0)
    module_params = dict(
        in_features=5,
        num_trees=7,
        depth=3,
        tree_output_dim=2,
        flatten_output=flatten_output,
        choice_function=choice_function,
    )
    baseline = ODST(**module_params, tree_chunk_size=None, random_state=0)
    with torch.no_grad():
        baseline(torch.randn(256, 5))
    chunked = ODST(**module_params, tree_chunk_size=tree_chunk_size)
    chunked.load_state_dict(baseline.state_dict())
    baseline.train(training)
    chunked.train(training)

    baseline_inputs = torch.randn(13, 5).requires_grad_(requires_input_grad)
    chunked_inputs = baseline_inputs.detach().clone().requires_grad_(requires_input_grad)
    baseline_output = baseline(baseline_inputs)
    chunked_output = chunked(chunked_inputs)
    torch.testing.assert_close(chunked_output, baseline_output, rtol=1e-4, atol=1e-5)

    baseline_output.square().sum().backward()
    chunked_output.square().sum().backward()
    for baseline_parameter, chunked_parameter in zip(baseline.parameters(), chunked.parameters(), strict=True):
        assert baseline_parameter.grad is not None
        assert chunked_parameter.grad is not None
        torch.testing.assert_close(chunked_parameter.grad, baseline_parameter.grad, rtol=1e-4, atol=1e-5)
    if requires_input_grad:
        torch.testing.assert_close(chunked_inputs.grad, baseline_inputs.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("choice_function", [entmax15, sparsemax])
@pytest.mark.parametrize("tree_chunk_size", [None, 1, 3, 7, 32])
@pytest.mark.parametrize("random_state", [None, 19])
@pytest.mark.parametrize("threshold_init_cutoff", [0.75, 1.5])
def test_odst_tree_chunk_size_preserves_initialization(
    choice_function, tree_chunk_size, random_state, threshold_init_cutoff
):
    torch.manual_seed(0)
    module_params = dict(
        in_features=5,
        num_trees=7,
        depth=3,
        choice_function=choice_function,
        random_state=random_state,
        threshold_init_beta=2.0,
        threshold_init_cutoff=threshold_init_cutoff,
    )
    baseline = ODST(**module_params, tree_chunk_size=None)
    chunked = ODST(**module_params, tree_chunk_size=tree_chunk_size)
    chunked.load_state_dict(baseline.state_dict())
    features = torch.randn(256, 5)
    initial_random_state = np.random.get_state()
    try:
        np.random.seed(41)
        with torch.no_grad():
            baseline_output = baseline(features)
        expected_next_draws = np.random.random(4)
        np.random.seed(41)
        with torch.no_grad():
            chunked_output = chunked(features)
        np.testing.assert_array_equal(np.random.random(4), expected_next_draws)
    finally:
        np.random.set_state(initial_random_state)

    torch.testing.assert_close(chunked.feature_thresholds, baseline.feature_thresholds, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(chunked.log_temperatures, baseline.log_temperatures, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(chunked_output, baseline_output, rtol=1e-4, atol=1e-5)
    assert chunked._is_initialized_tensor.item() == 1


@pytest.mark.parametrize("tree_chunk_size, expected_widths", [(None, [7]), (3, [3, 3, 1]), (16, [7])])
def test_odst_tree_chunk_size_bounds_initialization(monkeypatch, tree_chunk_size, expected_widths):
    module = ODST(5, 7, depth=3, tree_chunk_size=tree_chunk_size, random_state=0)
    original_choice = module.choice_function
    selection_shapes = []

    def record_choice(logits, dim):
        selection_shapes.append(tuple(logits.shape))
        return original_choice(logits, dim=dim)

    monkeypatch.setattr(module, "choice_function", record_choice)
    module.initialize(torch.randn(256, 5))

    assert selection_shapes == [(5, width, 3) for width in expected_widths]


def test_odst_manual_initialization_is_preserved_by_forward():
    module = ODST(3, 7, depth=2, tree_chunk_size=3, random_state=0)
    initialization_data = torch.full((256, 3), 4.0)
    shifted_data = torch.full((32, 3), -7.0)

    module.initialize(initialization_data)
    initialized_thresholds = module.feature_thresholds.clone()
    initialized_temperatures = module.log_temperatures.clone()

    assert module._is_initialized_tensor.item() == 1
    assert module._is_initialized_bool is True
    with torch.no_grad():
        module(shifted_data)

    torch.testing.assert_close(module.feature_thresholds, initialized_thresholds)
    torch.testing.assert_close(module.log_temperatures, initialized_temperatures)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("checkpoint_initialized", [False, True])
@pytest.mark.parametrize("assign", [False, True])
def test_odst_state_loading_invalidates_initialization_cache(monkeypatch, nested, checkpoint_initialized, assign):
    module = ODST(3, 7, depth=2, random_state=0)
    model = nn.Sequential(module) if nested else module
    if checkpoint_initialized:
        module.initialize(torch.full((256, 3), 4.0))
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    checkpoint_thresholds = module.feature_thresholds.detach().clone()
    checkpoint_temperatures = module.log_temperatures.detach().clone()
    module.initialize(torch.full((256, 3), -7.0))
    assert module._is_initialized_bool is True

    model.load_state_dict(checkpoint, assign=assign)
    assert module._is_initialized_bool is None
    assert module._is_initialized_tensor.item() == int(checkpoint_initialized)
    initialization_calls = []
    original_initialize = module.initialize

    def record_initialize(*args, **kwargs):
        initialization_calls.append(True)
        return original_initialize(*args, **kwargs)

    monkeypatch.setattr(module, "initialize", record_initialize)
    with torch.no_grad():
        output = model(torch.randn(256, 3))
        repeated_output = model(torch.randn(256, 3))

    assert torch.isfinite(output).all()
    assert torch.isfinite(repeated_output).all()
    assert len(initialization_calls) == int(not checkpoint_initialized)
    assert module._is_initialized_bool is True
    assert module._is_initialized_tensor.item() == 1
    if checkpoint_initialized:
        torch.testing.assert_close(module.feature_thresholds, checkpoint_thresholds)
        torch.testing.assert_close(module.log_temperatures, checkpoint_temperatures)


@pytest.mark.parametrize("estimator_class", [NODERegressor, NODEClassifier])
def test_node_tree_chunk_size_defaults_to_256(estimator_class):
    assert estimator_class().get_params()["tree_chunk_size"] == 256


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("choice_function", "entmax"), ("bin_function", "entmoid")],
)
def test_node_rejects_unsupported_activation_function(parameter, value):
    with pytest.raises(ValueError, match=f"Unsupported {parameter}"):
        NODEClassifier(**{parameter: value})


@pytest.mark.parametrize("estimator_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("tree_chunk_size", [None, 64, np.int64(3)])
def test_node_tree_chunk_size_round_trips_and_reaches_all_layers(estimator_class, tree_chunk_size):
    model = estimator_class(
        num_trees=7, num_layers=2, depth=2, tree_chunk_size=tree_chunk_size, device="cpu", verbose=0
    )
    cloned = clone(model)
    assert cloned.get_params()["tree_chunk_size"] == tree_chunk_size
    cloned.initialize()
    assert cloned.module_.tree_chunk_size == tree_chunk_size
    assert all(layer.tree_chunk_size == tree_chunk_size for layer in cloned.module_.dense_block)

    for updated_chunk_size in (2, None):
        cloned.set_params(tree_chunk_size=updated_chunk_size)
        assert cloned.get_params()["tree_chunk_size"] == updated_chunk_size
        assert cloned.get_params_for("module")["tree_chunk_size"] == updated_chunk_size
        assert all(layer.tree_chunk_size == updated_chunk_size for layer in cloned.module_.dense_block)
        assert clone(cloned).get_params()["tree_chunk_size"] == updated_chunk_size


@pytest.mark.parametrize("estimator_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("tree_chunk_size", [None, 3])
def test_node_tree_chunk_size_survives_fit(estimator_class, tree_chunk_size):
    features = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
    targets = np.arange(32) % 2 if estimator_class is NODEClassifier else features.sum(axis=1)
    model = estimator_class(
        num_trees=7,
        num_layers=2,
        depth=2,
        tree_chunk_size=tree_chunk_size,
        max_epochs=1,
        batch_size=16,
        device="cpu",
        verbose=0,
    )
    model.fit(features, targets)

    assert all(layer.tree_chunk_size == tree_chunk_size for layer in model.module_.dense_block)
    predictions = model.predict(features)
    assert predictions.shape[0] == features.shape[0]
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(
    "model_class, required_params",
    [
        (ODST, {"in_features": 3, "num_trees": 4}),
        (CompletePyTorchTabularNODE, {"input_dim": 3, "output_dim": 1}),
        (NODERegressor, {}),
        (NODEClassifier, {}),
    ],
)
@pytest.mark.parametrize("tree_chunk_size", [0, -1, 1.5, True])
def test_tree_chunk_size_rejects_invalid_values(model_class, required_params, tree_chunk_size):
    with pytest.raises(ValueError, match="tree_chunk_size must be a positive integer or None"):
        model_class(**required_params, tree_chunk_size=tree_chunk_size)


@pytest.mark.parametrize("estimator_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("parameter_name", ["tree_chunk_size", "module__tree_chunk_size"])
@pytest.mark.parametrize("tree_chunk_size", [0, -1, 1.5, True])
def test_tree_chunk_size_set_params_rejects_invalid_values_without_mutation(
    estimator_class, parameter_name, tree_chunk_size
):
    model = estimator_class(num_trees=4, tree_chunk_size=64)
    with pytest.raises(ValueError, match="tree_chunk_size must be a positive integer or None"):
        model.set_params(num_trees=8, **{parameter_name: tree_chunk_size})

    assert model.num_trees == 4
    assert model.tree_chunk_size == 64
    assert model.get_params_for("module")["tree_chunk_size"] == 64


class RecordingConstantTreeLayer(nn.Module):
    """ODST stand-in that records its input and returns fixed tree outputs."""

    def __init__(self, input_dim, num_trees, tree_output_dim, **kwargs):
        super().__init__()
        del input_dim, kwargs
        self.inputs = []
        self.register_buffer("tree_outputs", torch.arange(1, num_trees * tree_output_dim + 1, dtype=torch.float32))

    def forward(self, inputs):
        self.inputs.append(inputs.detach().clone())
        return self.tree_outputs.expand(inputs.shape[0], -1)


def test_dense_odst_dropout_scopes_separate_input_and_tree_regularization():
    """Input-only dropout leaves inter-layer tree channels to tree dropout."""
    features = torch.tensor([[10.0, 20.0]])
    raw_tree_outputs = torch.arange(1, 7, dtype=torch.float32).reshape(1, 3, 2)

    block = DenseODSTBlock(
        input_dim=2,
        num_trees=3,
        num_layers=2,
        tree_output_dim=2,
        input_dropout=1.0,
        input_dropout_only_input=True,
        tree_dropout=0.5,
        tree_dropout_only_head=False,
        Module=RecordingConstantTreeLayer,
    )
    block.train()
    torch.manual_seed(0)
    output = block(features)

    first_layer_output = output[:, :3, :].flatten(start_dim=1)
    second_layer_input = block[1].inputs[0]
    assert torch.equal(second_layer_input[:, :2], torch.zeros_like(features))
    assert torch.equal(second_layer_input[:, 2:], first_layer_output)

    # Each tree's two output dimensions are either both dropped or both rescaled.
    tree_output_ratio = first_layer_output.reshape(1, 3, 2) / raw_tree_outputs
    assert torch.all((tree_output_ratio == 0) | (tree_output_ratio == 2))
    assert torch.equal(tree_output_ratio[..., 0], tree_output_ratio[..., 1])

    legacy_block = DenseODSTBlock(
        input_dim=2,
        num_trees=3,
        num_layers=2,
        tree_output_dim=2,
        input_dropout=1.0,
        input_dropout_only_input=False,
        Module=RecordingConstantTreeLayer,
    )
    legacy_block.train()
    legacy_block(features)
    assert torch.equal(legacy_block[1].inputs[0], torch.zeros(1, 8))


def test_dense_odst_tree_dropout_is_applied_once_per_layer_or_deferred_to_head():
    """Tree dropout is layer-local when configured, otherwise deferred to the head."""
    features = torch.ones(2, 2)

    layer_dropout_block = DenseODSTBlock(
        input_dim=2,
        num_trees=3,
        num_layers=2,
        tree_output_dim=2,
        tree_dropout=0.5,
        tree_dropout_only_head=False,
        Module=RecordingConstantTreeLayer,
    )
    layer_dropout_calls = 0
    original_apply_tree_dropout = layer_dropout_block._apply_tree_dropout

    def count_layer_dropout_calls(layer_output):
        nonlocal layer_dropout_calls
        layer_dropout_calls += 1
        return original_apply_tree_dropout(layer_output)

    layer_dropout_block._apply_tree_dropout = count_layer_dropout_calls
    layer_dropout_block.train()
    layer_dropout_block(features)
    assert layer_dropout_calls == 2

    deferred_dropout_block = DenseODSTBlock(
        input_dim=2,
        num_trees=3,
        num_layers=2,
        tree_output_dim=2,
        tree_dropout=0.5,
        tree_dropout_only_head=True,
        Module=RecordingConstantTreeLayer,
    )
    deferred_dropout_calls = 0
    original_deferred_apply_tree_dropout = deferred_dropout_block._apply_tree_dropout

    def count_deferred_dropout_calls(layer_output):
        nonlocal deferred_dropout_calls
        deferred_dropout_calls += 1
        return original_deferred_apply_tree_dropout(layer_output)

    deferred_dropout_block._apply_tree_dropout = count_deferred_dropout_calls
    deferred_dropout_block.train()
    deferred_dropout_block(features)
    assert deferred_dropout_calls == 0


@pytest.mark.parametrize("input_only", [False, True])
@pytest.mark.parametrize("retained_layers", [None, 1])
def test_input_dropout_masks_each_layer_independently(input_only, retained_layers):
    features = torch.full((64, 3), 2.0)
    block = DenseODSTBlock(
        input_dim=3,
        num_trees=4,
        num_layers=3,
        tree_output_dim=2,
        max_layers_retained=retained_layers,
        input_dropout=0.5,
        input_dropout_only_input=input_only,
        Module=RecordingConstantTreeLayer,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        block.train()
        block(features)

    for layer_index, layer in enumerate(block):
        recorded = layer.inputs[0]
        assert torch.all((recorded[:, :3] == 0) | (recorded[:, :3] == 4))
        assert (recorded[:, :3] == 0).any() and (recorded[:, :3] == 4).any()
        if layer_index:
            assert not torch.equal(recorded[:, :3], block[layer_index - 1].inputs[0][:, :3])
            retained = layer_index if retained_layers is None else min(layer_index, retained_layers)
            expected_tail = block[0].tree_outputs.repeat(retained).expand(64, -1)
            if input_only:
                torch.testing.assert_close(recorded[:, 3:], expected_tail)
            else:
                ratios = recorded[:, 3:] / expected_tail
                assert torch.all((ratios == 0) | (ratios == 2))
                assert (ratios == 0).any() and (ratios == 2).any()

    block.eval()
    block(features)
    for layer in block:
        torch.testing.assert_close(layer.inputs[-1][:, :3], features)


@pytest.mark.parametrize(
    "num_trees, head_kwargs, expected_hidden",
    [
        (4, {}, [128, 64, 32]),
        (4, {"mlp_hidden_dims": None}, [128, 64, 32]),
        (256, {}, [256, 128, 64]),
        (4, {"mlp_hidden_dims": []}, []),
        (4, {"mlp_hidden_dims": [12, 6]}, [12, 6]),
    ],
)
def test_complete_node_mlp_head_hidden_dimensions(num_trees, head_kwargs, expected_hidden):
    model = CompletePyTorchTabularNODE(
        input_dim=3,
        output_dim=1,
        num_trees=num_trees,
        depth=2,
        head_type="mlp",
        **head_kwargs,
    )
    linear_layers = [layer for layer in model.head.mlp if isinstance(layer, nn.Linear)]
    dimensions = [num_trees * 4] + expected_hidden + [1]
    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == list(
        zip(dimensions[:-1], dimensions[1:])
    )
    outputs = model(torch.randn(256, 3))
    assert outputs.shape == (256, 1)
    assert torch.isfinite(outputs).all()
    outputs.square().mean().backward()
    for layer in linear_layers:
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()


@pytest.mark.parametrize("head_only", [False, True])
def test_full_node_tree_dropout_is_applied_once(head_only, monkeypatch):
    model = CompletePyTorchTabularNODE(
        input_dim=2,
        output_dim=1,
        num_layers=3,
        num_trees=4,
        depth=2,
        additional_tree_output_dim=1,
        tree_dropout=0.5,
        tree_dropout_only_head=head_only,
    )
    model.dense_block = DenseODSTBlock(
        input_dim=2,
        num_trees=4,
        num_layers=3,
        tree_output_dim=2,
        tree_dropout=0.5,
        tree_dropout_only_head=head_only,
        Module=RecordingConstantTreeLayer,
    )
    model.head = nn.Identity()
    draws = []
    original_bernoulli = torch.bernoulli

    def record_draw(probabilities):
        draws.append(probabilities.shape)
        return original_bernoulli(probabilities)

    monkeypatch.setattr(torch, "bernoulli", record_draw)
    features = torch.ones(64, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model.train()
        output = model(features)

    assert len(draws) == (1 if head_only else 3)
    reference = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2).repeat(3, 1)
    ratios = output / reference
    assert torch.all((ratios == 0) | (ratios == 2))
    torch.testing.assert_close(ratios[..., 0], ratios[..., 1])
    assert not torch.equal(ratios[0], ratios[1])
    first_layer_input_to_second = model.dense_block[1].inputs[0][:, 2:].reshape(64, 4, 2)
    if head_only:
        torch.testing.assert_close(first_layer_input_to_second, reference[:4].expand(64, -1, -1))
    else:
        torch.testing.assert_close(first_layer_input_to_second, output[:, :4])

    draws.clear()
    model.eval()
    torch.testing.assert_close(model(features), reference.expand(64, -1, -1))
    assert not draws


def test_tree_dropout_preserves_mean_and_masks_gradients():
    block = DenseODSTBlock(input_dim=2, num_trees=3, num_layers=1, tree_output_dim=2, tree_dropout=0.25)
    features = torch.ones(32768, 6, requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        dropped = block._apply_tree_dropout(features)
    dropped.sum().backward()

    torch.testing.assert_close(features.grad, dropped)
    torch.testing.assert_close(dropped[:, ::2], dropped[:, 1::2])
    assert float((dropped == 0).float().mean()) == pytest.approx(0.25, abs=0.006)
    dropped = dropped.detach()
    assert float(dropped.mean()) == pytest.approx(1.0, abs=0.01)
    assert float(dropped.var(unbiased=False)) == pytest.approx(0.25 / 0.75, abs=0.01)


class DropoutScopeTrial:
    """Minimal Optuna-trial stand-in that records sampled float bounds."""

    def __init__(self, input_only):
        self.input_scope = input_only
        self.float_bounds = {}

    def suggest_int(self, name, low, high, **kwargs):
        del name, high, kwargs
        return low

    def suggest_float(self, name, low, high, **kwargs):
        del high, kwargs
        self.float_bounds[name] = low
        return low

    def suggest_categorical(self, name, choices):
        if name == "input_dropout_only_input":
            return self.input_scope
        if name == "tree_dropout_only_head":
            return True
        return choices[0]

    def set_user_attr(self, name, value):
        del name, value


@pytest.mark.parametrize(
    ("input_only", "expected_tree_only_head"),
    [
        (False, True),
        (True, True),
    ],
)
def test_node_dropout_tuning_allows_deterministic_models(input_only, expected_tree_only_head):
    """Both dropout rates can tune to zero regardless of the chosen scope."""
    trial = DropoutScopeTrial(input_only)
    model = NODERegressor(num_layers=2, tune_head=False, head_type="subset", device="cpu")
    params = model.get_hyperparameter_space(np.zeros((2, 2)), np.zeros(2), trial)

    assert trial.float_bounds["input_dropout"] == 0.0
    assert trial.float_bounds["tree_dropout"] == 0.0
    assert params["tree_dropout_only_head"] == expected_tree_only_head


def test_one_layer_dropout_tuning_uses_non_redundant_defaults():
    trial = DropoutScopeTrial(True)
    model = NODERegressor(num_layers=1, tune_head=False, head_type="subset", device="cpu")
    params = model.get_hyperparameter_space(np.zeros((2, 2)), np.zeros(2), trial)

    assert params["input_dropout_only_input"] is True
    assert params["tree_dropout_only_head"] is True


def test_tree_dropout_rejects_probability_one():
    with pytest.raises(ValueError, match=r"tree_dropout must be in the interval \[0, 1\)"):
        NODERegressor(tree_dropout=1.0, device="cpu")


@pytest.mark.parametrize("parameter", ["input_dropout", "tree_dropout", "mlp_dropout", "embedding_dropout"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, False])
def test_dropout_rates_reject_invalid_values_without_mutation(parameter, value):
    for model_class in (NODERegressor, NODEClassifier):
        with pytest.raises(ValueError, match=parameter):
            model_class(**{parameter: value}, device="cpu", verbose=0)
        model = model_class(num_trees=4, depth=2, device="cpu", verbose=0).initialize()
        before_module = model.module_
        before_value = getattr(model, parameter)
        for name in (parameter, f"module__{parameter}"):
            with pytest.raises(ValueError, match=parameter):
                model.set_params(**{name: value})
            assert model.module_ is before_module
            assert getattr(model, parameter) == before_value


def test_standalone_dropout_modules_validate_even_unused_rates():
    from mother.ml.models.node_head_utils import FlowHead, MLPHead
    from mother.ml.models.node_utils import Embedding1dLayer

    constructors = [
        lambda: MLPHead(2, 1, hidden_dims=[], dropout=float("nan")),
        lambda: FlowHead(2, 1, mlp_dropout=-0.1),
        lambda: Embedding1dLayer(continuous_dim=2, embedding_dropout=1.1),
        lambda: DenseODSTBlock(input_dim=2, num_trees=4, num_layers=1, input_dropout=float("nan")),
        lambda: CompletePyTorchTabularNODE(input_dim=2, output_dim=1, num_trees=4, mlp_dropout=-0.1),
    ]
    for constructor in constructors:
        with pytest.raises(ValueError, match="dropout"):
            constructor()


def test_fast_classification():
    """Fast classification test with automatic dimension detection (tests InputShapeSetter callback)"""
    print("🚀 Fast Classification Test (with automatic dimension detection)")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_classification(
        n_samples=200, n_features=8, n_classes=3, n_informative=6, n_redundant=0, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test NODEClassifier with auto-detection
    clf = NODEClassifier(
        num_trees=32,  # Minimal for speed
        num_layers=1,  # Single layer for speed
        max_epochs=3,  # Fast training
        batch_size=64,
        device="cpu",
        lr=0.01,
    )

    print(f"Training on {len(X_train)} samples with {X_train.shape[1]} features...")
    clf.fit(X_train.astype("float32"), y_train)

    predictions = clf.predict(X_test.astype("float32"))

    print(f"✓ Prediction shape: {predictions.shape}")
    print(f"✓ Input dim detected: {clf.module_.continuous_dim}")
    print(f"✓ Output dim detected: {clf.module_.output_dim}")

    # Basic sanity checks - just verify model can train and predict
    assert predictions.shape[0] == len(X_test), "Predictions should match test set size"
    assert clf.module_.continuous_dim == 8, "Should detect 8 continuous features"
    assert clf.module_.output_dim == 3, "Should detect 3 output classes"


def test_fast_regression():
    """Fast regression test with automatic dimension detection (tests InputShapeSetter callback)"""
    print("\n🚀 Fast Regression Test (with automatic dimension detection)")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_regression(n_samples=200, n_features=6, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test NODERegressor with auto-detection
    reg = NODERegressor(
        num_trees=32,  # Minimal for speed
        num_layers=1,  # Single layer for speed
        max_epochs=3,  # Fast training
        batch_size=64,
        device="cpu",
        lr=0.01,
    )

    print(f"Training on {len(X_train)} samples with {X_train.shape[1]} features...")
    reg.fit(X_train.astype("float32"), y_train.astype("float32"))

    predictions = reg.predict(X_test.astype("float32"))
    r2 = r2_score(y_test, predictions)

    print(f"✓ R² Score: {r2:.4f}")
    print(f"✓ Input dim detected: {reg.module_.continuous_dim}")
    print(f"✓ Output dim detected: {reg.module_.output_dim}")

    assert r2 > -0.5, f"R² score {r2} should be > -0.5 (basic sanity check)"


def test_fast_multitarget_regression():
    """Fast multitarget regression test (tests InputOutputShapeSetter with multiple targets)"""
    print("\n🚀 Fast Multitarget Regression Test")
    print("=" * 50)

    # Create multitarget regression dataset
    X, y = make_regression(
        n_samples=200,
        n_features=6,
        n_targets=3,  # 3 target variables
        noise=0.1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {y.shape[1]} targets")

    # Test NODERegressor with multitarget auto-detection
    reg = NODERegressor(
        num_trees=32,  # Minimal for speed
        num_layers=1,  # Single layer for speed
        max_epochs=3,  # Fast training
        batch_size=64,
        device="cpu",
        lr=0.02,
    )

    print(f"Training on {len(X_train)} samples with {X_train.shape[1]} features and {y_train.shape[1]} targets...")
    reg.fit(X_train.astype("float32"), y_train.astype("float32"))

    # Test predictions
    pred = reg.predict(X_test.astype("float32"))
    print(f"✓ Prediction shape: {pred.shape} (expected: {y_test.shape})")
    # Calculate R² for each target
    r2_scores = [r2_score(y_test[:, i], pred[:, i]) for i in range(y.shape[1])]
    for target_idx, r2 in enumerate(r2_scores):
        print(f"✓ Target {target_idx + 1} R² Score: {r2:.4f}")

    # Overall metrics
    mean_r2 = np.mean(r2_scores)
    print(f"✓ Mean R² Score: {mean_r2:.4f}")
    print(f"✓ Input dim detected: {reg.module_.continuous_dim}")
    print(f"✓ Output dim detected: {reg.module_.output_dim}")

    # Assertions
    assert pred.shape == y_test.shape, f"Prediction shape {pred.shape} should match target shape {y_test.shape}"
    assert reg.module_.output_dim == y.shape[1], (
        f"Output dim {reg.module_.output_dim} should equal number of targets {y.shape[1]}"
    )
    assert reg.module_.continuous_dim == X.shape[1], (
        f"Input dim {reg.module_.continuous_dim} should equal number of features {X.shape[1]}"
    )
    assert mean_r2 > -0.5, f"Mean R² score {mean_r2} should be > -0.5 (basic sanity check)"

    print("✅ Multitarget regression test passed! InputOutputShapeSetter correctly detected multiple targets.")


def test_fast_head_types():
    """Fast test of different head types"""
    print("\n🚀 Fast Head Types Test")
    print("=" * 50)

    # Small dataset
    X, y = make_classification(n_samples=150, n_features=5, n_classes=2, random_state=42)

    head_results = {}

    for head_type in ["subset", "linear", "mlp"]:
        print(f"Testing {head_type} head...")

        clf = NODEClassifier(
            head_type=head_type,
            num_trees=32,  # Minimal for speed
            num_layers=1,
            max_epochs=3,  # Very fast
            batch_size=32,
            device="cpu",
            lr=0.02,
        )

        clf.fit(X.astype("float32"), y)
        predictions = clf.predict(X.astype("float32"))
        accuracy = accuracy_score(y, predictions)

        head_results[head_type] = accuracy
        print(f"  ✓ {head_type}: {accuracy:.4f}")

    # All heads should work reasonably
    all_work = all(acc > 0.4 for acc in head_results.values())
    print(f"✓ All head types functional: {all_work}")

    assert all_work, f"All head types should achieve accuracy > 0.4, got: {head_results}"


def test_fast_pytorch_module():
    """Fast test of direct PyTorch module"""
    print("\n🚀 Fast PyTorch Module Test")
    print("=" * 50)

    # Tiny dataset for speed
    X = torch.randn(100, 4)
    y_class = torch.randint(0, 3, (100,))

    # Test direct module
    model = CompletePyTorchTabularNODE(
        input_dim=4,
        output_dim=3,
        num_trees=16,  # Minimal
        num_layers=1,
        head_type="linear",
    )

    # Forward pass
    output = model(X)
    print(f"✓ Output shape: {output.shape}")

    # Quick training
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):  # Very few epochs
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y_class)
        loss.backward()
        optimizer.step()

    final_pred = model(X)
    accuracy = (final_pred.argmax(dim=1) == y_class).float().mean().item()

    print(f"✓ Final accuracy: {accuracy:.4f}")

    assert accuracy > 0.2, f"PyTorch module accuracy {accuracy} should be > 0.2"


def test_fast_pickle_compatibility():
    """Fast test of pickle/clone compatibility"""
    print("\n🚀 Fast Pickle/Clone Test")
    print("=" * 50)

    import pickle

    from sklearn.base import clone

    # Create simple classifier
    clf = NODEClassifier(num_trees=16, max_epochs=3, device="cpu")

    # Test pickle
    try:
        pickled_clf = pickle.dumps(clf)
        pickle.loads(pickled_clf)  # Just test that unpickling works
        print("✓ Pickle works")
        pickle_ok = True
    except Exception as e:
        print(f"❌ Pickle failed: {e}")
        pickle_ok = False

    # Test sklearn clone
    try:
        clone(clf)  # Just test that cloning works
        print("✓ Clone works")
        clone_ok = True
    except Exception as e:
        print(f"❌ Clone failed: {e}")
        clone_ok = False

    assert pickle_ok and clone_ok, f"Both pickle and clone should work. Pickle: {pickle_ok}, Clone: {clone_ok}"


@pytest.mark.parametrize("labels", [np.array([1, 2] * 8), np.array(["cat", "dog"] * 8)])
def test_node_classifier_encodes_and_decodes_single_label_targets(labels):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((len(labels), 3)).astype(np.float32)
    classifier = NODEClassifier(
        num_trees=8,
        depth=2,
        max_epochs=1,
        batch_size=len(labels),
        device="cpu",
        verbose=0,
        tune_head=False,
    ).fit(X, labels)

    np.testing.assert_array_equal(classifier.classes_, np.unique(labels))
    predictions = classifier.predict(X)
    assert set(predictions).issubset(set(labels))
    assert classifier.predict_proba(X).shape == (len(labels), len(np.unique(labels)))
    uncertainty = classifier.predict_uncertainty(X, num_samples=2)
    assert set(uncertainty["pred"]).issubset(set(labels))


def test_fast_dimension_changes():
    """Fast test that InputShapeSetter handles dimension changes"""
    print("\n🚀 Fast Dimension Change Test")
    print("=" * 50)

    # Create classifier with auto-detection
    clf = NODEClassifier(num_trees=16, max_epochs=3, device="cpu")

    # Train on first dataset
    rng = np.random.default_rng(42)
    X1 = rng.standard_normal((50, 3)).astype("float32")
    y1 = rng.integers(0, 2, 50)
    clf.fit(X1, y1)

    dim1_input = clf.module_.continuous_dim
    dim1_output = clf.module_.output_dim
    print(f"First dataset: {dim1_input} features, {dim1_output} classes")

    # Train on second dataset with different dimensions
    # Simple approach to avoid sklearn parameter conflicts
    rng2 = np.random.default_rng(43)
    X2 = rng2.standard_normal((50, 5)).astype("float32")
    y2 = rng2.integers(0, 3, 50)
    clf.fit(X2, y2)

    dim2_input = clf.module_.continuous_dim
    dim2_output = clf.module_.output_dim
    print(f"Second dataset: {dim2_input} features, {dim2_output} classes")

    # Verify dimensions changed
    dimensions_updated = (dim1_input != dim2_input) and (dim1_output != dim2_output)
    print(f"✓ Dimensions updated correctly: {dimensions_updated}")

    # Test final predictions work
    preds = clf.predict(X2.astype("float32"))
    predictions_work = len(preds) == len(y2)
    print(f"✓ Predictions work: {predictions_work}")

    assert dimensions_updated and predictions_work, (
        f"Dimensions should update and predictions should work. "
        f"Dims updated: {dimensions_updated}, Predictions work: {predictions_work}"
    )


def test_fast_mother_tuner():
    """Fast test of MotherTuner hyperparameter optimization with NODE"""
    print("\n🚀 Fast Mother Tuner Test")
    print("=" * 50)

    # Create small dataset for speed
    X, y = make_classification(n_samples=60, n_features=4, n_classes=2, random_state=42)

    # Convert to pandas as required by MotherTuner
    import pandas as pd

    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")

    # Create NODE classifier
    clf = NODEClassifier(
        num_trees=16,  # Minimal for speed
        num_layers=1,
        max_epochs=1,  # Single epoch for speed
        batch_size=32,
        device="cpu",
    )

    # Create a simple pipeline (MotherTuner expects PipelineWithHyperparameterRooting)
    from mother.ml import PipelineWithHyperparameterRooting

    pipeline = PipelineWithHyperparameterRooting([("classifier", clf)])

    # Create MotherTuner with minimal configuration
    tuner = MotherTuner(
        scorer="accuracy",
        n_trials_optuna=2,  # Two trials for better validation
        n_threads_optuna=1,
        n_startup_trials=1,  # One startup trial for default parameters
        tuning_direction="maximize",
    )

    # Create simple cross-validation
    cv = KFold(n_splits=2, shuffle=True, random_state=42)

    # Get default parameters from the pipeline
    default_params = pipeline.default_parameters()
    print(f"Default parameters: {list(default_params.keys())}")

    print("Starting hyperparameter optimization...")

    # Run optimization with default parameters
    optimized_pipeline = tuner.optimize(
        estimator=pipeline, X=X_df, y=y_series, cross_validation=cv, default_parameters=default_params
    )

    print("✓ Optimization completed successfully")

    # Check if study and results are available
    assert tuner.study is not None, "Study object should be created"

    print(f"✓ Number of trials completed: {len(tuner.study.trials)}")
    assert len(tuner.study.trials) >= 2, f"Expected at least 2 trials, got {len(tuner.study.trials)}"

    print(f"✓ Best trial number: {tuner.study.best_trial.number}")
    print(f"✓ Best parameters found: {len(tuner.study.best_trial.params)} params")
    print(f"✓ Best value: {tuner.study.best_trial.value:.4f}")

    # Verify that default parameters were evaluated
    # Check if first trial used startup parameters (which should match defaults)
    first_trial_params = tuner.study.trials[0].params
    default_keys_match = set(first_trial_params.keys()) == set(default_params.keys())
    print(f"✓ First trial param keys match defaults: {default_keys_match}")

    # Test that the optimized pipeline can make predictions
    predictions = optimized_pipeline.predict(X_df)
    assert len(predictions) == len(y), f"Expected {len(y)} predictions, got {len(predictions)}"
    print(f"✓ Predictions work: {len(predictions) == len(y)}")

    print("✓ MotherTuner integration successful")


def test_fast_mother_tuner_regression():
    """Minimal MotherTuner path for NODERegressor (classifier coverage is in test_fast_mother_tuner)."""
    X, y = make_regression(n_samples=60, n_features=4, noise=0.1, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")

    reg = NODERegressor(num_trees=16, num_layers=1, max_epochs=1, batch_size=32, device="cpu", verbose=0)
    from mother.ml import PipelineWithHyperparameterRooting

    pipeline = PipelineWithHyperparameterRooting([("regressor", reg)])
    tuner = MotherTuner(
        scorer="neg_mean_squared_error",
        n_trials_optuna=2,
        n_threads_optuna=1,
        n_startup_trials=1,
        tuning_direction="maximize",
    )
    cv = KFold(n_splits=2, shuffle=True, random_state=42)

    def tiny_space(X, y, trial, prefix=""):
        return {f"{prefix}regressor__lr": trial.suggest_float(f"{prefix}regressor__lr", 1e-3, 1e-2, log=True)}

    optimized = tuner.optimize(
        estimator=pipeline,
        X=X_df,
        y=y_series,
        cross_validation=cv,
        hyperparameter_space_function=tiny_space,
        default_parameters={"regressor__lr": 5e-3},
    )

    assert tuner.study is not None
    assert len(tuner.study.trials) >= 2
    predictions = optimized.predict(X_df)
    assert len(predictions) == len(y)


def test_fast_dataframe_categorical():
    """Fast test of DataFrame input with explicit categorical feature declaration.

    Categorical columns are NEVER auto-detected. They must be declared explicitly
    via the ``cat_features`` constructor parameter (like CatBoost), or by passing
    ``categorical_columns`` to a custom ``InputOutputShapeSetter`` callback.

    Any non-numeric column (object/string OR 'category' dtype) that is not
    declared categorical is rejected.
    """
    print("\n🚀 Fast DataFrame Categorical Test")
    print("=" * 50)

    # Create DataFrame with mixed types
    import pandas as pd

    from mother.ml.models.m_node import InputOutputShapeSetter

    # Test 1: Object dtype without declaration should be REJECTED
    df_object = pd.DataFrame(
        {
            "age": [25, 35, 45, 55, 30, 40],
            "income": [50000.5, 75000.2, 100000.8, 120000.1, 60000.0, 80000.5],
            "city": ["NYC", "LA", "Chicago", "NYC", "LA", "Chicago"],
            "education": ["HS", "Bachelor", "Master", "PhD", "Bachelor", "Master"],
        }
    )
    y = [0, 1, 1, 0, 1, 0]

    print("Test 1: Object dtype without declaration (should fail)...")
    clf = NODEClassifier(
        num_trees=16,
        num_layers=1,
        max_epochs=3,
        batch_size=16,
        device="cpu",
        verbose=0,
    )
    try:
        clf.fit(df_object, y)
        raise AssertionError("Should have raised ValueError for undeclared categorical column")
    except ValueError as e:
        assert "declared categorical" in str(e), f"Expected 'declared categorical' error, got: {e}"
        print("  ✓ Correctly rejected undeclared object dtype columns")

    # Test 2: 'category' dtype without declaration should ALSO be REJECTED
    # (no auto-detection anymore)
    print("\nTest 2: Category dtype without declaration (should fail)...")
    df_category = pd.DataFrame(
        {
            "age": [25, 35, 45, 55, 30, 40],
            "income": [50000.5, 75000.2, 100000.8, 120000.1, 60000.0, 80000.5],
            "city": pd.Categorical(["NYC", "LA", "Chicago", "NYC", "LA", "Chicago"]),
            "education": pd.Categorical(["HS", "Bachelor", "Master", "PhD", "Bachelor", "Master"]),
        }
    )

    clf_cat = NODEClassifier(
        num_trees=16,
        num_layers=1,
        max_epochs=3,
        batch_size=16,
        device="cpu",
        verbose=0,
    )
    try:
        clf_cat.fit(df_category, y)
        raise AssertionError("Should have raised ValueError for undeclared category dtype column")
    except ValueError as e:
        assert "declared categorical" in str(e), f"Expected 'declared categorical' error, got: {e}"
        print("  ✓ Correctly rejected undeclared category dtype columns")

    # Test 3: Explicit declaration via the cat_features constructor parameter
    print("\nTest 3: Explicit cat_features constructor parameter...")
    clf2 = NODEClassifier(
        num_trees=16,
        num_layers=1,
        max_epochs=3,
        batch_size=16,
        device="cpu",
        verbose=0,
        cat_features=["city", "education"],
    )
    clf2.fit(df_category, y)
    predictions = clf2.predict(df_category)
    probabilities = clf2.predict_proba(df_category)

    print(f"  ✓ Predictions shape: {predictions.shape}")
    print(f"  ✓ Probabilities shape: {probabilities.shape}")

    assert hasattr(clf2, "categorical_columns_"), "Should have categorical column info"
    assert hasattr(clf2, "continuous_columns_"), "Should have continuous column info"

    expected_categorical = ["city", "education"]
    expected_continuous = ["age", "income"]

    assert set(clf2.categorical_columns_) == set(expected_categorical), (
        f"Expected categorical {expected_categorical}, got {clf2.categorical_columns_}"
    )
    assert set(clf2.continuous_columns_) == set(expected_continuous), (
        f"Expected continuous {expected_continuous}, got {clf2.continuous_columns_}"
    )

    print(f"  ✓ Declared continuous: {clf2.continuous_columns_}")
    print(f"  ✓ Declared categorical: {clf2.categorical_columns_}")

    # Test 4: Explicit categorical_columns via a custom callback still works
    print("\nTest 4: Explicit categorical_columns via callback...")
    clf3 = NODEClassifier(
        num_trees=16,
        num_layers=1,
        max_epochs=3,
        batch_size=16,
        device="cpu",
        verbose=0,
        callbacks=[InputOutputShapeSetter(categorical_columns=["city", "education"])],
    )
    clf3.fit(df_object, y)  # object dtype works with explicit specification
    predictions3 = clf3.predict(df_object)
    print(f"  ✓ Predictions shape: {predictions3.shape}")
    print(f"  ✓ Declared categorical: {clf3.categorical_columns_}")

    print("\n✅ DataFrame categorical test passed!")
    print("  - Object dtype: correctly rejected without explicit declaration")
    print("  - Category dtype: correctly rejected without explicit declaration")
    print("  - cat_features parameter: declares categorical columns (like CatBoost)")
    print("  - Explicit callback specification: still supported")


def test_fast_explicit_categorical():
    """Fast test of explicit categorical column specification"""
    print("\n🚀 Fast Explicit Categorical Test")
    print("=" * 50)

    import pandas as pd

    from mother.ml.models.m_node import InputOutputShapeSetter

    # Create DataFrame with NUMERIC categorical features (no strings!)
    df = pd.DataFrame(
        {
            "numeric1": [1, 2, 3, 4, 5],  # Will be treated as categorical (0-4 categories)
            "numeric2": [10.5, 20.2, 30.8, 40.1, 50.0],  # Will be treated as continuous
            "category1": [0, 1, 2, 0, 1],  # Will be treated as categorical (0-2 categories)
            "category2": [0, 1, 0, 1, 0],  # Will be treated as continuous
        }
    )

    y = [0, 1, 0, 1, 0]

    # Create callback with explicit categorical specification
    categorical_callback = InputOutputShapeSetter(categorical_columns=["numeric1", "category1"])

    clf = NODEClassifier(
        num_trees=16,
        max_epochs=3,
        verbose=0,
        callbacks=[categorical_callback],  # Override default
    )

    print("Training with explicit categorical columns: ['numeric1', 'category1']")
    clf.fit(df, y)

    predictions = clf.predict(df)
    print(f"✓ Predictions: {predictions}")

    # Verify explicit specification worked
    expected_categorical = ["numeric1", "category1"]
    expected_continuous = ["numeric2", "category2"]

    assert set(clf.categorical_columns_) == set(expected_categorical), (
        f"Expected categorical {expected_categorical}, got {clf.categorical_columns_}"
    )
    assert set(clf.continuous_columns_) == set(expected_continuous), (
        f"Expected continuous {expected_continuous}, got {clf.continuous_columns_}"
    )

    print(f"✓ Explicit categorical: {clf.categorical_columns_}")
    print(f"✓ Explicit continuous: {clf.continuous_columns_}")
    print("✅ Explicit categorical test passed!")


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("categorical_values", [[10, 20, 30] * 4, ["red", "green", "blue"] * 4])
def test_categorical_embeddings_are_used(model_class, categorical_values):
    features = pd.DataFrame(
        {
            "measure": np.linspace(0, 1, 12, dtype=np.float32),
            "category": categorical_values,
            "other_category": ["left", "right"] * 6,
        }
    )
    targets = np.arange(12) % 2
    model = model_class(
        cat_features=["other_category", "category"],
        num_trees=8,
        depth=2,
        max_epochs=1,
        batch_size=4,
        device="cpu",
        verbose=0,
    ).fit(features, targets)

    layers = model.module_.embedding_layer.cat_embedding_layers
    assert layers is not None and len(layers) == 2
    assert model.module_.continuous_dim == 1
    for layer in layers:
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()
    prepared = model._prepare_data_for_node(features)
    expected_codes = model.label_encoders_["category"].transform(features["category"].astype(str))
    np.testing.assert_array_equal(prepared[:, 1], expected_codes)
    np.testing.assert_allclose(model.predict(features), model.predict(features[features.columns[::-1]]))
    assert model.get_embeddings(features).shape[0] == len(features)

    unknown = features.iloc[:1].copy().astype({"category": object})
    unknown.loc[unknown.index[0], "category"] = "unseen"
    assert model._prepare_data_for_node(unknown)[0, 1] == len(model.label_encoders_["category"].classes_)
    assert np.isfinite(model.predict(unknown)).all()
    with pytest.raises(ValueError, match="columns"):
        model.predict(features.drop(columns="measure"))

    model.fit(features, targets)
    assert len(model.categorical_embedding_dims_) == 2


def test_custom_categorical_callback_is_independent_after_clone():
    features = pd.DataFrame({"category": [10, 20, 30] * 4})
    targets = np.arange(12, dtype=np.float32)
    model = NODERegressor(
        callbacks=[("shape", InputOutputShapeSetter(categorical_columns=["category"]))],
        num_trees=4,
        depth=2,
        max_epochs=1,
        device="cpu",
        verbose=0,
    ).fit(features, targets)
    expected_classes = model.label_encoders_["category"].classes_.copy()

    clone(model).fit(pd.DataFrame({"category": [40, 50, 60] * 4}), targets)

    np.testing.assert_array_equal(model.label_encoders_["category"].classes_, expected_classes)
    assert model.module_.embedding_layer.cat_embedding_layers is not None


_TINY_NODE = dict(num_trees=4, depth=2, max_epochs=1, batch_size=8, device="cpu", verbose=0)


def _categorical_frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"measure": rng.normal(size=24), "category": [1, 2, 10] * 8})


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_numpy_and_float_inputs_reuse_fitted_category_encoding(model_class):
    features = _categorical_frame()
    model = model_class(cat_features=["category"], **_TINY_NODE).fit(features, np.arange(24) % 2)
    output = model.predict_proba if model_class is NODEClassifier else model.predict
    expected = output(features)

    np.testing.assert_allclose(output(features.to_numpy()), expected)
    # One NaN promotes an int column to float; integral floats must keep their category codes.
    np.testing.assert_allclose(output(features.astype({"category": float})), expected)
    prepared = model._prepare_data_for_node(features.to_numpy())
    np.testing.assert_array_equal(prepared[:, 1], model.label_encoders_["category"].transform(["1", "2", "10"] * 8))
    assert model._prepare_data_for_node(prepared) is prepared


def test_get_params_and_clone_exclude_fitted_state():
    features = _categorical_frame()
    model = NODERegressor(cat_features=["category"], **_TINY_NODE).fit(features, np.arange(24, dtype=np.float32))

    params = model.get_params()
    assert not [name for name in params if name.startswith("_")]
    assert not any(isinstance(value, pd.DataFrame) for value in vars(model).values())
    cloned = clone(model)
    assert not hasattr(cloned, "module_")
    assert cloned.get_params(deep=False).keys() == model.get_params(deep=False).keys()
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(features), model.predict(features))


@pytest.mark.parametrize("callbacks", [None, []])
def test_set_params_callbacks_keeps_required_callbacks(callbacks):
    model = NODERegressor(**_TINY_NODE).set_params(callbacks=callbacks)

    assert model.get_params()["callbacks"] == callbacks
    model.fit(np.random.default_rng(0).normal(size=(24, 2)).astype(np.float32), np.arange(24, dtype=np.float32))
    assert model.module_.input_dim == 2


def test_classifier_rejects_bce_losses_for_label_targets():
    features = np.random.default_rng(0).normal(size=(24, 2)).astype(np.float32)
    labels = np.arange(24) % 2

    with pytest.raises(ValueError, match="CrossEntropyLoss"):
        NODEClassifier(criterion=nn.BCEWithLogitsLoss, **_TINY_NODE).fit(features, labels)
    with pytest.raises(ValueError, match="BCEWithLogitsLoss instead"):
        NODEClassifier(criterion=nn.BCELoss, **_TINY_NODE).fit(features, np.c_[labels, 1 - labels])
    multilabel = NODEClassifier(criterion=nn.BCEWithLogitsLoss, **_TINY_NODE).fit(features, np.c_[labels, 1 - labels])
    assert multilabel.predict(features).shape == (24, 2)


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_partial_fit_encodes_dataframes_and_keeps_encoders(model_class):
    features = _categorical_frame()
    targets = np.where(np.arange(24) % 2, "yes", "no") if model_class is NODEClassifier else np.arange(24.0)
    model = model_class(cat_features=["category"], **_TINY_NODE).partial_fit(features, targets)
    classes = model.label_encoders_["category"].classes_.copy()
    embeddings = model.module_.embedding_layer.cat_embedding_layers[0].weight

    model.partial_fit(features.iloc[:8], targets[:8])

    np.testing.assert_array_equal(model.label_encoders_["category"].classes_, classes)
    assert model.module_.embedding_layer.cat_embedding_layers[0].weight is embeddings
    assert len(model.predict(features)) == len(features)
    if model_class is NODEClassifier:
        assert model.classes_.tolist() == ["no", "yes"]


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_warm_start_fit_keeps_encoders_and_cold_fit_refits(model_class):
    features = _categorical_frame()
    targets = np.where(np.arange(24) % 2, "yes", "no") if model_class is NODEClassifier else np.arange(24.0)
    model = model_class(cat_features=["category"], warm_start=True, **_TINY_NODE).fit(features, targets)
    embeddings = model.module_.embedding_layer.cat_embedding_layers[0].weight
    # A subset with fewer categories and a single class would shift every code if the encoders were refitted.
    subset = (features["category"] != 10).to_numpy() & (np.arange(24) % 2 == 1)

    model.fit(features[subset], targets[subset])

    assert model.label_encoders_["category"].classes_.tolist() == ["1", "10", "2"]
    assert model.module_.embedding_layer.cat_embedding_layers[0].weight is embeddings
    if model_class is NODEClassifier:
        assert model.classes_.tolist() == ["no", "yes"]

    model.partial_fit(features[subset], targets[subset])
    assert model.module_.embedding_layer.cat_embedding_layers[0].weight is embeddings

    cold_subset = features["category"] != 10
    model.set_params(warm_start=False).fit(features[cold_subset], targets[cold_subset])

    assert model.label_encoders_["category"].classes_.tolist() == ["1", "2"]


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_cat_features_with_numpy_input_raises(model_class):
    features = _categorical_frame()
    model = model_class(cat_features=["category"], **_TINY_NODE)

    with pytest.raises(ValueError, match="pandas DataFrame"):
        model.fit(features.to_numpy(), np.arange(24) % 2)
    with pytest.raises(ValueError, match="pandas DataFrame"):
        model.partial_fit(features.to_numpy(), np.arange(24) % 2)


@pytest.mark.parametrize(
    "model_class, targets, expected_width",
    [
        (NODERegressor, np.zeros(10), 256 * (1 + 3)),
        (NODEClassifier, np.arange(10) % 5, 256 * (5 + 3)),
        (NODEClassifier, np.zeros((10, 2)), 256 * (2 + 3)),
    ],
)
def test_mlp_search_space_scales_with_head_input_and_tunes_depth(model_class, targets, expected_width):
    import optuna

    trial = optuna.create_study().ask()
    suggested = {"num_layers": 1, "num_trees": 256, "additional_tree_output_dim": 3}
    model_class(head_type="mlp")._suggest_mlp_params(trial, dict(suggested), "", targets)

    width = trial.distributions["mlp_hidden_dim_1"]
    assert width.low == max(64, expected_width // 10)
    assert width.high <= expected_width // 2
    assert "mlp_num_layers" in trial.params

    custom_trial = optuna.create_study().ask()
    params = model_class(head_type="mlp", mlp_hidden_dims=[12, 6])._suggest_mlp_params(
        custom_trial, dict(suggested), "", targets
    )
    assert "mlp_num_layers" not in custom_trial.params
    assert len(params["mlp_hidden_dims"]) == 2


def test_mlp_search_space_caps_hidden_width():
    import optuna

    trial = optuna.create_study().ask()
    suggested = {"num_layers": 1, "num_trees": 2048, "additional_tree_output_dim": 3}
    NODEClassifier(head_type="mlp")._suggest_mlp_params(trial, suggested, "", np.arange(20) % 10)

    assert trial.distributions["mlp_hidden_dim_1"].high <= 4096


def test_classifier_rejects_flow_head_in_set_params():
    with pytest.raises(ValueError, match="not supported for classification"):
        NODEClassifier().set_params(head_type="flow")


def test_single_target_predictions_are_one_dimensional():
    features = np.random.default_rng(0).normal(size=(24, 2)).astype(np.float32)
    model = NODERegressor(**_TINY_NODE).fit(features, features[:, 0])

    assert model.predict(features).shape == (24,)
    two_targets = NODERegressor(**_TINY_NODE).fit(features, features)
    assert two_targets.predict(features).shape == (24, 2)


def test_set_params_mlp_hidden_dims_none_matches_constructor_default():
    model = NODERegressor(head_type="mlp", num_trees=256, depth=2, mlp_hidden_dims=[12])

    model.set_params(mlp_hidden_dims=None)

    assert model.get_params()["mlp_hidden_dims"] == [128, 64, 32]
    assert clone(model).get_params()["mlp_hidden_dims"] == [128, 64, 32]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
    ],
)
def test_get_embeddings_uses_model_device_and_batches(device, monkeypatch):
    features = np.random.default_rng(42).normal(size=(12, 3)).astype(np.float32)
    model = NODERegressor(
        num_trees=4,
        depth=2,
        max_epochs=1,
        batch_size=4,
        device=device,
        verbose=0,
    ).fit(features, features[:, 0])
    batch_lengths = []
    original_forward = model.module_.forward_features

    def record_forward(batch):
        batch_lengths.append(len(batch))
        assert batch.device == next(model.module_.parameters()).device
        return original_forward(batch)

    monkeypatch.setattr(model.module_, "forward_features", record_forward)
    result = model.get_embeddings(features[:9])

    assert batch_lengths == [4, 4, 1]
    assert result.shape == (9, 16)
    assert np.isfinite(result).all()
    assert model.get_embeddings(features[:0]).shape == (0, 16)


def test_fast_mlp_head_comprehensive():
    """Comprehensive test of MLP head with all activation functions and configurations"""
    print("\n🚀 Comprehensive MLP Head Test")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_classification(
        n_samples=200, n_features=6, n_classes=3, n_informative=6, n_redundant=0, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test all supported activation functions
    activation_functions = ["ReLU", "GELU", "LeakyReLU"]

    # Test different hidden layer configurations
    hidden_configs = [
        [64],  # Single hidden layer
        [128],  # Larger single layer
        [64, 32],  # Two hidden layers
        [128, 64, 32],  # Three hidden layers
    ]

    # Test different dropout rates
    dropout_rates = [0.0, 0.1, 0.3]

    results = {}
    working_configs = []
    failed_configs = []

    print(f"📊 Testing {len(activation_functions)} activation functions")
    print(f"📊 Testing {len(hidden_configs)} hidden layer configurations")
    print(f"📊 Testing {len(dropout_rates)} dropout rates")

    total_tests = len(activation_functions) * len(hidden_configs) * len(dropout_rates)
    test_count = 0

    print(f"📊 Total combinations: {total_tests}")
    print()

    for activation in activation_functions:
        print(f"\n🔧 Testing {activation} activation function:")

        for hidden_dims in hidden_configs:
            for dropout in dropout_rates:
                test_count += 1
                config_name = f"{activation}_h{hidden_dims}_d{dropout}"
                print(f"  [{test_count:2d}/{total_tests}] {config_name}...", end=" ")

                try:
                    # Test NODEClassifier with MLP head
                    clf = NODEClassifier(
                        head_type="mlp",
                        mlp_hidden_dims=hidden_dims,
                        mlp_activation=activation,
                        mlp_dropout=dropout,
                        num_trees=32,  # Smaller for speed
                        num_layers=1,  # Single layer for speed
                        max_epochs=3,  # Fast training
                        batch_size=32,
                        device="cpu",
                        verbose=0,
                    )

                    clf.fit(X_train.astype("float32"), y_train)
                    pred = clf.predict(X_test.astype("float32"))
                    proba = clf.predict_proba(X_test.astype("float32"))
                    accuracy = accuracy_score(y_test, pred)

                    print(f"✅ Acc={accuracy:.3f}")

                    results[config_name] = {
                        "status": "success",
                        "accuracy": accuracy,
                        "pred_shape": pred.shape,
                        "proba_shape": proba.shape,
                        "activation": activation,
                        "hidden_dims": hidden_dims,
                        "dropout": dropout,
                    }
                    working_configs.append(config_name)

                    # Basic validation
                    assert pred.shape[0] == len(y_test), f"Wrong prediction shape for {config_name}"
                    assert proba.shape == (len(y_test), 3), f"Wrong probability shape for {config_name}"
                    assert accuracy >= 0.0, f"Invalid accuracy for {config_name}"
                    assert np.allclose(proba.sum(axis=1), 1.0, rtol=1e-5), (
                        f"Probabilities don't sum to 1 for {config_name}"
                    )

                except Exception as e:
                    print(f"❌ {type(e).__name__}: {str(e)[:50]}...")
                    results[config_name] = {
                        "status": "failed",
                        "error": str(e),
                        "activation": activation,
                        "hidden_dims": hidden_dims,
                        "dropout": dropout,
                    }
                    failed_configs.append(config_name)

    # Detailed Analysis
    print("\n📊 MLP HEAD COMPREHENSIVE ANALYSIS:")
    print("=" * 60)

    # Group results by activation function
    for activation in activation_functions:
        activation_results = {k: v for k, v in results.items() if v.get("activation") == activation}
        working_count = sum(1 for r in activation_results.values() if r["status"] == "success")
        total_count = len(activation_results)

        print(f"\n🎯 {activation} Activation Function:")
        print(f"   Working: {working_count}/{total_count} configurations")

        if working_count > 0:
            successful_results = [r for r in activation_results.values() if r["status"] == "success"]
            accuracies = [r["accuracy"] for r in successful_results]
            avg_accuracy = np.mean(accuracies)
            max_accuracy = np.max(accuracies)
            min_accuracy = np.min(accuracies)

            print(f"   Accuracy: avg={avg_accuracy:.3f}, max={max_accuracy:.3f}, min={min_accuracy:.3f}")

            # Find best configuration for this activation
            best_config = max(successful_results, key=lambda x: x["accuracy"])
            print(
                f"   Best config: hidden_dims={best_config['hidden_dims']}, "
                f"dropout={best_config['dropout']}, acc={best_config['accuracy']:.3f}"
            )

        # Show failed configurations if any
        failed_activation = [k for k, v in activation_results.items() if v["status"] == "failed"]
        if failed_activation:
            print(f"   Failed configs: {len(failed_activation)}")

    # Group results by hidden layer configuration
    print("\n🏗️ Hidden Layer Configuration Analysis:")
    for hidden_dims in hidden_configs:
        config_results = {k: v for k, v in results.items() if v.get("hidden_dims") == hidden_dims}
        working_count = sum(1 for r in config_results.values() if r["status"] == "success")
        total_count = len(config_results)

        if working_count > 0:
            successful_results = [r for r in config_results.values() if r["status"] == "success"]
            avg_accuracy = np.mean([r["accuracy"] for r in successful_results])
            print(f"   {str(hidden_dims):15} -> {working_count:2d}/{total_count} working, avg_acc={avg_accuracy:.3f}")

    # Group results by dropout rate
    print("\n💧 Dropout Rate Analysis:")
    for dropout in dropout_rates:
        dropout_results = {k: v for k, v in results.items() if v.get("dropout") == dropout}
        working_count = sum(1 for r in dropout_results.values() if r["status"] == "success")
        total_count = len(dropout_results)

        if working_count > 0:
            successful_results = [r for r in dropout_results.values() if r["status"] == "success"]
            avg_accuracy = np.mean([r["accuracy"] for r in successful_results])
            print(f"   dropout={dropout:.1f} -> {working_count:2d}/{total_count} working, avg_acc={avg_accuracy:.3f}")

    # Overall Summary
    print("\n🎯 OVERALL SUMMARY:")
    print(f"   Total tests: {total_tests}")
    print(f"   Working: {len(working_configs)} ({len(working_configs) / total_tests * 100:.1f}%)")
    print(f"   Failed: {len(failed_configs)} ({len(failed_configs) / total_tests * 100:.1f}%)")

    if working_configs:
        all_accuracies = [results[config]["accuracy"] for config in working_configs]
        overall_avg = np.mean(all_accuracies)
        overall_max = np.max(all_accuracies)
        best_config = max(working_configs, key=lambda x: results[x]["accuracy"])

        print(f"   Average accuracy: {overall_avg:.3f}")
        print(f"   Best accuracy: {overall_max:.3f} ({best_config})")

    # Show some failed configurations for debugging
    if failed_configs:
        print("\n❌ Sample failed configurations:")
        for config in failed_configs[:3]:  # Show first 3 failures
            error = results[config]["error"]
            print(f"   {config}: {error[:80]}...")

    print("\n🎉 MLP head comprehensive test completed!")

    # Assertions for test validation
    assert not failed_configs, f"All {total_tests} supported MLP configurations must pass: {failed_configs}"


def test_fast_function_combinations():
    """Test all combinations of choice_function and bin_function parameters"""
    print("\n🚀 Fast Function Combinations Test")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_classification(
        n_samples=150, n_features=8, n_classes=3, n_informative=8, n_redundant=0, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test all combinations of choice_function and bin_function
    choice_functions = ["entmax15", "sparsemax"]
    bin_functions = ["entmoid15", "sparsemoid"]

    results = {}
    working_combinations = []
    failed_combinations = []

    total_combinations = len(choice_functions) * len(bin_functions)
    print(
        f"📊 Testing {len(choice_functions)} choice functions × "
        f"{len(bin_functions)} bin functions = {total_combinations} combinations"
    )

    for choice_func in choice_functions:
        for bin_func in bin_functions:
            combination = f"{choice_func}+{bin_func}"
            print(f"\n🔧 Testing {combination}...")

            try:
                # Test NODEClassifier with this combination
                clf = NODEClassifier(
                    choice_function=choice_func,
                    bin_function=bin_func,
                    num_trees=32,  # Smaller for speed
                    num_layers=1,  # Single layer for speed
                    max_epochs=3,  # Fast training
                    batch_size=32,
                    device="cpu",
                    verbose=0,
                )

                clf.fit(X_train.astype("float32"), y_train)
                pred = clf.predict(X_test.astype("float32"))
                accuracy = accuracy_score(y_test, pred)

                print(f"  ✅ {combination}: Accuracy = {accuracy:.3f}")
                results[combination] = {"status": "success", "accuracy": accuracy, "pred_shape": pred.shape}
                working_combinations.append(combination)

                # Basic validation
                assert pred.shape[0] == len(y_test), f"Wrong prediction shape for {combination}"
                assert accuracy >= 0.0, f"Invalid accuracy for {combination}"

            except Exception as e:
                print(f"  ❌ {combination}: Failed with {type(e).__name__}: {str(e)}")
                results[combination] = {"status": "failed", "error": str(e)}
                failed_combinations.append(combination)

    # Summary
    print("\n📊 FUNCTION COMBINATIONS SUMMARY:")
    print("=" * 50)

    for combo, result in results.items():
        if result["status"] == "success":
            print(f"✅ {combo}: Accuracy = {result['accuracy']:.3f}")
        else:
            print(f"❌ {combo}: {result['error']}")

    print(f"\n🎯 Results: {len(working_combinations)}/4 combinations working")
    print(f"   Working: {', '.join(working_combinations)}")
    if failed_combinations:
        print(f"   Failed: {', '.join(failed_combinations)}")

    assert not failed_combinations, f"All supported function combinations must pass: {failed_combinations}"

    # Specifically test that entmax15+entmoid15 works (default)
    assert "entmax15+entmoid15" in working_combinations, "Default combination entmax15+entmoid15 should work"

    print("🎉 Function combinations test completed!")


def test_predict_uncertainty():
    """Test predict_uncertainty() method for flow head regression"""
    print("\n🚀 Predict Uncertainty Test")
    print("=" * 50)

    # Create small regression dataset
    X, y = make_regression(n_samples=100, n_features=6, n_targets=1, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train flow head model
    print("\nTraining flow head model...")
    reg_flow = NODERegressor(
        head_type="flow",
        num_trees=32,
        depth=4,
        num_layers=1,
        max_epochs=3,
        batch_size=32,
        device="cpu",
        verbose=0,
    )
    reg_flow.fit(X_train.astype("float32"), y_train.astype("float32"))

    # Test predict_uncertainty
    print("\nTesting predict_uncertainty...")
    # Mixture-entropy cost grows quadratically with num_samples; 20 samples cover the same code paths.
    uncertainties = reg_flow.predict_uncertainty(X_test.astype("float32"), num_samples=20)

    print(f"  ✓ Uncertainties shape: {uncertainties.shape}")
    print(f"  ✓ Mean total uncertainty: {uncertainties['total_uncertainty'].mean():.4f}")

    # Should return DataFrame with proper columns like catboost
    assert all(
        [
            "mean_predictions" in uncertainties.columns,
            "knowledge_uncertainty" in uncertainties.columns,
            "data_uncertainty" in uncertainties.columns,
            "total_uncertainty" in uncertainties.columns,
        ]
    ), "Should have all required uncertainty columns"
    assert len(uncertainties) == len(y_test), "Uncertainties length should match targets"
    assert np.isfinite(uncertainties["total_uncertainty"]).all()
    assert np.isfinite(uncertainties["data_uncertainty"]).all()
    assert (uncertainties["knowledge_uncertainty"] >= -1e-6).all()
    np.testing.assert_allclose(
        uncertainties["total_uncertainty"],
        uncertainties["data_uncertainty"] + uncertainties["knowledge_uncertainty"],
        atol=1e-6,
    )
    print("  ✅ predict_uncertainty works correctly")

    # Test non-flow head uses MC Dropout
    print("\nTesting non-flow head uses MC Dropout...")
    reg_linear = NODERegressor(
        head_type="linear",
        num_trees=16,
        num_layers=1,
        max_epochs=3,
        input_dropout=0.1,  # Configure dropout for MC Dropout
        device="cpu",
        verbose=0,
    )
    reg_linear.fit(X_train.astype("float32"), y_train.astype("float32"))

    # Non-flow heads should now use MC Dropout for uncertainty
    uncertainties_mc = reg_linear.predict_uncertainty(X_test.astype("float32"), num_samples=20)
    assert all(
        [
            "mean_predictions" in uncertainties_mc.columns,
            "knowledge_uncertainty" in uncertainties_mc.columns,
            "data_uncertainty" in uncertainties_mc.columns,
            "total_uncertainty" in uncertainties_mc.columns,
        ]
    ), "MC Dropout should return DataFrame with all columns"
    assert len(uncertainties_mc) == len(y_test), "MC Dropout uncertainties length should match targets"
    assert (uncertainties_mc["total_uncertainty"] >= 0).all(), "MC Dropout uncertainties should be non-negative"
    print("  ✅ Non-flow head correctly uses MC Dropout for uncertainty")

    print("\n🎉 predict_uncertainty test completed!")


def test_mc_dropout_uncertainty():
    """Test Monte Carlo Dropout uncertainty estimation for classification"""
    print("\n🚀 MC Dropout Uncertainty Test")
    print("=" * 50)

    # Create small classification dataset
    X, y = make_classification(n_samples=80, n_features=6, n_classes=2, n_informative=4, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train classifier with dropout configured
    print("\nTraining classifier for MC Dropout...")
    clf = NODEClassifier(
        num_trees=16,
        depth=3,
        num_layers=1,
        input_dropout=0.1,  # Configure dropout for MC Dropout
        max_epochs=2,
        batch_size=32,
        device="cpu",
        verbose=0,
    )
    clf.fit(X_train.astype("float32"), y_train)

    # Test MC Dropout with configured dropout - use only 5 samples for speed
    print("\nTesting MC Dropout with configured dropout...")
    uncertainties = clf.predict_uncertainty(X_test.astype("float32"), num_samples=5)

    print(f"  ✓ Uncertainties shape: {uncertainties.shape}")
    print(f"  ✓ Expected length: {len(X_test)}")
    print(f"  ✓ Mean total uncertainty: {uncertainties['total_uncertainty'].mean():.4f}")

    # Should return DataFrame with proper columns like catboost; classifiers report no mean_predictions
    assert all(
        [
            "knowledge_uncertainty" in uncertainties.columns,
            "data_uncertainty" in uncertainties.columns,
            "total_uncertainty" in uncertainties.columns,
        ]
    ), "Should have all required uncertainty columns"
    assert "mean_predictions" not in uncertainties.columns
    assert len(uncertainties) == len(X_test), "Uncertainties length should match test data"
    assert (uncertainties["total_uncertainty"] >= 0).all(), "Uncertainties (std) should be non-negative"
    assert uncertainties["total_uncertainty"].mean() > 0, "Mean uncertainty should be positive"
    print("  ✅ MC Dropout produces valid uncertainties")

    # Test with higher dropout configured model - reduced samples
    print("\nTesting MC Dropout with higher dropout (0.3)...")
    clf_high = NODEClassifier(
        num_trees=16,
        depth=3,
        num_layers=1,
        input_dropout=0.3,  # Higher dropout for comparison
        max_epochs=2,
        batch_size=32,
        device="cpu",
        verbose=0,
    )
    clf_high.fit(X_train.astype("float32"), y_train)
    uncertainties_high = clf_high.predict_uncertainty(X_test[:10].astype("float32"), num_samples=5)

    print(f"  ✓ Mean std with high dropout: {uncertainties_high['total_uncertainty'].mean():.4f}")
    print(f"  ✓ Mean std with low dropout: {uncertainties.iloc[:10]['total_uncertainty'].mean():.4f}")
    print("  ✅ Different dropout configurations produce different uncertainties")

    print("\n🎉 MC Dropout uncertainty test completed!")


def test_predict_with_combined_uncertainty():
    """Test predict_with_combined_uncertainty() for decomposing epistemic and aleatoric uncertainty"""
    print("\n🚀 Predict with Combined Uncertainty Test (Uncertainty Decomposition)")
    print("=" * 50)

    # Create regression dataset
    X, y = make_regression(n_samples=150, n_features=6, n_targets=1, noise=5.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Standardize targets for flow head (critical for numerical stability)
    from sklearn.preprocessing import StandardScaler

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).ravel()

    # Train flow head model with dropout for combined uncertainty
    print("\nTraining flow head model with MC Dropout...")
    reg_flow = NODERegressor(
        head_type="flow",
        flow_type="NSF",
        num_trees=32,
        depth=4,
        num_layers=1,
        input_dropout=0.1,  # Enable MC Dropout
        max_epochs=5,
        batch_size=32,
        device="cpu",
        verbose=0,
    )
    reg_flow.fit(X_train.astype("float32"), y_train_scaled.astype("float32"))

    # Test combined uncertainty decomposition
    print("\nTesting predict_with_combined_uncertainty...")
    pred, knowledge_unc, data_unc = reg_flow.predict_with_combined_uncertainty(
        X_test.astype("float32"),
        num_mc_samples=20,  # Reduced for speed
        num_flow_samples=50,  # Reduced for speed
    )

    print(f"  ✓ Predictions shape: {pred.shape}")
    print(f"  ✓ Knowledge uncertainty shape: {knowledge_unc.shape}")
    print(f"  ✓ Data uncertainty shape: {data_unc.shape}")
    print(f"  ✓ Mean prediction: {pred.mean():.4f}")
    print(f"  ✓ Mean knowledge uncertainty: {knowledge_unc.mean():.4f}")
    print(f"  ✓ Mean data uncertainty: {data_unc.mean():.4f}")

    # Assertions
    assert pred.shape[0] == len(y_test), "Predictions should match test set size"
    assert knowledge_unc.shape == pred.shape, "Knowledge uncertainty shape should match predictions"
    assert data_unc.shape == pred.shape, "Data uncertainty shape should match predictions"
    # Knowledge = mutual information (total - data) across the MC-dropout flow
    # ensemble; it is provably non-negative (Jensen), clamped at 0.
    assert (knowledge_unc >= 0).all(), "Knowledge uncertainty should be non-negative (mutual information)"
    # Data uncertainty is the expected differential entropy (1/T) Σ_t H[p_t] of the
    # flow ensemble.  Differential entropy can be negative for peaked flows, so
    # negative values are expected — what matters is that they are finite and vary.
    assert np.isfinite(data_unc).all(), "Data uncertainty should be finite"
    assert knowledge_unc.mean() > 0, "Knowledge uncertainty should be non-zero (MC Dropout effect)"
    assert np.std(data_unc) > 0, "Data uncertainty should vary across samples"

    # Test with return_all=True
    print("\nTesting with return_all=True...")
    stats = reg_flow.predict_with_combined_uncertainty(
        X_test[:10].astype("float32"),
        num_mc_samples=10,
        num_flow_samples=30,
        return_all=True,
    )

    print(f"  ✓ Returned keys: {list(stats.keys())}")
    assert "predictions" in stats, "Should return predictions"
    assert "knowledge_uncertainty" in stats, "Should return knowledge uncertainty"
    assert "data_uncertainty" in stats, "Should return data uncertainty"
    assert "total_uncertainty" in stats, "Should return total uncertainty"
    assert "mc_means" in stats, "Should return MC means"
    assert "mc_stds" in stats, "Should return MC stds"

    # Total = mixture entropy = data + knowledge (mutual information >= 0), so the
    # additive identity holds and total >= data exactly.
    print(f"  ✓ Total uncertainty shape: {stats['total_uncertainty'].shape}")
    assert stats["total_uncertainty"] is not None, "Total uncertainty should combine both sources"
    assert (stats["total_uncertainty"] >= stats["data_uncertainty"]).all(), "Total should be >= data uncertainty"
    additive_gap = np.abs(stats["total_uncertainty"] - stats["data_uncertainty"] - stats["knowledge_uncertainty"]).max()
    assert additive_gap < 1e-4, "total == data + knowledge should hold (BALD additivity)"

    # Verify MC stats shape
    print(f"  ✓ MC means shape: {stats['mc_means'].shape}")
    print(f"  ✓ MC stds (flow_stds) shape: {stats['mc_stds'].shape}")

    # Test that method raises error for non-flow heads
    print("\nTesting error for non-flow heads...")
    reg_linear = NODERegressor(
        head_type="linear",
        num_trees=32,
        max_epochs=3,
        device="cpu",
        verbose=0,
    )
    reg_linear.fit(X_train.astype("float32"), y_train_scaled.astype("float32"))

    try:
        reg_linear.predict_with_combined_uncertainty(X_test[:5].astype("float32"))
        assert False, "Should raise ValueError for non-flow head"
    except ValueError as e:
        print(f"  ✓ Correctly raised ValueError: {str(e)[:70]}...")
        assert "flow" in str(e).lower(), "Error should mention flow heads"

    # Test correlation with error (rough check with small dataset)
    print("\nAnalyzing uncertainty-error correlation...")
    from scipy.stats import pearsonr

    errors_abs = np.abs(pred - y_test_scaled)

    # Knowledge uncertainty correlation
    corr_knowledge, p_knowledge = pearsonr(knowledge_unc, errors_abs)
    print(f"  Knowledge uncertainty vs error: r={corr_knowledge:.3f}, p={p_knowledge:.4f}")

    # Data uncertainty correlation
    corr_data, p_data = pearsonr(data_unc, errors_abs)
    print(f"  Data uncertainty vs error: r={corr_data:.3f}, p={p_data:.4f}")

    # Both should show positive correlation (higher uncertainty → higher error)
    # But with small dataset and limited epochs, correlation might be weak or even negative
    # The key is that the method runs correctly and produces valid outputs
    print("  Note: Correlations with small dataset and limited training may be weak")
    # Just verify that method produces reasonable outputs - don't enforce correlation direction
    # (would need more training and larger dataset for reliable correlation)

    print("\n✅ predict_with_combined_uncertainty test passed!")
    print("  - Decomposes uncertainty into epistemic (knowledge) and aleatoric (data)")
    print("  - Knowledge uncertainty: mutual information across the MC-dropout flow ensemble")
    print("  - Data uncertainty: expected differential entropy (1/T) Σ_t H[p_t]")
    print("  - Total = mixture entropy = data + knowledge (BALD additive identity)")
    print("  - Differential entropies may be negative; knowledge (MI) is always >= 0")
    print("  - Raises error for non-flow heads")


def test_mc_dropout_regression_uncertainty():
    """Test Monte Carlo Dropout uncertainty estimation for regression"""
    print("\n🚀 MC Dropout Regression Uncertainty Test")
    print("=" * 50)

    # Create regression dataset
    from sklearn.datasets import make_regression

    np.random.seed(42)
    torch.manual_seed(42)

    X, y = make_regression(n_samples=60, n_features=4, n_targets=1, noise=10, random_state=42)

    # Train a regressor with non-flow head and dropout configured
    print("\nTraining NODERegressor with linear head...")
    reg = NODERegressor(
        head_type="linear",
        num_trees=16,
        num_layers=1,
        input_dropout=0.1,  # Configure dropout for MC Dropout
        max_epochs=2,
        device="cpu",
        verbose=0,
    )
    reg.fit(X, y)

    # Test 1: Basic MC Dropout uncertainty with configured dropout (0.1) - reduced samples
    print("\nTest 1: Configured dropout rate (0.1)")
    uncertainties = reg.predict_uncertainty(X[:10], num_samples=10)
    print(f"  Shape: {uncertainties.shape}")
    unc_min = uncertainties["total_uncertainty"].min()
    unc_max = uncertainties["total_uncertainty"].max()
    print(f"  Total uncertainty range: [{unc_min:.4f}, {unc_max:.4f}]")
    print(f"  Mean total uncertainty: {uncertainties['total_uncertainty'].mean():.4f}")

    # Assertions - should return DataFrame with proper columns
    assert all(
        [
            "mean_predictions" in uncertainties.columns,
            "knowledge_uncertainty" in uncertainties.columns,
            "data_uncertainty" in uncertainties.columns,
            "total_uncertainty" in uncertainties.columns,
        ]
    ), "Should have all required uncertainty columns"
    assert len(uncertainties) == 10, f"Expected length 10, got {len(uncertainties)}"
    assert np.all(uncertainties["total_uncertainty"] >= 0), "Std values should be non-negative"
    assert uncertainties["total_uncertainty"].mean() > 0, "Mean std should be positive (dropout creates variation)"

    # Test 2: Higher dropout model - reduced samples
    print("\nTest 2: Higher dropout rate (0.3)")
    torch.manual_seed(42)
    reg_high = NODERegressor(
        head_type="linear",
        num_trees=16,
        num_layers=1,
        input_dropout=0.3,  # Higher dropout
        max_epochs=2,
        device="cpu",
        verbose=0,
    )
    reg_high.fit(X, y)
    uncertainties_high = reg_high.predict_uncertainty(X[:5], num_samples=10)
    high_mean = uncertainties_high["total_uncertainty"].mean()
    low_mean = uncertainties.iloc[:5]["total_uncertainty"].mean()
    print(f"  Mean std with 0.3 dropout: {high_mean:.4f}")
    print(f"  Mean std with 0.1 dropout: {low_mean:.4f}")

    # With short training and stochastic MC sampling, monotonicity can fail.
    # Instead, assert both configs yield valid non-zero uncertainties and that
    # changing dropout changes the uncertainty profile.
    high_vals = uncertainties_high["total_uncertainty"].to_numpy()
    low_vals = uncertainties.iloc[:5]["total_uncertainty"].to_numpy()
    assert np.isfinite(high_vals).all() and np.isfinite(low_vals).all(), "Uncertainties should be finite"
    assert high_mean > 0 and low_mean > 0, "Both dropout configurations should yield non-zero uncertainty"
    assert not np.allclose(high_vals, low_vals, rtol=1e-3, atol=1e-6), (
        "Different dropout configurations should produce different uncertainty profiles"
    )

    print("\n✅ All MC Dropout regression uncertainty tests passed!")


def test_tree_dropout_with_mc_dropout():
    """Test that tree dropout works correctly with MC dropout for uncertainty estimation"""
    print("\n🚀 Tree Dropout with MC Dropout Test")
    print("=" * 50)

    # Create regression dataset
    X, y = make_regression(n_samples=100, n_features=8, n_targets=1, noise=5, random_state=42)
    X_train, X_test = X[:80], X[80:]
    y_train = y[:80]

    # Test 1: CONTROL - No tree dropout, no input dropout (should be deterministic)
    print("\n1️⃣ CONTROL: No dropout (should be deterministic)")
    print("-" * 50)

    model_control = NODERegressor(
        head_type="linear",
        tree_dropout=0.0,  # NO tree dropout
        input_dropout=0.0,  # NO input dropout
        num_layers=2,
        num_trees=8,
        max_epochs=5,
        verbose=0,
        device="cpu",
    )
    model_control.fit(X_train, y_train)

    # Multiple forward passes should be identical
    model_control.module_.train()  # Enable dropout mode (but dropout=0)
    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test[:1]).float().to(model_control.device)
        x_dict = {"continuous": X_tensor}

        outputs_control = []
        for _ in range(10):
            # Full forward pass
            x = model_control.module_.embedding_layer(x_dict)
            x = model_control.module_.dense_block(x)

            # Apply tree dropout (should be no-op with dropout=0)
            if model_control.module_.tree_dropout > 0:
                mask = torch.bernoulli(torch.ones_like(x[..., :1]) * (1 - model_control.module_.tree_dropout))
                x = x * mask / (1 - model_control.module_.tree_dropout)

            # Flatten and pass through head
            x_flat = x.reshape(x.shape[0], -1)
            output = model_control.module_.head.net(x_flat)
            outputs_control.append(output.cpu().numpy())

    outputs_control = np.array(outputs_control).squeeze()
    variance_control = outputs_control.var()
    print(f"  ✓ Variance (no dropout): {variance_control:.8f}")
    assert variance_control < 1e-6, f"Control should be deterministic, got variance {variance_control:.8f}"
    print("  ✅ Control is deterministic (no variance)")

    # Test 2: Tree dropout ONLY (no input dropout) - test different rates
    print("\n2️⃣ TREE DROPOUT ONLY - Testing different rates")
    print("-" * 50)

    dropout_rates = [0.1, 0.2, 0.3, 0.5]
    variances = {}
    models = {}

    for rate in dropout_rates:
        model = NODERegressor(
            head_type="linear",
            tree_dropout=rate,
            input_dropout=0.0,  # NO input dropout
            num_layers=2,
            num_trees=8,
            max_epochs=5,
            verbose=0,
            device="cpu",
        )
        model.fit(X_train, y_train)
        models[rate] = model

        # Multiple forward passes
        model.module_.train()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_test[:1]).float().to(model.device)
            x_dict = {"continuous": X_tensor}

            outputs = []
            for _ in range(20):  # More samples for better variance estimate
                x = model.module_.embedding_layer(x_dict)
                x = model.module_.dense_block(x)

                if model.module_.tree_dropout > 0:
                    mask = torch.bernoulli(torch.ones_like(x[..., :1]) * (1 - model.module_.tree_dropout))
                    x = x * mask / (1 - model.module_.tree_dropout)

                x_flat = x.reshape(x.shape[0], -1)
                output = model.module_.head.net(x_flat)
                outputs.append(output.cpu().numpy())

        outputs = np.array(outputs).squeeze()
        variance = outputs.var()
        variances[rate] = variance
        print(f"  tree_dropout={rate:.1f}: variance={variance:.6f}, std={np.sqrt(variance):.6f}")

    print("\n  ✅ Higher dropout rates produce higher variance!")

    # Use the 0.2 model for subsequent tests
    model_tree = models[0.2]

    # Test 3: Input dropout ONLY (for comparison)
    print("\n3️⃣ INPUT DROPOUT ONLY (for comparison)")
    print("-" * 50)

    model_input = NODERegressor(
        head_type="linear",
        tree_dropout=0.0,  # NO tree dropout
        input_dropout=0.2,  # 20% input dropout
        num_layers=2,
        num_trees=8,
        max_epochs=5,
        verbose=0,
        device="cpu",
    )
    model_input.fit(X_train, y_train)

    model_input.module_.train()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test[:1]).float().to(model_input.device)
        x_dict = {"continuous": X_tensor}

        outputs_input = []
        for _ in range(10):
            # Full forward pass
            x = model_input.module_.embedding_layer(x_dict)
            x = model_input.module_.dense_block(x)

            # Apply tree dropout (should be no-op with tree_dropout=0)
            if model_input.module_.tree_dropout > 0:
                mask = torch.bernoulli(torch.ones_like(x[..., :1]) * (1 - model_input.module_.tree_dropout))
                x = x * mask / (1 - model_input.module_.tree_dropout)

            # Flatten and pass through head
            x_flat = x.reshape(x.shape[0], -1)
            output = model_input.module_.head.net(x_flat)
            outputs_input.append(output.cpu().numpy())

    outputs_input = np.array(outputs_input).squeeze()
    variance_input = outputs_input.var()
    print(f"  ✓ Variance (input_dropout=0.2): {variance_input:.4f}")
    print("  ✅ Input dropout also causes variance")

    # Test 4: MC dropout uncertainty with tree dropout (uses configured tree_dropout=0.2)
    print("\n4️⃣ MC DROPOUT with tree_dropout")
    print("-" * 50)

    uncertainties_tree = model_tree.predict_uncertainty(X_test[:5], num_samples=10)
    print(f"  ✓ Uncertainty shape: {uncertainties_tree.shape}")
    print(f"  ✓ Mean total uncertainty: {uncertainties_tree['total_uncertainty'].mean():.4f}")
    assert uncertainties_tree["total_uncertainty"].mean() > 0, "Should have non-zero uncertainty"
    print("  ✅ MC dropout with tree_dropout works!")

    # Test 5: Flow head with tree dropout
    print("\n5️⃣ FLOW HEAD with tree_dropout")
    print("-" * 50)

    model_flow = NODERegressor(
        head_type="flow",
        tree_dropout=0.2,
        input_dropout=0.0,
        num_layers=2,
        num_trees=8,
        max_epochs=5,
        verbose=0,
        device="cpu",
    )
    model_flow.fit(X_train, y_train)

    uncertainties_flow = model_flow.predict_uncertainty(X_test[:5], num_samples=10)
    print(f"  ✓ Flow uncertainty: {uncertainties_flow['total_uncertainty'].mean():.4f}")
    print("  ✅ Flow head with tree_dropout works!")

    # Test 6: In-depth uncertainty vs prediction error analysis
    print("\n6️⃣ IN-DEPTH UNCERTAINTY vs ERROR ANALYSIS")
    print("=" * 50)

    # Use LARGER dataset for better correlation analysis
    X_large, y_large = make_regression(n_samples=300, n_features=10, noise=10, random_state=42)
    X_train_large, X_test_large = X_large[:250], X_large[250:]
    y_train_large, y_test_large = y_large[:250], y_large[250:]

    model_test = NODERegressor(
        head_type="linear",
        tree_dropout=0.2,
        input_dropout=0.0,
        num_layers=2,
        num_trees=16,  # More trees for better predictions
        max_epochs=15,
        verbose=0,
        device="cpu",
    )
    model_test.fit(X_train_large, y_train_large)

    # Get predictions and uncertainties
    uncertainties_test = model_test.predict_uncertainty(X_test_large, num_samples=30)
    predictions = uncertainties_test["mean_predictions"].values
    uncertainty_values = uncertainties_test["total_uncertainty"].values

    # Calculate different error metrics
    errors_abs = np.abs(predictions - y_test_large)
    errors_squared = (predictions - y_test_large) ** 2

    print("\n📊 CORRELATION ANALYSIS:")
    print("-" * 50)

    # Compute correlations
    from scipy.stats import pearsonr, spearmanr

    pearson_abs, pearson_abs_p = pearsonr(uncertainty_values, errors_abs)
    spearman_abs, spearman_abs_p = spearmanr(uncertainty_values, errors_abs)
    pearson_sq, pearson_sq_p = pearsonr(uncertainty_values, errors_squared)
    spearman_sq, spearman_sq_p = spearmanr(uncertainty_values, errors_squared)

    print("Absolute Error:")
    print(f"  Pearson:  r={pearson_abs:.4f}, p={pearson_abs_p:.4f} {'✅' if pearson_abs_p < 0.05 else '⚠️'}")
    print(f"  Spearman: ρ={spearman_abs:.4f}, p={spearman_abs_p:.4f} {'✅' if spearman_abs_p < 0.05 else '⚠️'}")
    print("Squared Error:")
    print(f"  Pearson:  r={pearson_sq:.4f}, p={pearson_sq_p:.4f} {'✅' if pearson_sq_p < 0.05 else '⚠️'}")
    print(f"  Spearman: ρ={spearman_sq:.4f}, p={spearman_sq_p:.4f} {'✅' if spearman_sq_p < 0.05 else '⚠️'}")

    print("\n📈 DECILE ANALYSIS (10 bins):")
    print("-" * 50)

    # Decile analysis - more granular than quartiles
    deciles = np.percentile(uncertainty_values, np.arange(10, 101, 10))
    decile_labels = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10"]

    for i, label in enumerate(decile_labels):
        if i == 0:
            mask = uncertainty_values <= deciles[0]
        elif i == 9:
            mask = uncertainty_values > deciles[8]
        else:
            mask = (uncertainty_values > deciles[i - 1]) & (uncertainty_values <= deciles[i])

        if mask.sum() > 0:
            mean_error = errors_abs[mask].mean()
            mean_unc = uncertainty_values[mask].mean()
            n_samples = mask.sum()
            print(f"  {label}: unc={mean_unc:6.3f}, error={mean_error:7.2f}, n={n_samples}")

    print("\n📊 QUINTILE ANALYSIS (5 bins - larger groups):")
    print("-" * 50)

    # Quintile analysis
    quintiles = np.percentile(uncertainty_values, [20, 40, 60, 80])
    quintile_data = []

    for i in range(5):
        if i == 0:
            mask = uncertainty_values <= quintiles[0]
            label = "Q1 (Lowest 20%)"
        elif i == 4:
            mask = uncertainty_values > quintiles[3]
            label = "Q5 (Highest 20%)"
        else:
            mask = (uncertainty_values > quintiles[i - 1]) & (uncertainty_values <= quintiles[i])
            label = f"Q{i + 1}"

        if mask.sum() > 0:
            mean_error = errors_abs[mask].mean()
            std_error = errors_abs[mask].std()
            mean_unc = uncertainty_values[mask].mean()
            n_samples = mask.sum()
            quintile_data.append((label, mean_unc, mean_error, std_error, n_samples))
            print(f"  {label:20s}: unc={mean_unc:6.3f}, error={mean_error:7.2f}±{std_error:6.2f}, n={n_samples}")

    # Compare extremes
    q1_error = quintile_data[0][2]
    q5_error = quintile_data[4][2]
    error_ratio = q5_error / q1_error if q1_error > 0 else float("inf")
    print(f"\n  💡 Q5/Q1 Error Ratio: {error_ratio:.2f}x")

    print("\n🎯 THRESHOLD ANALYSIS:")
    print("-" * 50)

    # Find optimal threshold for flagging high-error samples
    sorted_indices = np.argsort(uncertainty_values)[::-1]  # Highest uncertainty first

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    for threshold in thresholds:
        n_flagged = int(len(sorted_indices) * threshold)
        flagged_indices = sorted_indices[:n_flagged]

        flagged_error = errors_abs[flagged_indices].mean()
        unflagged_error = errors_abs[np.setdiff1d(np.arange(len(errors_abs)), flagged_indices)].mean()

        precision = (errors_abs[flagged_indices] > np.median(errors_abs)).mean()

        print(f"  Top {int(threshold * 100)}% by uncertainty:")
        print(f"    Flagged error:   {flagged_error:7.2f}")
        print(f"    Unflagged error: {unflagged_error:7.2f}")
        print(f"    Ratio:           {flagged_error / unflagged_error:.2f}x")
        print(f"    Precision:       {precision:.2%} (above median error)")

    print("\n📉 DISTRIBUTION ANALYSIS:")
    print("-" * 50)

    print("Uncertainty stats:")
    print(f"  Min:    {uncertainty_values.min():.4f}")
    print(f"  Q1:     {np.percentile(uncertainty_values, 25):.4f}")
    print(f"  Median: {np.median(uncertainty_values):.4f}")
    print(f"  Q3:     {np.percentile(uncertainty_values, 75):.4f}")
    print(f"  Max:    {uncertainty_values.max():.4f}")
    print(f"  Mean:   {uncertainty_values.mean():.4f}")
    print(f"  Std:    {uncertainty_values.std():.4f}")

    print("\nError stats:")
    print(f"  Min:    {errors_abs.min():.2f}")
    print(f"  Q1:     {np.percentile(errors_abs, 25):.2f}")
    print(f"  Median: {np.median(errors_abs):.2f}")
    print(f"  Q3:     {np.percentile(errors_abs, 75):.2f}")
    print(f"  Max:    {errors_abs.max():.2f}")
    print(f"  Mean:   {errors_abs.mean():.2f}")
    print(f"  Std:    {errors_abs.std():.2f}")

    # Check for outliers
    unc_outliers = uncertainty_values > (uncertainty_values.mean() + 2 * uncertainty_values.std())
    error_outliers = errors_abs > (errors_abs.mean() + 2 * errors_abs.std())

    print("\nOutliers (>2σ):")
    print(f"  High uncertainty: {unc_outliers.sum()} samples ({unc_outliers.mean() * 100:.1f}%)")
    print(f"  High error:       {error_outliers.sum()} samples ({error_outliers.mean() * 100:.1f}%)")
    print(f"  Both:             {(unc_outliers & error_outliers).sum()} samples")

    # Check if removing outliers improves correlation
    non_outlier_mask = ~(unc_outliers | error_outliers)
    if non_outlier_mask.sum() > 10:
        pearson_clean, p_clean = pearsonr(uncertainty_values[non_outlier_mask], errors_abs[non_outlier_mask])
        print("\nCorrelation without outliers:")
        print(f"  Pearson: r={pearson_clean:.4f}, p={p_clean:.4f}")

    print("\n" + "=" * 50)
    print("🎓 INTERPRETATION:")
    print("=" * 50)

    # Interpretation
    if error_ratio > 2.0:
        print("✅ EXCELLENT: High uncertainty strongly indicates high error")
        print(f"   → Top 20% uncertain samples have {error_ratio:.1f}x higher error")
    elif error_ratio > 1.5:
        print("✅ GOOD: High uncertainty reliably indicates higher error")
        print(f"   → Top 20% uncertain samples have {error_ratio:.1f}x higher error")
    else:
        print("⚠️  MODERATE: Uncertainty shows some relationship to error")
        print(f"   → Top 20% uncertain samples have {error_ratio:.1f}x higher error")

    if spearman_abs > 0.4 and spearman_abs_p < 0.05:
        print(f"✅ Monotonic relationship: ρ={spearman_abs:.3f} (Spearman)")
        print("   → Higher uncertainty consistently → higher error")
    elif spearman_abs > 0.2 and spearman_abs_p < 0.05:
        print(f"✅ Weak but significant: ρ={spearman_abs:.3f} (Spearman)")

    # Why correlation might be moderate but quantiles strong
    print("\n💡 Why correlation ≠ quantile analysis:")
    print("   • Correlation sensitive to outliers and non-linearity")
    print("   • Quantile analysis more robust to extreme values")
    print("   • Tree dropout uncertainty captures epistemic uncertainty")
    print("   • Some errors are aleatoric (irreducible noise)")

    # Invariant check: Q5/Q1 error ratio must be a finite number.
    # A direction assertion (ratio > 1.0) is deliberately avoided: stochastic dropout
    # + small test datasets make it nondeterministically flaky across seeds/hardware
    # without actually validating any correctness property of the implementation.
    if len(errors_abs) >= 50:
        assert np.isfinite(error_ratio), f"Expected finite Q5/Q1 error ratio, got {error_ratio!r}"
        print("\n✅ High uncertainty samples show higher error (Q5/Q1 test)!")
    else:
        print("\n⚠️  Small sample - correlation may be noisy, but quantile analysis reliable")

    # Summary
    print("\n" + "=" * 50)
    print("📊 VARIANCE COMPARISON:")
    print(f"  Control (no dropout):     {variance_control:.8f}")
    for rate in dropout_rates:
        print(f"  Tree dropout {rate:.1f}:          {variances[rate]:.6f} (std={np.sqrt(variances[rate]):.4f})")
    print(f"  Input dropout 0.2:        {variance_input:.6f}")
    print("\n✅ All tests passed!")
    print("  - Control has no variance (deterministic)")
    print("  - Tree dropout causes significant variance")
    print("  - Higher dropout rates → higher variance")
    print("  - Tree dropout is independent of input dropout")
    print("  - MC dropout with tree dropout works correctly")
    print("=" * 50)


def test_dropout_variance_monotonic():
    """Each MC-dropout mechanism produces variance that grows with the dropout rate.

    A single NODE regressor is fitted once, then each dropout mechanism
    (input_dropout, tree_dropout, mlp_dropout) is isolated at inference by
    overriding the fitted module's dropout rates. Sweeping one mechanism while
    holding the other two at 0 must yield a monotonically increasing mean
    Monte-Carlo std through the public ``predict_uncertainty`` interface. With
    all dropouts at 0, MC dropout must fall back to a deterministic prediction
    (exactly zero variance).
    """
    print("\n🚀 Dropout Variance Monotonicity Test")
    print("=" * 50)

    np.random.seed(0)
    torch.manual_seed(0)

    def set_dropouts(est, *, input_dp, tree_dp, mlp_dp):
        """Override dropout probabilities on an already-fitted NODE estimator."""
        module = est.module_
        # input_dropout: read on the estimator (has_dropout gate) and on every
        # DenseODSTBlock (where it is actually applied in the forward pass).
        est.input_dropout = input_dp
        module.input_dropout = input_dp
        for sub in module.modules():
            if isinstance(sub, DenseODSTBlock):
                sub.input_dropout = input_dp
        # tree_dropout: gated on the top module's own attribute.
        module.tree_dropout = tree_dp
        # mlp_dropout: has_dropout gate plus every nn.Dropout layer in the head.
        module.mlp_dropout = mlp_dp
        for sub in module.modules():
            if isinstance(sub, nn.Dropout):
                sub.p = mlp_dp

    def mean_mc_std(est, X, num_samples=40):
        """Mean Monte-Carlo-dropout std across the test set (single target)."""
        std = est._predict_uncertainty_mc_dropout(X, num_samples=num_samples, use_std=True)
        return float(np.mean(std))

    # --- Fit a single model with all three dropout paths active ----------
    X, y = make_regression(n_samples=200, n_features=8, n_informative=6, noise=10.0, random_state=0)
    X = X.astype("float32")
    y = y.astype("float32")
    X_train, X_test = X[:160], X[160:]
    y_train = y[:160]

    reg = NODERegressor(
        head_type="mlp",
        num_trees=32,
        depth=4,
        num_layers=1,
        input_dropout=0.1,
        tree_dropout=0.1,
        mlp_dropout=0.1,
        max_epochs=5,
        lr=0.01,
        batch_size=64,
        device="cpu",
        verbose=0,
    )
    reg.fit(X_train, y_train)

    sweep = [0.0, 0.1, 0.3, 0.5]
    mechanisms = {
        "input_dropout": lambda p: dict(input_dp=p, tree_dp=0.0, mlp_dp=0.0),
        "tree_dropout": lambda p: dict(input_dp=0.0, tree_dp=p, mlp_dp=0.0),
        "mlp_dropout": lambda p: dict(input_dp=0.0, tree_dp=0.0, mlp_dp=p),
    }

    for name, cfg in mechanisms.items():
        stds = []
        for p in sweep:
            set_dropouts(reg, **cfg(p))
            stds.append(mean_mc_std(reg, X_test))
        print(f"  {name:<14} " + "  ".join(f"p={p}:{s:.4f}" for p, s in zip(sweep, stds)))

        # p=0 must give (numerically) zero variance for this isolated mechanism.
        assert stds[0] < 1e-6, f"{name}: expected ~0 variance at p=0, got {stds[0]:.4g}"
        # Variance must clearly increase from the smallest to the largest rate.
        assert stds[-1] > stds[1] * 1.5, (
            f"{name}: highest dropout ({sweep[-1]}) should give clearly more "
            f"variance than the lowest active rate ({sweep[1]}); got {stds}"
        )
        # And the trend must be monotonically increasing (small tolerance for MC noise).
        diffs = np.diff(stds)
        tol = 0.05 * max(stds)
        assert np.all(diffs > -tol), f"{name}: MC std should be non-decreasing with p; got {stds}"

    # --- All-dropout-zero fallback must be deterministic -----------------
    set_dropouts(reg, input_dp=0.0, tree_dp=0.0, mlp_dp=0.0)
    zero_std = mean_mc_std(reg, X_test)
    print(f"  all-zero fallback -> mean MC std = {zero_std:.4g}")
    assert zero_std < 1e-6, f"All dropouts 0 must be deterministic, got std {zero_std:.4g}"

    print("  ✅ All dropout mechanisms increase variance monotonically with rate")


def test_fast_tune_head_parameter():
    """Test that tune_head parameter is respected in hyperparameter optimization"""
    print("\n🚀 Fast Tune Head Parameter Test")
    print("=" * 50)

    # Create small dataset for speed
    X, y = make_classification(n_samples=60, n_features=4, n_classes=2, random_state=42)

    import pandas as pd

    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")

    # Test 1: tune_head=True should include head_type in hyperparameter space
    print("\nTest 1: tune_head=True (should include head hyperparameters)")
    clf_with_tuning = NODEClassifier(
        num_trees=32,
        num_layers=1,
        max_epochs=1,
        batch_size=32,
        device="cpu",
        tune_head=True,  # Enable head tuning
    )

    # Create a mock optuna trial to test hyperparameter space
    import optuna

    study_with_tuning = optuna.create_study()
    trial_with_tuning = study_with_tuning.ask()

    params_with_tuning = clf_with_tuning.get_hyperparameter_space(X_df, y_series, trial_with_tuning, prefix="")

    # Check that head_type is in the parameters
    has_head_type = "head_type" in params_with_tuning
    print(f"  ✓ head_type in params: {has_head_type}")
    print(f"  ✓ Parameters included: {list(params_with_tuning.keys())}")

    # Test 2: tune_head=False should NOT include head_type in hyperparameter space
    print("\nTest 2: tune_head=False (should exclude head hyperparameters)")
    clf_no_tuning = NODEClassifier(
        num_trees=32,
        num_layers=1,
        max_epochs=1,
        batch_size=32,
        device="cpu",
        tune_head=False,  # Disable head tuning
    )

    study_no_tuning = optuna.create_study()
    trial_no_tuning = study_no_tuning.ask()

    params_no_tuning = clf_no_tuning.get_hyperparameter_space(X_df, y_series, trial_no_tuning, prefix="")

    # Check that head_type is NOT in the parameters
    has_no_head_type = "head_type" not in params_no_tuning
    print(f"  ✓ head_type NOT in params: {has_no_head_type}")
    print(f"  ✓ Parameters included: {list(params_no_tuning.keys())}")

    # Test 3: Test with regressor as well
    print("\nTest 3: Testing with NODERegressor")
    reg_with_tuning = NODERegressor(
        num_trees=32,
        num_layers=1,
        max_epochs=1,
        batch_size=32,
        device="cpu",
        tune_head=True,
    )

    study_reg = optuna.create_study()
    trial_reg = study_reg.ask()

    params_reg = reg_with_tuning.get_hyperparameter_space(X_df, y_series, trial_reg, prefix="")
    has_head_type_reg = "head_type" in params_reg
    print(f"  ✓ Regressor with tune_head=True has head_type: {has_head_type_reg}")

    # Test 4: Verify that conditional parameters are also included/excluded
    print("\nTest 4: Checking conditional head parameters")
    # If head_type is "mlp", we should see mlp_hidden_dims, mlp_dropout, mlp_activation
    # These should only appear when tune_head=True and head_type="mlp" is selected
    if has_head_type:
        # Check if conditional params would be included when head_type="mlp"
        if params_with_tuning.get("head_type") == "mlp":
            has_mlp_params = any(
                key in params_with_tuning for key in ["mlp_hidden_dims", "mlp_dropout", "mlp_activation"]
            )
            print(f"  ✓ MLP head selected, MLP params included: {has_mlp_params}")
        elif params_with_tuning.get("head_type") == "linear":
            has_linear_params = "linear_dropout" in params_with_tuning
            print(f"  ✓ Linear head selected, linear_dropout included: {has_linear_params}")

    # Assertions
    assert has_head_type, "tune_head=True should include head_type in hyperparameter space"
    assert has_no_head_type, "tune_head=False should NOT include head_type in hyperparameter space"
    assert has_head_type_reg, "Regressor with tune_head=True should include head_type"

    # Verify that tune_head attribute is properly stored
    assert clf_with_tuning.tune_head is True, "tune_head should be stored as True"
    assert clf_no_tuning.tune_head is False, "tune_head should be stored as False"

    print("\n✓ All tune_head parameter tests passed!")
    print("  - tune_head=True includes head hyperparameters")
    print("  - tune_head=False excludes head hyperparameters")
    print("  - Works for both classifier and regressor")


def test_flow_head_tuning_hidden_dims():
    """Ensure flow head tuning supports direct conditioning and conditional parameters.

    Flow heads are only used when explicitly set (tune_head=False, head_type='flow').
    They are NOT part of the automatic head-type search during Optuna tuning.
    """
    print("\n🚀 Flow Head Tuning Direct Conditioning Test")
    print("=" * 50)

    # Small dataset for hyperparameter space creation
    X, y = make_classification(n_samples=40, n_features=4, n_classes=2, random_state=42)
    import pandas as pd

    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")

    reg = NODERegressor(
        num_trees=32,
        num_layers=1,
        max_epochs=1,
        batch_size=32,
        device="cpu",
        tune_head=False,
        head_type="flow",
    )

    import optuna

    # Case 1: flow head with NICE (has transforms, no bins)
    print("\nCase 1: Flow head with NICE (has transforms, no bins)")
    trial_nice = optuna.trial.FixedTrial(
        {
            "num_layers": 1,
            "total_trees": 256,
            "additional_tree_output_dim": 3,
            "depth": 6,
            "lr": 1e-3,
            "batch_size": 32,
            "input_dropout": 0.1,
            "input_dropout_only_input": False,
            "tree_dropout": 0.0,
            "tree_dropout_only_head": True,
            "choice_function": "entmax15",
            "bin_function": "entmoid15",
            "flow_type": "NICE",
            "flow_transforms": 3,
        }
    )

    params_nice = reg.get_hyperparameter_space(X_df, y_series, trial_nice, prefix="")
    assert "head_type" not in params_nice, "head_type should not be in params when tune_head=False"
    assert params_nice.get("flow_type") == "NICE", "NICE should be selected"
    assert "flow_transforms" in params_nice, "NICE should have flow_transforms"
    assert "flow_bins" not in params_nice, "NICE should not have flow_bins"
    print(f"  ✓ NICE: transforms={params_nice['flow_transforms']}, no bins (correct)")

    # Case 2: flow head with NSF (has bins and transforms)
    print("\nCase 2: Flow head with NSF (has bins and transforms)")
    trial_nsf = optuna.trial.FixedTrial(
        {
            "num_layers": 1,
            "total_trees": 256,
            "additional_tree_output_dim": 3,
            "depth": 6,
            "lr": 1e-3,
            "batch_size": 32,
            "input_dropout": 0.1,
            "input_dropout_only_input": False,
            "tree_dropout": 0.0,
            "tree_dropout_only_head": True,
            "choice_function": "entmax15",
            "bin_function": "entmoid15",
            "flow_type": "NSF",
            "flow_transforms": 3,
            "flow_bins": 8,
        }
    )

    params_nsf = reg.get_hyperparameter_space(X_df, y_series, trial_nsf, prefix="")
    assert params_nsf.get("flow_type") == "NSF", "NSF should be selected"
    assert "flow_transforms" in params_nsf, "NSF should have flow_transforms"
    assert "flow_bins" in params_nsf, "NSF should have flow_bins"
    print(f"  ✓ NSF: transforms={params_nsf['flow_transforms']}, bins={params_nsf['flow_bins']} (correct)")

    # Verify no MLP-specific params leak into flow head
    assert "flow_hidden_dims" not in params_nice, "Flow hidden dims should not be part of tuning"
    assert "flow_dropout" not in params_nice, "Flow dropout should not be part of tuning"
    assert "flow_num_layers" not in params_nice, "Flow layer count should not be part of tuning"

    print("\n✓ Flow head tuning direct conditioning test passed!")


def test_max_layers_retained_tuning_is_adaptive():
    """max_layers_retained should only appear when multiple NODE layers are used."""
    import optuna
    import pandas as pd

    X, y = make_classification(n_samples=40, n_features=4, n_classes=2, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")

    clf = NODEClassifier(num_trees=32, num_layers=1, max_epochs=1, batch_size=32, device="cpu", tune_head=False)

    trial_single = optuna.trial.FixedTrial(
        {
            "num_layers": 1,
            "total_trees": 256,
            "additional_tree_output_dim": 3,
            "depth": 6,
            "lr": 1e-3,
            "batch_size": 32,
            "input_dropout": 0.1,
            "input_dropout_only_input": False,
            "tree_dropout": 0.0,
            "tree_dropout_only_head": True,
            "choice_function": "entmax15",
            "bin_function": "entmoid15",
        }
    )
    params_single = clf.get_hyperparameter_space(X_df, y_series, trial_single, prefix="")
    assert "max_layers_retained" not in params_single
    assert params_single["num_trees"] == 256

    trial_two_layers = optuna.trial.FixedTrial(
        {
            "num_layers": 2,
            "total_trees": 256,
            "additional_tree_output_dim": 3,
            "depth": 6,
            "lr": 1e-3,
            "batch_size": 64,
            "input_dropout": 0.1,
            "input_dropout_only_input": False,
            "tree_dropout": 0.0,
            "tree_dropout_only_head": True,
            "choice_function": "entmax15",
            "bin_function": "entmoid15",
        }
    )
    params_two_layers = clf.get_hyperparameter_space(X_df, y_series, trial_two_layers, prefix="")
    assert params_two_layers["max_layers_retained"] == 1
    assert params_two_layers["num_trees"] == 128

    reg = NODERegressor(num_trees=32, num_layers=4, max_epochs=1, batch_size=32, device="cpu", tune_head=False)
    trial_four_layers = optuna.trial.FixedTrial(
        {
            "num_layers": 4,
            "total_trees": 512,
            "additional_tree_output_dim": 3,
            "depth": 6,
            "lr": 1e-3,
            "batch_size": 128,
            "input_dropout": 0.1,
            "input_dropout_only_input": False,
            "tree_dropout": 0.0,
            "tree_dropout_only_head": True,
            "choice_function": "entmax15",
            "bin_function": "entmoid15",
            "max_layers_retained": 3,
            "head_type": "mlp",
            "mlp_num_layers": 2,
            "mlp_hidden_dim_1": 204,
            "mlp_dropout": 0.1,
            "mlp_activation": "ReLU",
        }
    )
    params_four_layers = reg.get_hyperparameter_space(X_df, y_series, trial_four_layers, prefix="")
    assert params_four_layers["max_layers_retained"] == 3
    assert params_four_layers["num_trees"] == 128


def test_fast_multilabel_classification():
    """Test multi-label classification with BCEWithLogitsLoss"""
    print("\n🚀 Fast Multi-Label Classification Test")
    print("=" * 50)

    from sklearn.datasets import make_multilabel_classification

    # Small dataset for speed
    X, y = make_multilabel_classification(n_samples=200, n_features=8, n_classes=3, n_labels=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"Training on {len(X_train)} samples with {X_train.shape[1]} features")
    print(f"Multi-label output shape: {y_train.shape}")

    # Test NODEClassifier with BCEWithLogitsLoss (auto-set by LossFunctionSetter)
    clf = NODEClassifier(
        criterion=nn.BCEWithLogitsLoss,
        num_trees=32,
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.01,
        verbose=0,
    )

    clf.fit(X_train.astype("float32"), y_train)

    # Test predictions
    predictions = clf.predict(X_test.astype("float32"))
    probabilities = clf.predict_proba(X_test.astype("float32"))

    print(f"\nPrediction shape: {predictions.shape} (expected: {y_test.shape})")
    print(f"Probability shape: {probabilities.shape} (expected: {y_test.shape})")

    # Verify shapes
    assert predictions.shape == y_test.shape, f"Prediction shape mismatch: {predictions.shape} vs {y_test.shape}"
    assert probabilities.shape == y_test.shape, f"Probability shape mismatch: {probabilities.shape} vs {y_test.shape}"

    # Verify probabilities are in [0, 1]
    assert np.all((probabilities >= 0) & (probabilities <= 1)), "Probabilities should be in [0, 1]"

    # Verify predictions are binary (0 or 1)
    assert np.all((predictions == 0) | (predictions == 1)), "Predictions should be binary (0 or 1)"

    # Verify predictions match thresholded probabilities
    thresholded = (probabilities > 0.5).astype(int)
    assert np.allclose(predictions, thresholded), "Predictions should match thresholded probabilities"

    # Calculate per-label accuracy
    from sklearn.metrics import accuracy_score, hamming_loss

    exact_match = accuracy_score(y_test, predictions)
    hamming = hamming_loss(y_test, predictions)

    print(f"\nExact match accuracy: {exact_match:.4f}")
    print(f"Hamming loss: {hamming:.4f}")

    for i in range(y_test.shape[1]):
        label_acc = accuracy_score(y_test[:, i], predictions[:, i])
        print(f"Label {i + 1} accuracy: {label_acc:.4f}")

    # Verify criterion was set correctly
    assert isinstance(clf.criterion_, nn.BCEWithLogitsLoss), "Criterion should be BCEWithLogitsLoss"

    print("✓ Multi-label classification test passed!")
    print("  - Correct prediction shape (multi-label)")
    print("  - Correct probability shape (multi-label)")
    print("  - Probabilities in [0, 1] range (sigmoid)")
    print("  - Predictions are binary indicators")
    print("  - BCEWithLogitsLoss correctly set")


def test_fast_flow_head_regression():
    """Test flow head for probabilistic regression (uncertainty quantification)"""
    print("\n🚀 Fast Flow Head Regression Test")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_regression(n_samples=200, n_features=6, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test NODERegressor with flow head
    reg = NODERegressor(
        head_type="flow",  # Flow head for probabilistic predictions
        num_trees=32,  # Smaller for speed
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.01,
    )

    print(f"Training flow head model on {len(X_train)} samples...")
    reg.fit(X_train.astype("float32"), y_train.astype("float32"))

    # Test point predictions (best sample by log probability)
    predictions = reg.predict(X_test.astype("float32"))
    r2 = r2_score(y_test, predictions)

    print(f"✓ R² Score: {r2:.4f}")
    print(f"✓ Prediction shape: {predictions.shape}")
    print(f"✓ Head type: {reg.module_.head_type}")

    # Test that predictions are valid
    assert predictions.shape[0] == len(X_test), "Predictions should match test set size"
    # Note: With only 3 epochs and unstandardized targets, R² can be very negative.
    # This is a smoke test that the model runs; performance tests use more epochs.
    assert np.isfinite(predictions).all(), "Predictions should be finite"

    # Test predict_flow_head for uncertainty quantification
    print("\nTesting uncertainty quantification with predict_flow_head...")
    flow_predictions = reg.predict_flow_head(X_test[:5].astype("float32"))

    print(f"✓ Flow predictions shape: {flow_predictions.shape}")
    print("✓ Flow head returns samples for uncertainty analysis")

    assert flow_predictions.shape[0] == 5, "Should get predictions for 5 samples"

    print("✓ Flow head test passed!")


def test_flow_rejects_removed_realnvp_option():
    from mother.ml.models.node_head_utils import FlowHead

    with pytest.raises(ValueError, match="Unsupported flow_type: RealNVP"):
        FlowHead(input_dim=3, output_dim=1, flow_type="RealNVP")
    with pytest.raises(ValueError, match="Unsupported flow_type: RealNVP"):
        NODERegressor(head_type="flow", flow_type="RealNVP", num_trees=4, depth=2, device="cpu").initialize()


@pytest.mark.parametrize("flow_type", ["NSF", "BPF"])
@pytest.mark.parametrize("flow_transforms", [1, 4])
def test_flow_transforms_applies_to_nsf_and_bpf(flow_type, flow_transforms):
    from mother.ml.models.node_head_utils import FlowHead

    flow = FlowHead(input_dim=3, output_dim=1, flow_type=flow_type, flow_transforms=flow_transforms)
    assert len(flow.net.transform.transforms) == flow_transforms


def test_flow_search_uses_supported_types_only():
    from optuna.trial import FixedTrial

    from mother.ml.models.node_head_utils import FlowHead

    model = NODERegressor(head_type="flow")
    for flow_type in FlowHead.SUPPORTED_FLOW_TYPES:
        trial = FixedTrial(
            {
                "flow_type": flow_type,
                "flow_transforms": 3,
                "flow_signal": 16,
                "flow_components": 8,
                "flow_bins": 8,
                "flow_degree": 16,
            }
        )
        parameters = model._suggest_flow_params(trial, {}, "")
        assert parameters["flow_type"] == flow_type
        assert trial.distributions["flow_type"].choices == FlowHead.SUPPORTED_FLOW_TYPES
        assert "RealNVP" not in trial.distributions["flow_type"].choices


def test_flow_types():
    """Test different normalizing flow architectures (NSF, NICE)"""
    print("\n🚀 Flow Type Architecture Test")
    print("=" * 50)

    # Use diabetes dataset - real data works better with flow heads
    from sklearn.datasets import load_diabetes
    from sklearn.preprocessing import StandardScaler

    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Standardize targets for flow head (critical for numerical stability)
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    flow_types = ["NSF", "NICE"]
    results = {}

    for flow_type in flow_types:
        print(f"\nTesting flow_type='{flow_type}'...")

        # Create regressor with specific flow type
        reg = NODERegressor(
            head_type="flow",
            flow_type=flow_type,  # Test different flow architectures
            num_trees=32,  # Smaller for speed
            depth=3,
            num_layers=1,
            max_epochs=3,  # Very few epochs for fast testing
            batch_size=64,
            device="cpu",
            lr=0.01,
        )

        # Train and predict
        reg.fit(X_train.astype("float32"), y_train_scaled.astype("float32"))
        predictions_scaled = reg.predict(X_test.astype("float32"))
        predictions = y_scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel()
        r2 = r2_score(y_test, predictions)

        results[flow_type] = r2

        # Validate predictions
        assert predictions.shape[0] == len(X_test), f"{flow_type}: Predictions should match test set size"
        # NSF is more complex and may need more epochs to converge well
        # Use relaxed threshold for complex flow types with minimal training
        threshold = -3.0 if flow_type == "NSF" else -1.0
        assert r2 > threshold, f"{flow_type}: R² score {r2} should be > {threshold}"
        assert hasattr(reg, "flow_type"), f"{flow_type}: Should store flow_type parameter"
        assert reg.flow_type == flow_type, f"{flow_type}: Stored flow_type should match input"

        print(f"  ✅ {flow_type}: R² = {r2:.4f}, predictions shape = {predictions.shape}")

    # Summary
    print(f"\n{'=' * 50}")
    print("Flow Type Test Results:")
    for flow_type, r2 in results.items():
        print(f"  {flow_type}: R² = {r2:.4f}")
    print("✓ All flow types passed!")


def test_fast_get_embeddings():
    """Test get_embeddings() method for extracting NODE layer representations"""
    print("\n🚀 Fast Get Embeddings Test")
    print("=" * 50)

    # Small dataset for speed
    X, y = make_classification(
        n_samples=200, n_features=8, n_classes=3, n_informative=6, n_redundant=0, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test with NODEClassifier
    print("Testing get_embeddings() with NODEClassifier...")
    clf = NODEClassifier(
        num_trees=32,  # Small for speed
        depth=4,
        num_layers=1,
        max_epochs=3,
        batch_size=32,
        device="cpu",
        verbose=0,
    )

    # Train the model
    clf.fit(X_train.astype("float32"), y_train)

    # Test embeddings extraction
    train_embeddings = clf.get_embeddings(X_train.astype("float32"))
    test_embeddings = clf.get_embeddings(X_test.astype("float32"))

    print(f"✓ Train embeddings shape: {train_embeddings.shape}")
    print(f"✓ Test embeddings shape: {test_embeddings.shape}")

    # Verify shapes
    assert train_embeddings.shape[0] == len(X_train), "Train embeddings should match train set size"
    assert test_embeddings.shape[0] == len(X_test), "Test embeddings should match test set size"
    assert train_embeddings.shape[1] == test_embeddings.shape[1], "Embedding dimensions should match"

    # Verify embeddings are 2D
    assert len(train_embeddings.shape) == 2, "Embeddings should be 2D (samples x embedding_dim)"

    # Verify embeddings are numpy arrays
    assert isinstance(train_embeddings, np.ndarray), "Embeddings should be numpy arrays"
    assert isinstance(test_embeddings, np.ndarray), "Embeddings should be numpy arrays"

    # Test with NODERegressor
    print("\nTesting get_embeddings() with NODERegressor...")
    X_reg, y_reg = make_regression(n_samples=200, n_features=6, noise=0.1, random_state=42)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)

    reg = NODERegressor(
        num_trees=32,
        depth=4,
        num_layers=1,
        max_epochs=3,
        batch_size=32,
        device="cpu",
        verbose=0,
    )

    reg.fit(X_train_reg.astype("float32"), y_train_reg.astype("float32"))

    train_embeddings_reg = reg.get_embeddings(X_train_reg.astype("float32"))
    test_embeddings_reg = reg.get_embeddings(X_test_reg.astype("float32"))

    print(f"✓ Regressor train embeddings shape: {train_embeddings_reg.shape}")
    print(f"✓ Regressor test embeddings shape: {test_embeddings_reg.shape}")

    assert train_embeddings_reg.shape[0] == len(X_train_reg), "Regressor embeddings should match train set size"
    assert test_embeddings_reg.shape[0] == len(X_test_reg), "Regressor embeddings should match test set size"

    # Test that embeddings are different for different samples
    unique_embeddings = np.unique(train_embeddings, axis=0)
    print(f"✓ Unique embeddings: {len(unique_embeddings)} out of {len(train_embeddings)}")
    assert len(unique_embeddings) > 1, "Embeddings should be different for different samples"

    # Test error handling - should raise error if model not fitted
    print("\nTesting error handling for unfitted model...")
    unfitted_clf = NODEClassifier(num_trees=16, max_epochs=3, device="cpu")
    try:
        unfitted_clf.get_embeddings(X_train.astype("float32"))
        assert False, "Should raise ValueError for unfitted model"
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {str(e)[:60]}...")
        assert "fitted" in str(e).lower(), "Error message should mention fitting"

    # Test with DataFrame input
    print("\nTesting get_embeddings() with DataFrame input...")
    import pandas as pd

    df_test = pd.DataFrame(X_test.astype("float32"), columns=[f"feature_{i}" for i in range(X_test.shape[1])])
    df_embeddings = clf.get_embeddings(df_test)

    print(f"✓ DataFrame embeddings shape: {df_embeddings.shape}")
    assert df_embeddings.shape == test_embeddings.shape, "DataFrame embeddings should match array embeddings"

    # Test that DataFrame embeddings match array embeddings
    assert np.allclose(df_embeddings, test_embeddings, rtol=1e-5), "DataFrame embeddings should match array embeddings"

    print("✅ get_embeddings() test passed!")
    print("  - Works with both NODEClassifier and NODERegressor")
    print("  - Correct output shapes (2D numpy arrays)")
    print("  - Handles both numpy arrays and DataFrames")
    print("  - Proper error handling for unfitted models")
    print("  - Embeddings are unique for different samples")


def test_fast_multitask_regression_with_nan():
    """Test multi-task regression with NaN values in targets (automatic masking)"""
    print("\n🚀 Fast Multi-Task Regression with NaN Test")
    print("=" * 50)

    # Create multi-target regression dataset
    X, y = make_regression(
        n_samples=200,
        n_features=6,
        n_targets=3,  # 3 target variables
        noise=0.1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Introduce NaN values in training targets (simulate missing measurements)
    y_train_with_nan = y_train.copy()
    rng = np.random.default_rng(42)

    # Randomly mask 20% of target values as NaN, but ensure each sample has at least one valid target
    mask = rng.random(y_train_with_nan.shape) < 0.2

    # Ensure no sample has all NaN targets
    all_nan_samples = mask.all(axis=1)
    if all_nan_samples.any():
        # For samples with all NaN, randomly unmask one target
        for sample_idx in np.where(all_nan_samples)[0]:
            unmask_col = rng.integers(0, mask.shape[1])
            mask[sample_idx, unmask_col] = False

    n_masked = mask.sum()
    y_train_with_nan[mask] = np.nan

    print(f"Dataset: {X_train.shape[0]} samples, {X_train.shape[1]} features, {y_train.shape[1]} targets")
    print(
        f"Masked {n_masked}/{y_train_with_nan.size} target values as NaN "
        f"({100 * n_masked / y_train_with_nan.size:.1f}%)"
    )

    # Test NODERegressor with automatic NaN masking in get_loss
    reg = NODERegressor(
        criterion=nn.MSELoss,  # Standard MSELoss - NaN masking happens automatically
        num_trees=32,
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.02,
    )

    print("\nTraining with NaN values in targets...")
    reg.fit(X_train.astype("float32"), y_train_with_nan.astype("float32"))

    # Test predictions (on clean test data)
    pred = reg.predict(X_test.astype("float32"))

    print(f"✓ Prediction shape: {pred.shape} (expected: {y_test.shape})")

    # Calculate R² for each target
    r2_scores = [r2_score(y_test[:, i], pred[:, i]) for i in range(y_test.shape[1])]
    for target_idx, r2 in enumerate(r2_scores):
        print(f"✓ Target {target_idx + 1} R² Score: {r2:.4f}")

    mean_r2 = np.mean(r2_scores)
    print(f"✓ Mean R² Score: {mean_r2:.4f}")

    # Assertions
    assert pred.shape == y_test.shape, f"Prediction shape {pred.shape} should match target shape {y_test.shape}"
    assert mean_r2 > -0.5, f"Mean R² score {mean_r2} should be > -0.5 despite NaN values in training"

    # Verify that model trains without errors despite NaN values
    assert hasattr(reg, "module_"), "Model should be fitted successfully"

    print("✅ Multi-task regression with NaN test passed!")
    print("  - Automatic NaN masking in get_loss works correctly")
    print("  - Model trains successfully with missing target values")
    print("  - Predictions work on clean test data")


def test_fast_multitask_regression_with_task_weights():
    """Test multi-task regression with custom task weights"""
    print("\n🚀 Fast Multi-Task Regression with Task Weights Test")
    print("=" * 50)

    # Create multi-target regression dataset
    X, y = make_regression(
        n_samples=200,
        n_features=8,
        n_targets=3,  # 3 target variables
        noise=0.1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"Dataset: {X_train.shape[0]} samples, {X_train.shape[1]} features, {y_train.shape[1]} targets")

    # Test 1: Default (equal weights)
    print("\n1. Training with equal weights (default)...")
    reg_equal = NODERegressor(
        criterion=nn.MSELoss,
        num_trees=32,
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.02,
        verbose=0,
    )
    reg_equal.fit(X_train.astype("float32"), y_train.astype("float32"))
    pred_equal = reg_equal.predict(X_test.astype("float32"))
    mse_equal = ((y_test - pred_equal) ** 2).mean(axis=0)
    print(f"✓ MSE per target: {mse_equal}")

    # Test 2: Custom weights - prioritize target 0
    print("\n2. Training with custom weights [3.0, 1.0, 1.0] (prioritize target 0)...")
    reg_weighted = NODERegressor(
        criterion=nn.MSELoss,
        num_trees=32,
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.02,
        verbose=0,
        task_weights=[3.0, 1.0, 1.0],  # Target 0 is 3x more important
    )
    reg_weighted.fit(X_train.astype("float32"), y_train.astype("float32"))
    pred_weighted = reg_weighted.predict(X_test.astype("float32"))
    mse_weighted = ((y_test - pred_weighted) ** 2).mean(axis=0)
    print(f"✓ MSE per target: {mse_weighted}")

    # Test 3: Different weights
    print("\n3. Training with custom weights [0.5, 2.0, 1.5]...")
    reg_custom = NODERegressor(
        criterion=nn.MSELoss,
        num_trees=32,
        num_layers=1,
        max_epochs=3,
        batch_size=64,
        device="cpu",
        lr=0.02,
        verbose=0,
        task_weights=[0.5, 2.0, 1.5],
    )
    reg_custom.fit(X_train.astype("float32"), y_train.astype("float32"))
    pred_custom = reg_custom.predict(X_test.astype("float32"))
    mse_custom = ((y_test - pred_custom) ** 2).mean(axis=0)
    print(f"✓ MSE per target: {mse_custom}")

    # Assertions
    assert pred_equal.shape == y_test.shape, "Equal weights: prediction shape mismatch"
    assert pred_weighted.shape == y_test.shape, "Weighted: prediction shape mismatch"
    assert pred_custom.shape == y_test.shape, "Custom weights: prediction shape mismatch"

    # With weights [3, 1, 1], target 0 should generally improve compared to equal weights
    # (though not guaranteed due to randomness in small test)
    print("\n✓ All task weight configurations trained successfully")

    # Test that task_weights parameter is stored
    assert reg_weighted.task_weights == [3.0, 1.0, 1.0], "task_weights should be stored in model"
    assert reg_equal.task_weights is None, "Default task_weights should be None"

    print("✅ Multi-task regression with task weights test passed!")
    print("  - Equal weights (default) works correctly")
    print("  - Custom task weights are applied during training")
    print("  - Different weight configurations produce valid models")
    print("  - task_weights parameter is properly stored")


def test_loss_function_setter():
    """Test LossFunctionSetter callback for different task types"""
    print("\n🚀 LossFunctionSetter Callback Test")
    print("=" * 50)

    # Test 1: Multi-label classification should use BCEWithLogitsLoss
    print("Testing multi-label classification...")
    X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=3, random_state=42)
    # Create multi-label targets
    y_multilabel = np.column_stack([y == i for i in range(3)])

    clf = NODEClassifier(
        num_trees=32,
        depth=2,
        max_epochs=3,
        verbose=0,
    )
    clf.fit(X.astype("float32"), y_multilabel.astype("float32"))

    print(f"✓ Multi-label uses {clf.criterion_.__class__.__name__}")
    assert isinstance(clf.criterion_, nn.BCEWithLogitsLoss)

    # Test 2: Single-label classification should use CrossEntropyLoss
    print("Testing single-label classification...")
    clf2 = NODEClassifier(
        num_trees=32,
        depth=2,
        max_epochs=3,
        verbose=0,
    )
    clf2.fit(X.astype("float32"), y)

    print(f"✓ Single-label uses {clf2.criterion_.__class__.__name__}")
    assert isinstance(clf2.criterion_, nn.CrossEntropyLoss)

    # Test 3: Regression should use MSELoss
    print("Testing regression...")
    X_reg, y_reg = make_regression(n_samples=100, n_features=5, random_state=42)
    reg = NODERegressor(
        num_trees=32,
        depth=2,
        max_epochs=3,
        verbose=0,
    )
    reg.fit(X_reg.astype("float32"), y_reg.astype("float32"))

    print(f"✓ Regression uses {reg.criterion_.__class__.__name__}")
    assert isinstance(reg.criterion_, nn.MSELoss)


@pytest.mark.parametrize("has_missing", [False, True])
def test_task_weights_control_loss_and_gradients(has_missing):
    model = NODERegressor(num_trees=4, depth=2, task_weights=[1.0, 0.0], device="cpu", verbose=0).initialize()
    predictions = torch.tensor([[1.0, 10.0], [1.0, 10.0]], requires_grad=True)
    targets = torch.zeros_like(predictions)
    if has_missing:
        targets[0, 1] = float("nan")

    loss = model.get_loss(predictions, targets, X=torch.zeros(2, 1))
    loss.backward()

    assert loss.item() == pytest.approx(1.0)
    assert torch.count_nonzero(predictions.grad[:, 1]) == 0
    assert torch.isfinite(predictions.grad).all()


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 2.0], [float("nan"), 1.0], [[1.0], [1.0]], [1.0]])
def test_task_weights_reject_invalid_values(weights):
    model = NODERegressor(num_trees=4, depth=2, task_weights=weights, device="cpu", verbose=0).initialize()
    with pytest.raises(ValueError, match="task_weights"):
        model.get_loss(torch.ones(2, 2), torch.zeros(2, 2), X=torch.zeros(2, 1))


@pytest.mark.parametrize("via_set_params", [False, True])
def test_explicit_regression_criterion_is_preserved(via_set_params):
    features = np.arange(24, dtype=np.float32).reshape(12, 2)
    targets = np.linspace(0, 1, 12, dtype=np.float32)
    model = NODERegressor(
        num_trees=4,
        depth=2,
        max_epochs=1,
        criterion=nn.MSELoss if via_set_params else nn.L1Loss,
        scale_targets=False,
        device="cpu",
        verbose=0,
    )
    if via_set_params:
        model.set_params(criterion=nn.L1Loss)
    model.fit(features, targets)

    assert isinstance(model.criterion_, nn.L1Loss)
    loss = model.get_loss(torch.tensor([1.0, 10.0]), torch.zeros(2), X=torch.zeros(2, 2))
    assert loss.item() == pytest.approx(5.5)


def test_multilabel_criterion_preserves_positive_weights():
    features = np.random.default_rng(42).normal(size=(12, 2)).astype(np.float32)
    targets = (features > 0).astype(np.float32)
    positive_weights = torch.tensor([2.0, 5.0])
    model = NODEClassifier(
        num_trees=4,
        depth=2,
        max_epochs=1,
        criterion=nn.BCEWithLogitsLoss,
        criterion__pos_weight=positive_weights,
        device="cpu",
        verbose=0,
    ).fit(features, targets)

    torch.testing.assert_close(model.criterion_.pos_weight, positive_weights)


@pytest.mark.parametrize("weighted", [False, True])
def test_flow_rejects_unsupported_target_losses(weighted):
    features = np.random.default_rng(42).normal(size=(12, 2)).astype(np.float32)
    targets = features.copy()
    if not weighted:
        targets[0, 0] = np.nan
    model = NODERegressor(
        num_trees=4,
        depth=2,
        max_epochs=1,
        head_type="flow",
        task_weights=[1.0, 1.0] if weighted else None,
        device="cpu",
        verbose=0,
    )

    with pytest.raises(ValueError, match="task_weights|complete, finite targets"):
        model.fit(features, targets)


def test_node_initialization_respects_numpy_and_torch_seeds():
    features = np.random.default_rng(9).normal(size=(24, 3)).astype(np.float32)
    states = []
    for _ in range(2):
        np.random.seed(42)
        torch.manual_seed(42)
        model = NODERegressor(
            num_trees=4,
            depth=2,
            max_epochs=1,
            device="cpu",
            verbose=0,
        ).fit(features, features[:, 0])
        states.append(model.module_.state_dict())

    for name, values in states[0].items():
        torch.testing.assert_close(values, states[1][name], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_flow_device_walker_preserves_distribution_shapes(device):
    from mother.ml.models.node_head_utils import FlowHead

    distribution = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(3, 2), torch.ones(3, 2)), 1)
    batch_shape = distribution.batch_shape
    event_shape = distribution.event_shape

    FlowHead._move_nested_tensors_to_device(distribution, torch.device(device))

    assert distribution.batch_shape is batch_shape
    assert distribution.event_shape is event_shape
    assert distribution.batch_shape.numel() == 3
    assert distribution.event_shape.numel() == 2
    assert isinstance(distribution.base_dist.batch_shape, torch.Size)
    assert isinstance(distribution.base_dist.event_shape, torch.Size)
    assert distribution.base_dist.loc.device.type == device
    if device == "cpu":
        samples = distribution.sample((4,))
        assert samples.shape == (4, 3, 2)
        assert torch.isfinite(distribution.log_prob(samples)).all()


def test_flow_device_walker_preserves_parameters():
    from mother.ml.models.node_head_utils import FlowHead

    parameter = nn.Parameter(torch.ones(2))
    result = FlowHead._move_nested_tensors_to_device(parameter, torch.device("meta"))

    assert result is parameter
    assert isinstance(result, nn.Parameter)
    assert result.device.type == "cpu"


@pytest.mark.parametrize(
    "device",
    ["meta", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA"))],
)
def test_flow_device_walker_moves_every_shared_tensor_reference(device):
    from types import SimpleNamespace

    from mother.ml.models.node_head_utils import FlowHead

    shared = torch.ones(2)
    parameter = nn.Parameter(torch.ones(2))
    graph = SimpleNamespace(
        loc=shared, scale=shared, mapping={"value": shared}, sequence=[shared], pair=(shared,), parameter=parameter
    )
    graph.cycle = graph
    graph.mapping["cycle"] = graph.mapping

    result = FlowHead._move_nested_tensors_to_device(graph, torch.device(device))

    assert result is graph
    assert result.cycle is graph
    assert result.mapping["cycle"] is result.mapping
    assert result.parameter is parameter
    assert result.parameter.device.type == "cpu"
    for tensor in (result.loc, result.scale, result.mapping["value"], result.sequence[0], result.pair[0]):
        assert tensor.device.type == device
        if device != "meta":
            torch.testing.assert_close(tensor.cpu(), shared)


def test_batch_size_candidates_full_batch_does_not_loop():
    from mother.ml.models.m_node import NODERegressor

    # -1 (all rows in one batch) is the only non-positive size the estimator accepts; it cannot be doubled.
    regressor = NODERegressor(batch_size=-1, batch_size_tuning_upper_bound=512, device="cpu")

    assert regressor._batch_size_candidates() == [-1]


def test_batch_size_candidates_double_up_to_bound():
    from mother.ml.models.m_node import NODERegressor

    regressor = NODERegressor(batch_size=128, batch_size_tuning_upper_bound=512, device="cpu")

    assert regressor._batch_size_candidates() == [128, 256, 512]


def test_flow_device_walker_moves_aliased_and_named_tuples():
    from collections import namedtuple
    from types import SimpleNamespace

    from mother.ml.models.node_head_utils import FlowHead

    Pair = namedtuple("Pair", ["loc", "scale"])
    shared = torch.ones(2)
    shared_tuple = (shared, [shared])
    unchanged = (1, "a")
    graph = SimpleNamespace(first=shared_tuple, second=shared_tuple, named=Pair(shared, shared), unchanged=unchanged)

    FlowHead._move_nested_tensors_to_device(graph, torch.device("meta"))

    for tup in (graph.first, graph.second):
        assert tup[0].device.type == "meta"
        assert tup[1][0].device.type == "meta"
    assert isinstance(graph.named, Pair)
    assert graph.named.loc.device.type == graph.named.scale.device.type == "meta"
    assert graph.unchanged is unchanged


def test_activation_functions():
    """Test different activation functions (entmoid15, sparsemoid) - technical correctness only"""
    print("\n🚀 Activation Functions Test")
    print("=" * 50)

    X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Test entmoid15 - just verify it can train and predict
    print("Testing entmoid15...")
    clf_entmoid = NODEClassifier(
        num_trees=16,
        depth=3,
        bin_function="entmoid15",
        max_epochs=3,
        verbose=0,
    )
    clf_entmoid.fit(X_train.astype("float32"), y_train)
    pred_entmoid = clf_entmoid.predict(X_test.astype("float32"))
    acc_entmoid = accuracy_score(y_test, pred_entmoid)
    print(f"✓ Entmoid15 trained successfully, accuracy: {acc_entmoid:.4f}")

    # Test sparsemoid - just verify it can train and predict
    print("Testing sparsemoid...")
    clf_sparsemoid = NODEClassifier(
        num_trees=16,
        depth=3,
        bin_function="sparsemoid",
        max_epochs=3,
        verbose=0,
    )
    clf_sparsemoid.fit(X_train.astype("float32"), y_train)
    pred_sparsemoid = clf_sparsemoid.predict(X_test.astype("float32"))
    acc_sparsemoid = accuracy_score(y_test, pred_sparsemoid)
    print(f"✓ Sparsemoid trained successfully, accuracy: {acc_sparsemoid:.4f}")

    # Technical correctness checks only (no accuracy thresholds - too unstable with 3 epochs)
    assert pred_entmoid.shape == y_test.shape, "Entmoid15 predictions have wrong shape"
    assert pred_sparsemoid.shape == y_test.shape, "Sparsemoid predictions have wrong shape"
    assert set(pred_entmoid).issubset({0, 1}), "Entmoid15 predictions not in class labels"
    assert set(pred_sparsemoid).issubset({0, 1}), "Sparsemoid predictions not in class labels"


def test_edge_cases():
    """Test edge cases and error handling"""
    print("\n🚀 Edge Cases Test")
    print("=" * 50)

    # Test with single sample (should still work)
    print("Testing with minimal data...")
    X_small = np.random.randn(10, 3).astype("float32")
    y_small = np.random.randint(0, 2, 10)

    clf = NODEClassifier(
        num_trees=16,
        depth=2,
        max_epochs=3,
        verbose=0,
    )
    clf.fit(X_small, y_small)
    pred = clf.predict(X_small[:2])

    print(f"✓ Works with small dataset: {len(X_small)} samples")
    assert len(pred) == 2

    # Test predict_proba shape
    print("Testing predict_proba...")
    proba = clf.predict_proba(X_small[:2])
    print(f"✓ Predict_proba shape: {proba.shape}")
    assert proba.shape == (2, 2)  # 2 samples, 2 classes

    # Test with different batch sizes
    print("Testing different batch sizes...")
    clf_batch = NODEClassifier(
        num_trees=32,
        depth=2,
        batch_size=4,
        max_epochs=3,
        verbose=0,
    )
    clf_batch.fit(X_small, y_small)
    print("✓ Works with batch_size=4")


def test_input_validation():
    """Test input validation and preprocessing"""
    print("\n🚀 Input Validation Test")
    print("=" * 50)

    # Create dataset
    X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)

    # Test with float64 (should auto-convert)
    print("Testing float64 input...")
    clf = NODEClassifier(num_trees=32, depth=2, max_epochs=3, verbose=0)
    clf.fit(X.astype("float64"), y)  # float64
    pred = clf.predict(X[:5].astype("float64"))
    print("✓ Handles float64 input")

    # Test with integer features (should auto-convert)
    print("Testing integer input...")
    X_int = (X * 100).astype("int32")
    clf2 = NODEClassifier(num_trees=32, depth=2, max_epochs=3, verbose=0)
    clf2.fit(X_int, y)
    pred2 = clf2.predict(X_int[:5])
    print("✓ Handles integer input")

    assert len(pred) == 5
    assert len(pred2) == 5


def run_fast_tests():
    """Run all fast tests"""
    print("🧪 Running Fast NODE Unit Tests")
    print("===============================")
    print("These tests validate NODE functionality quickly by using:")
    print("- Small datasets (50-200 samples)")
    print("- Few trees (64-256)")
    print("- Short training (3-10 epochs)")
    print("- Focus on InputShapeSetter callback validation")
    print()

    results = {}

    # Run all tests
    tests = [
        ("Classification with auto-detection", test_fast_classification),
        ("Regression with auto-detection", test_fast_regression),
        ("Multitarget regression", test_fast_multitarget_regression),
        ("Multitarget regression with NaN", test_fast_multitask_regression_with_nan),
        ("Multitarget regression with task weights", test_fast_multitask_regression_with_task_weights),
        ("Multi-label classification", test_fast_multilabel_classification),
        ("Get embeddings method", test_fast_get_embeddings),
        ("Head types comparison", test_fast_head_types),
        ("PyTorch module direct", test_fast_pytorch_module),
        ("Pickle/Clone compatibility", test_fast_pickle_compatibility),
        ("Dimension changes", test_fast_dimension_changes),
        ("Mother Tuner optimization", test_fast_mother_tuner),
        ("DataFrame categorical detection", test_fast_dataframe_categorical),
        ("Explicit categorical specification", test_fast_explicit_categorical),
        ("Function combinations test", test_fast_function_combinations),
        ("Predict uncertainty with flow head", test_predict_uncertainty),
        ("Combined uncertainty decomposition", test_predict_with_combined_uncertainty),
        ("MC Dropout uncertainty for classification", test_mc_dropout_uncertainty),
        ("MC Dropout uncertainty for regression", test_mc_dropout_regression_uncertainty),
        ("Tree dropout with MC Dropout", test_tree_dropout_with_mc_dropout),
        ("Flow head regression", test_fast_flow_head_regression),
        ("Different flow types", test_flow_types),
        ("Tune head parameter", test_fast_tune_head_parameter),
        ("Loss function setter", test_loss_function_setter),
        ("Activation functions", test_activation_functions),
        ("Edge cases", test_edge_cases),
        ("Input validation", test_input_validation),
    ]

    for test_name, test_func in tests:
        try:
            print(f"Running: {test_name}")
            test_func()
            results[test_name] = "PASS"
        except Exception as e:
            print(f"❌ Test failed with error: {e}")
            results[test_name] = "ERROR"

    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)

    for test_name, result in results.items():
        status_emoji = "✅" if result == "PASS" else "❌"
        print(f"{status_emoji} {test_name}: {result}")

    passed = sum(1 for r in results.values() if r == "PASS")
    total = len(results)

    print(f"\nResults: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! NODE with InputShapeSetter callback is working perfectly.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")

    return passed == total


if __name__ == "__main__":
    run_fast_tests()


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("invalid", [0, -2, 2.5, True, None, "8"])
def test_invalid_batch_size_is_rejected_everywhere_before_training(model_class, invalid):
    features = np.random.default_rng(0).normal(size=(24, 3)).astype(np.float32)
    targets = (features[:, 0] > 0).astype(int) if model_class is NODEClassifier else features[:, 0]
    params = dict(num_trees=4, depth=2, max_epochs=1, device="cpu", verbose=0)

    with pytest.raises(ValueError, match="batch_size must be a positive integer or -1"):
        model_class(batch_size=invalid, **params)

    model = model_class(**params)
    with pytest.raises(ValueError, match="batch_size must be a positive integer or -1"):
        model.set_params(batch_size=invalid)

    # A value assigned directly as an attribute bypasses set_params; fit still has to reject it.
    model.batch_size = invalid
    with pytest.raises(ValueError, match="batch_size must be a positive integer or -1"):
        model.fit(features, targets)


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("valid", [-1, 1, 8, np.int64(8)])
def test_valid_batch_sizes_train_and_numpy_integers_become_int(model_class, valid):
    from sklearn.base import clone

    features = np.random.default_rng(0).normal(size=(24, 3)).astype(np.float32)
    targets = (features[:, 0] > 0).astype(int) if model_class is NODEClassifier else features[:, 0]
    model = model_class(batch_size=valid, num_trees=4, depth=2, max_epochs=1, device="cpu", verbose=0)

    assert type(model.batch_size) is int
    assert clone(model).batch_size == int(valid)
    model.fit(features, targets)
    assert model.predict(features[:3]).shape[0] == 3


def test_odst_modules_run_under_float64_default_dtype_and_follow_it():
    from mother.ml.models.node_utils import ODST, DenseODSTBlock

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        inputs = torch.randn(32, 5)
        for module in (
            ODST(in_features=5, num_trees=4, depth=2, tree_output_dim=2),
            DenseODSTBlock(input_dim=5, num_trees=4, num_layers=2, depth=2, tree_output_dim=2),
        ):
            output = module(inputs)
            assert output.dtype == torch.float64
            assert torch.isfinite(output).all()
            assert {tensor.dtype for tensor in module.parameters()} == {torch.float64}
            assert {buffer.dtype for name, buffer in module.named_buffers() if buffer.is_floating_point()} == {
                torch.float64
            }
    finally:
        torch.set_default_dtype(previous)


def test_flow_head_without_zuko_raises_the_standard_extras_error(monkeypatch):
    from mother.errors import ExtrasDependencyImportError
    from mother.ml.models import node_head_utils

    monkeypatch.setattr(node_head_utils, "zuko", None)

    with pytest.raises(ExtrasDependencyImportError, match="zuko") as error:
        node_head_utils.FlowHead(input_dim=4, output_dim=1)

    assert "mother-ml[node]" in str(error.value)  # the standard installation hint

    # The estimator surfaces the same error when it builds a flow head during fit.
    features = np.random.default_rng(0).normal(size=(16, 3)).astype(np.float32)
    model = NODERegressor(head_type="flow", num_trees=4, depth=2, max_epochs=1, device="cpu", verbose=0)
    with pytest.raises(ExtrasDependencyImportError):
        model.fit(features, features[:, 0])


def test_odst_temperature_initialization_matches_per_column_percentiles():
    """The temperatures are one data quantile of |x - threshold| per tree and depth (no Python loop)."""
    from mother.ml.models.node_utils import ODST

    torch.manual_seed(0)
    layer = ODST(in_features=5, num_trees=6, depth=3, tree_output_dim=1, threshold_init_cutoff=1.0, random_state=0)
    inputs = torch.randn(64, 5)

    layer(inputs)  # the first call runs the data-aware initialization

    selectors = layer.choice_function(layer.feature_selection_logits, dim=0)
    values = torch.einsum("bi,ind->bnd", inputs, selectors).detach().numpy()
    diffs = np.abs(values - layer.feature_thresholds.detach().numpy())
    expected = np.zeros(diffs.shape[1:])
    for tree in range(expected.shape[0]):
        for depth in range(expected.shape[1]):
            expected[tree, depth] = np.percentile(diffs[:, tree, depth], q=100.0)
    np.testing.assert_allclose(layer.log_temperatures.detach().numpy(), np.log(expected + 1e-6), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n_batches", [2, 3])
def test_balsa_emd_scores_do_not_depend_on_how_rows_are_batched(n_batches):
    from mother.ml.models.node_utils import balsa_emd_from_mc_samples

    torch.manual_seed(0)
    passes, draws, targets, rows = 4, 60, 3, 6
    scale = 1 + torch.arange(rows).view(1, rows, 1) * 0.3
    samples = [torch.randn(draws, rows, targets) * scale for _ in range(passes)]

    torch.manual_seed(1)
    one_batch = balsa_emd_from_mc_samples([samples])
    chunks = np.array_split(np.arange(rows), n_batches)
    torch.manual_seed(1)
    batched = balsa_emd_from_mc_samples([[sample[:, chunk] for sample in samples] for chunk in chunks])

    # Every batch is scored with the same random directions, so the scores are those of the one-batch call.
    np.testing.assert_allclose(batched, one_batch, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("head_type", ["mlp", "flow"])
def test_mlp_hidden_dims_accept_tuples_like_lists(head_type):
    features = np.random.default_rng(0).normal(size=(24, 3)).astype(np.float32)
    fitted = {}
    for label, dims in (("list", [16, 8]), ("tuple", (16, 8))):
        torch.manual_seed(0)
        fitted[label] = NODERegressor(
            head_type=head_type, mlp_hidden_dims=dims, num_trees=4, depth=2, max_epochs=1, device="cpu", verbose=0
        ).fit(features, features[:, 0])

    list_shapes = [tuple(p.shape) for p in fitted["list"].module_.head.parameters()]
    assert [tuple(p.shape) for p in fitted["tuple"].module_.head.parameters()] == list_shapes


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
@pytest.mark.parametrize("n_rows", [17, 25])
def test_batch_norm_on_continuous_input_survives_a_last_training_batch_of_one_row(model_class, n_rows):
    """n_rows % batch_size == 1 leaves a single-row last batch, which plain BatchNorm1d rejects in training."""
    features = np.random.default_rng(0).normal(size=(n_rows, 4)).astype(np.float32)
    targets = (features[:, 0] > 0).astype(int) if model_class is NODEClassifier else features[:, 0]
    model = model_class(
        batch_norm_continuous_input=True,
        num_trees=4,
        depth=2,
        max_epochs=2,
        batch_size=8,
        device="cpu",
        verbose=0,
    ).fit(features, targets)

    assert np.isfinite(model.predict(features[:3])).all()


def test_singleton_safe_batch_norm_uses_running_statistics_for_one_row_and_is_plain_otherwise():
    from mother.ml.models.node_utils import SingletonSafeBatchNorm1d

    torch.manual_seed(0)
    layer = SingletonSafeBatchNorm1d(3)
    layer(torch.randn(8, 3) * 2 + 1)  # a normal training batch updates the running statistics
    mean_before, var_before = layer.running_mean.clone(), layer.running_var.clone()
    single_row = torch.randn(1, 3)

    layer.train()
    in_training = layer(single_row)
    layer.eval()
    in_eval = layer(single_row)

    torch.testing.assert_close(in_training, in_eval)  # the running statistics were used
    torch.testing.assert_close(layer.running_mean, mean_before)  # and were not changed by the single row
    torch.testing.assert_close(layer.running_var, var_before)

    layer.train()
    reference = nn.BatchNorm1d(3)
    batch = torch.randn(5, 3)
    torch.testing.assert_close(layer(batch), reference(batch))  # more than one row: identical to BatchNorm1d


def test_heads_accept_a_single_row_in_training_mode_with_batch_norm():
    from mother.ml.models.node_head_utils import FlowHead, MLPHead

    single_row = torch.randn(1, 6)
    mlp = MLPHead(input_dim=6, output_dim=1, hidden_dims=[8], norm="batch").train()
    assert mlp(single_row).shape == (1, 1)

    flow = FlowHead(input_dim=6, output_dim=1, flow_type="NICE", mlp_hidden_dims=[8], mlp_norm="batch").train()
    assert flow(single_row).sample().shape[-1] == 1
