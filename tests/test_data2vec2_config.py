"""Config keys for the data2vec 2.0-style latent loss (Stage 0).

The keys are inert unless data2vec2 is true; these tests cover defaults,
coercion and rejection only.
"""

import dataclasses

import pytest

from nanoplm.cli.pretrain import _load_pretrain_config
from nanoplm.pretraining.config import PretrainingConfig
from tools.schema_gen import gates

_RAW = {
    "dataset_dir": "/tmp/dataset",
    # wsd is the default schedule and requires a duration budget.
    "stable_tokens": 9000000,
    "decay_tokens": 1000000,
}


def test_defaults_off():
    cfg = PretrainingConfig(dataset_dir="/tmp")
    assert cfg.data2vec2 is False
    assert cfg.d2v2_lambda is None
    assert cfg.d2v2_loss_scale == 1.0
    assert cfg.d2v2_ema_decay_start == 0.9999
    assert cfg.d2v2_ema_decay_end == 0.99999
    assert cfg.d2v2_ema_anneal_steps == 100000
    assert cfg.d2v2_head_layers == 2
    assert cfg.d2v2_start_step == 0
    assert cfg.d2v2_target == "residual"


def test_off_leaves_other_fields_unchanged():
    base = {
        f.name: getattr(PretrainingConfig(dataset_dir="/tmp"), f.name)
        for f in dataclasses.fields(PretrainingConfig)
        if not f.name.startswith(("data2vec2", "d2v2_"))
    }
    cfg = PretrainingConfig(
        dataset_dir="/tmp", data2vec2=False, d2v2_lambda=0.5, d2v2_loss_scale=2.0,
        d2v2_ema_decay_start=0.5, d2v2_ema_decay_end=0.6, d2v2_ema_anneal_steps=7,
        d2v2_head_layers=3,
    )
    for name, value in base.items():
        assert getattr(cfg, name) == value, name


def test_yaml_strings_are_normalised():
    cfg = _load_pretrain_config(
        {**_RAW, "data2vec2": "True", "d2v2_lambda": "2.9e-4", "d2v2_loss_scale": "1e-3",
         "d2v2_ema_decay_start": "0.999", "d2v2_ema_decay_end": "1",
         "d2v2_ema_anneal_steps": "3000", "d2v2_head_layers": "1"}
    )
    assert cfg.data2vec2 is True
    assert cfg.d2v2_lambda == 2.9e-4
    assert cfg.d2v2_loss_scale == 1e-3
    assert cfg.d2v2_ema_decay_start == 0.999
    assert cfg.d2v2_ema_decay_end == 1.0
    assert cfg.d2v2_ema_anneal_steps == 3000
    assert cfg.d2v2_head_layers == 1


def test_direct_string_bool_is_parsed():
    assert PretrainingConfig(dataset_dir="/tmp", data2vec2="false").data2vec2 is False
    assert PretrainingConfig(dataset_dir="/tmp", data2vec2=" TRUE ").data2vec2 is True


def test_yaml_null_lambda_stays_auto():
    assert _load_pretrain_config({**_RAW, "d2v2_lambda": None}).d2v2_lambda is None


@pytest.mark.parametrize("value", [0, 0.0, 0.45, 1])
def test_lambda_accepts_non_negative(value):
    cfg = PretrainingConfig(dataset_dir="/tmp", d2v2_lambda=value)
    assert cfg.d2v2_lambda == float(value) and isinstance(cfg.d2v2_lambda, float)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_decay_closed_range_accepted(value):
    # [0, 1] as in data2vec 2.0; 1 = frozen teacher.
    cfg = PretrainingConfig(
        dataset_dir="/tmp", d2v2_ema_decay_start=value, d2v2_ema_decay_end=value
    )
    assert cfg.d2v2_ema_decay_start == value and cfg.d2v2_ema_decay_end == value


def test_zero_anneal_steps_allowed():
    assert PretrainingConfig(dataset_dir="/tmp", d2v2_ema_anneal_steps=0).d2v2_ema_anneal_steps == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("d2v2_lambda", -0.1),
        ("d2v2_lambda", float("nan")),
        ("d2v2_lambda", float("inf")),
        ("d2v2_lambda", "abc"),
        ("d2v2_loss_scale", 0),
        ("d2v2_loss_scale", -1.0),
        ("d2v2_loss_scale", float("nan")),
        ("d2v2_loss_scale", None),
        ("d2v2_ema_decay_start", -0.01),
        ("d2v2_ema_decay_start", 1.01),
        ("d2v2_ema_decay_start", float("nan")),
        ("d2v2_ema_decay_end", 1.5),
        ("d2v2_ema_decay_end", "abc"),
        ("d2v2_ema_anneal_steps", -1),
        ("d2v2_ema_anneal_steps", "abc"),
        ("d2v2_head_layers", 0),
        ("d2v2_head_layers", None),
        ("d2v2_start_step", -1),
        ("d2v2_start_step", "abc"),
        ("d2v2_start_step", None),
    ],
)
def test_rejects_invalid_values(field, value):
    with pytest.raises(ValueError, match=field):
        PretrainingConfig(dataset_dir="/tmp", **{field: value})


def test_start_step_yaml_string_is_coerced():
    cfg = _load_pretrain_config({**_RAW, "data2vec2": True, "d2v2_start_step": "500"})
    assert cfg.d2v2_start_step == 500 and isinstance(cfg.d2v2_start_step, int)


@pytest.mark.parametrize("value", [0, 1, 10**9])
def test_start_step_accepts_non_negative(value):
    # Past the run's total steps is allowed; the pipeline only warns.
    assert PretrainingConfig(dataset_dir="/tmp", d2v2_start_step=value).d2v2_start_step == value


@pytest.mark.parametrize("value, expected", [
    ("residual", "residual"), ("ffn", "ffn"), (" FFN ", "ffn"), ("Residual", "residual"),
])
def test_target_accepts_residual_and_ffn(value, expected):
    assert PretrainingConfig(dataset_dir="/tmp", d2v2_target=value).d2v2_target == expected


@pytest.mark.parametrize("value", ["", "mlp", "attn", "block", None, 1])
def test_target_rejects_other_values(value):
    with pytest.raises(ValueError, match="d2v2_target"):
        PretrainingConfig(dataset_dir="/tmp", d2v2_target=value)


def test_target_from_yaml():
    cfg = _load_pretrain_config({**_RAW, "data2vec2": True, "d2v2_target": "ffn"})
    assert cfg.d2v2_target == "ffn"


def test_rejects_fp8():
    with pytest.raises(ValueError, match="data2vec2"):
        PretrainingConfig(dataset_dir="/tmp", data2vec2=True, fp8=True)


def test_fp8_alone_allowed():
    cfg = PretrainingConfig(dataset_dir="/tmp", fp8=True)
    assert cfg.fp8 is True and cfg.data2vec2 is False


def test_d2v2_keys_gated_on_data2vec2():
    g = gates.visibility_gates()
    d2v2_fields = [f.name for f in dataclasses.fields(PretrainingConfig)
                   if f.name.startswith("d2v2_")]
    assert d2v2_fields
    for name in d2v2_fields:
        assert g[name] == {"field": "data2vec2", "op": "==", "value": True}
    assert "data2vec2" not in g
