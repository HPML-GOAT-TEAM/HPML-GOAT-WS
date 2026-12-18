import pytest

from ssd.config import Config


def config_shell(K=2):
    config = Config.__new__(Config)
    config.speculate_k = K
    return config


def test_fan_out_validation_copies_and_checks_capacity():
    config = config_shell()
    values = [1, 2, 3]
    result = config._validate_fan_out_list("fan", values, vocab_size=4)
    assert result == values and result is not values
    with pytest.raises(ValueError):
        config._validate_fan_out_list("fan", [1, 2], vocab_size=4)
    with pytest.raises(ValueError):
        config._validate_fan_out_list("fan", [True, 1, 1], vocab_size=4)
    with pytest.raises(ValueError):
        config._validate_fan_out_list("fan", [4, 0, 0], vocab_size=4)


class FakeHFConfig:
    max_position_embeddings = 4096
    vocab_size = 16


def test_async_config_requires_fixed_budget_and_valid_trace_depth(monkeypatch):
    monkeypatch.setattr("ssd.config.os.path.isdir", lambda _: True)
    monkeypatch.setattr(
        "ssd.config.AutoConfig.from_pretrained", lambda _: FakeHFConfig())
    common = dict(
        model="target", draft="draft", speculate=True, draft_async=True,
        speculate_k=2, async_fan_out=2,
    )
    with pytest.raises(ValueError, match="fixed async_fan_out budget"):
        Config(**common, fan_out_list=[1, 1, 1], fan_out_list_miss=[1, 1, 1])
    with pytest.raises(ValueError, match="candidate capacity"):
        Config(**common, trace_dir="trace", trace_rank_depth=16)
    with pytest.raises(ValueError, match="positive integer"):
        Config(**{**common, "async_fan_out": True})
    with pytest.raises(ValueError, match="speculate_k"):
        Config(**{**common, "speculate_k": -1})
    with pytest.raises(ValueError, match="trace_dir"):
        Config(**common, trace_dir="")
