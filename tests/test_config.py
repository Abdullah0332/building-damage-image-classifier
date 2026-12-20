import pytest

from damage_classifier.config import TrainConfig, load_config


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_missing_keys_fall_back_to_defaults(tmp_path):
    config = load_config(write(tmp_path, "arch: mobilenet_v3_small\nepochs: 3\n"))

    assert config.arch == "mobilenet_v3_small"
    assert config.epochs == 3
    assert config.batch_size == TrainConfig().batch_size


def test_scientific_notation_without_a_dot_is_still_a_float(tmp_path):
    # PyYAML parses 3e-4 as the string "3e-4".
    config = load_config(write(tmp_path, "learning_rate: 3e-4\n"))

    assert config.learning_rate == pytest.approx(0.0003)


@pytest.mark.parametrize(
    "text, message",
    [
        ("learning_rtae: 0.1\n", "Unknown config keys"),
        ("arch: vgg16\n", "arch must be one of"),
        ("epochs: 0\n", "epochs must be at least 1"),
        ("learning_rate: -1\n", "learning_rate must be positive"),
        ("pretrained: 'false'\n", "pretrained must be true or false"),
        ("batch_size: big\n", "batch_size must be a int"),
        ("- just\n- a list\n", "YAML mapping"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("name", ["resnet18.yaml", "mobilenet_v3_small.yaml"])
def test_shipped_configs_load(name):
    from pathlib import Path

    config = load_config(Path(__file__).parent.parent / "configs" / name)

    assert config.arch == name.removesuffix(".yaml")
