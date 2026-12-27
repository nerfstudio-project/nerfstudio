"""Test restricted loading of saved experiment configs."""

from pathlib import Path

import pytest
import yaml

from nerfstudio.configs.method_configs import all_methods
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.utils.yaml_utils import load_config_yaml


def test_load_config_yaml_round_trip():
    """A config written by save_config() (yaml.dump) still loads."""
    config = all_methods["nerfacto"]
    loaded = load_config_yaml(yaml.dump(config))
    assert isinstance(loaded, TrainerConfig)
    assert loaded.method_name == config.method_name
    assert loaded.output_dir == config.output_dir
    assert loaded.pipeline.datamanager.data == config.pipeline.datamanager.data
    assert loaded.pipeline._target is config.pipeline._target


def test_load_config_yaml_rejects_apply(tmp_path: Path):
    """An apply tag must not run while the config is parsed."""
    marker = tmp_path / "pwned.txt"
    payload = f'experiment_name: !!python/object/apply:os.system ["touch {marker}"]\n'
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config_yaml(payload)
    assert not marker.exists()


@pytest.mark.parametrize(
    "payload",
    [
        "x: !!python/object/new:subprocess.Popen [['echo', 'hi']]\n",
        "x: !!python/name:os.system ''\n",
        "x: !!python/module:os ''\n",
        "x: !!python/object:os.environ {}\n",
        "x: !!python/object/apply:subprocess.check_output [['echo', 'hi']]\n",
    ],
)
def test_load_config_yaml_rejects_python_tags(payload: str):
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config_yaml(payload)
