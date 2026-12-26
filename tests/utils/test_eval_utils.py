# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for evaluation utilities and moved run directories.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.data.datasets.base_dataset import DataparserOutputs, InputDataset
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import Model, ModelConfig, VanillaPipelineConfig
from nerfstudio.scripts.viewer.run_viewer import RunViewer
from nerfstudio.utils import eval_utils


class _DummyDataManager:
    """Minimal data manager for eval_setup tests."""

    def __init__(self, *args, **kwargs) -> None:
        self.train_dataset = InputDataset(
            DataparserOutputs(
                image_filenames=[Path("frame.png")],
                cameras=Cameras(
                    camera_to_worlds=torch.ones((1, 3, 4), dtype=torch.float32),
                    fx=1.0,
                    fy=1.0,
                    cx=1.0,
                    cy=1.0,
                    width=2,
                    height=2,
                ),
            )
        )

    def to(self, *args, **kwargs):
        return self


class _DummyModel(Model):
    """Minimal model with a single parameter for checkpoint loading tests."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.param = nn.Parameter(torch.ones((2,)))


def _create_saved_run(base_root: Path) -> TrainerConfig:
    """Create a saved config.yml and checkpoint under base_root/outputs."""
    config = TrainerConfig(
        method_name="test-method",
        output_dir=base_root / "outputs",
        experiment_name="lego",
        timestamp="2026-01-01_000000",
        pipeline=VanillaPipelineConfig(
            datamanager=VanillaDataManagerConfig(_target=_DummyDataManager),
            model=ModelConfig(_target=_DummyModel),
        ),
    )
    config.save_config()

    pipeline = config.pipeline.setup(device="cpu", test_mode="inference")
    state_dict = pipeline.state_dict()
    state_dict["_model.param"].mul_(3.0)

    checkpoint_dir = config.get_checkpoint_dir()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 5, "pipeline": state_dict}, checkpoint_dir / "step-000000005.ckpt")
    return config


def test_eval_setup_moved_run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """eval_setup should load checkpoints relative to config_path when the run folder is moved or renamed."""
    config = _create_saved_run(tmp_path)
    original_base_dir = config.get_base_dir()
    moved_base_dir = tmp_path / "renamed_run"
    shutil.move(str(original_base_dir), str(moved_base_dir))

    monkeypatch.setitem(eval_utils.all_methods, "test-method", config)
    loaded_config, loaded_pipeline, checkpoint_path, step = eval_utils.eval_setup(
        moved_base_dir / "config.yml",
        test_mode="inference",
    )

    assert step == 5
    assert checkpoint_path == moved_base_dir / "nerfstudio_models" / "step-000000005.ckpt"
    assert loaded_config.load_dir == moved_base_dir / "nerfstudio_models"
    assert torch.allclose(getattr(loaded_pipeline.model, "param").cpu(), torch.full((2,), 3.0))


def test_eval_setup_falls_back_to_original_checkpoint_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """eval_setup should fall back to config.get_checkpoint_dir() when no relative checkpoint folder exists."""
    config = _create_saved_run(tmp_path)
    standalone_dir = tmp_path / "standalone"
    standalone_dir.mkdir()
    standalone_config = standalone_dir / "config.yml"
    shutil.copy(config.get_base_dir() / "config.yml", standalone_config)

    monkeypatch.setitem(eval_utils.all_methods, "test-method", config)
    loaded_config, _, checkpoint_path, step = eval_utils.eval_setup(
        standalone_config,
        test_mode="inference",
    )

    assert step == 5
    assert loaded_config.load_dir == config.get_checkpoint_dir()
    assert checkpoint_path == config.get_checkpoint_dir() / "step-000000005.ckpt"


def test_run_viewer_uses_config_parent_as_base_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RunViewer should pass the config file directory rather than the stale config.get_base_dir() to _start_viewer."""
    config = _create_saved_run(tmp_path)
    moved_base_dir = tmp_path / "renamed_run"
    shutil.move(str(config.get_base_dir()), str(moved_base_dir))

    monkeypatch.setitem(eval_utils.all_methods, "test-method", config)
    with patch("nerfstudio.scripts.viewer.run_viewer._start_viewer") as mock_start_viewer:
        RunViewer(load_config=moved_base_dir / "config.yml").main()
        assert mock_start_viewer.call_count == 1
        assert mock_start_viewer.call_args.kwargs["base_dir"] == moved_base_dir

        monkeypatch.chdir(moved_base_dir)
        RunViewer(load_config=Path("config.yml")).main()
        assert mock_start_viewer.call_count == 2
        assert mock_start_viewer.call_args.kwargs["base_dir"] == moved_base_dir.resolve()
