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

"""Restricted YAML loading for saved experiment configs.

``config.yml`` files are shared together with trained models, so they must be
treated as untrusted input.  ``yaml.Loader`` constructs arbitrary Python
objects (for example ``!!python/object/apply:os.system [...]``) while parsing,
which runs code before the loaded config is ever checked.

This loader is derived from ``yaml.SafeLoader`` and only registers constructors
for the tags ``ExperimentConfig.save_config()`` (a plain ``yaml.dump`` of the
config dataclasses) actually writes:

- ``!!python/object:nerfstudio.<...>`` for nerfstudio config dataclasses,
- ``!!python/name:nerfstudio.<...>`` for the ``_target`` class references,
- ``!!python/object/apply:`` for ``pathlib`` paths and nerfstudio ``Enum``
  members (the only callables a dumped config contains),
- ``!!python/tuple``.

Every other Python tag (``python/object/apply`` of anything else,
``python/object/new``, ``python/module``, names outside ``nerfstudio.*``, ...)
is rejected with a ``yaml.constructor.ConstructorError``.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import pathlib
from typing import Any

import yaml

_PATH_CLASSES = {
    "pathlib.Path": pathlib.Path,
    "pathlib.PosixPath": pathlib.PosixPath,
    "pathlib.WindowsPath": pathlib.WindowsPath,
    "pathlib.PurePath": pathlib.PurePath,
    "pathlib.PurePosixPath": pathlib.PurePosixPath,
    "pathlib.PureWindowsPath": pathlib.PureWindowsPath,
}


def _resolve_nerfstudio_name(loader: yaml.SafeLoader, node: yaml.Node, name: str) -> Any:
    """Resolve ``nerfstudio.<module>.<attr>`` or raise a ConstructorError."""
    module_name, _, attr = name.rpartition(".")
    if not (module_name == "nerfstudio" or module_name.startswith("nerfstudio.")) or not attr:
        raise yaml.constructor.ConstructorError(
            None, None, f"refusing to load {name!r} from a config file: only nerfstudio.* names are allowed", node.start_mark
        )
    module = importlib.import_module(module_name)
    return getattr(module, attr)


class RestrictedConfigLoader(yaml.SafeLoader):
    """SafeLoader that can read configs written by ``save_config()`` and nothing else."""


def _construct_config_object(loader: RestrictedConfigLoader, suffix: str, node: yaml.Node) -> Any:
    cls = _resolve_nerfstudio_name(loader, node, suffix)
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise yaml.constructor.ConstructorError(
            None, None, f"refusing to construct {suffix!r} from a config file: not a nerfstudio config dataclass", node.start_mark
        )
    state = loader.construct_mapping(node, deep=True)
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj


def _construct_config_name(loader: RestrictedConfigLoader, suffix: str, node: yaml.Node) -> Any:
    # ``_target`` fields are dumped as ``!!python/name:nerfstudio.<...> ''``.
    cls = _resolve_nerfstudio_name(loader, node, suffix)
    if not isinstance(cls, type):
        raise yaml.constructor.ConstructorError(
            None, None, f"refusing to load {suffix!r} from a config file: not a nerfstudio class", node.start_mark
        )
    return cls


def _construct_config_apply(loader: RestrictedConfigLoader, suffix: str, node: yaml.Node) -> Any:
    args = loader.construct_sequence(node, deep=True)
    if suffix in _PATH_CLASSES:
        if not all(isinstance(arg, str) for arg in args):
            raise yaml.constructor.ConstructorError(
                None, None, f"refusing to construct {suffix!r} from a config file: path parts must be strings", node.start_mark
            )
        return _PATH_CLASSES[suffix](*args)
    cls = _resolve_nerfstudio_name(loader, node, suffix)
    if isinstance(cls, type) and issubclass(cls, enum.Enum):
        return cls(*args)
    raise yaml.constructor.ConstructorError(
        None,
        None,
        f"refusing to call {suffix!r} from a config file: only pathlib paths and nerfstudio enums may be constructed",
        node.start_mark,
    )


def _construct_tuple(loader: RestrictedConfigLoader, node: yaml.Node) -> tuple:
    return tuple(loader.construct_sequence(node, deep=True))


RestrictedConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/object:", _construct_config_object)
RestrictedConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/name:", _construct_config_name)
RestrictedConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/object/apply:", _construct_config_apply)
RestrictedConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_tuple)


def load_config_yaml(text: str) -> Any:
    """Load a saved experiment config without constructing arbitrary Python objects."""
    return yaml.load(text, Loader=RestrictedConfigLoader)
