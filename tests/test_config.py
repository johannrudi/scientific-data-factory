# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the config files of the manufacture and mcmc commands."""

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from helpers import TINY_MCMC_CONFIG, TOY_SPEC, write_mcmc_config
from scientific_data_factory.config import (
    ConfigFile,
    ManufactureConfig,
    McmcConfig,
    TruePriorParamsFile,
    load_config,
    require_block,
)
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.io import sha256_file
from scientific_data_factory.samplers.base import EmceeConfig


def test_load_config_reads_every_block(tmp_path: Path) -> None:
    """Check the config of the tiny file, true_prior_params in the prior's order."""
    text = TINY_MCMC_CONFIG.replace(
        "{ alpha = 0.7, beta = 0.8 }", "{ beta = 0.8, alpha = 0.7 }"
    )
    path = write_mcmc_config(tmp_path, text)
    config = load_config(path, FHN_SPEC)
    assert config == ConfigFile(
        spec_settings={
            "nt": 200,
            "dt": 0.2,
            "observation_file": str(tmp_path / "fhn_observation.npy"),
        },
        manufacture=ManufactureConfig(
            true_prior_params=(0.7, 0.8), noise_level=0.05, seed=0
        ),
        mcmc=McmcConfig(
            sampler=EmceeConfig(n_walkers=4, move="de"), n_steps=20, seed=1
        ),
        path=path,
        sha256=sha256_file(path),
        content=tomllib.loads(path.read_text()),
    )
    assert config.record() == {
        "file": str(path),
        "sha256": sha256_file(path),
        "toml": tomllib.loads(path.read_text()),
    }


def test_blocks_are_optional_until_a_command_needs_them(tmp_path: Path) -> None:
    """Check that a config without a block loads and `require_block` names it."""
    text = TINY_MCMC_CONFIG.split("[manufacture]")[0]
    path = write_mcmc_config(tmp_path, text)
    config = load_config(path, FHN_SPEC)
    assert config.manufacture is None and config.mcmc is None
    for block in ("manufacture", "mcmc"):
        with pytest.raises(
            ValueError, match=f"{re.escape(str(path))}: {block}: missing config block"
        ):
            require_block(config, block)


def test_manufacture_spec_settings_apply_after_spec(tmp_path: Path) -> None:
    """Check that `[manufacture.spec]` is read and checked on top of `[spec]`."""
    text = TINY_MCMC_CONFIG.replace(
        "seed = 0\n", "seed = 0\n\n[manufacture.spec]\nrtol = 1e-8\nnt = 300\n"
    )
    config = load_config(write_mcmc_config(tmp_path, text), FHN_SPEC)
    manufacture = require_block(config, "manufacture")
    assert manufacture.spec_settings == {"rtol": 1e-8, "nt": 300}
    assert config.spec_settings["nt"] == 200


REDDEMCEE_SWEEP = [
    ('name = "emcee"', 'name = "reddemcee"'),
    ('move = "de"', "n_temps = 2\nsteps_per_sweep = 3"),
]


@pytest.mark.parametrize(
    ("replacements", "key", "fragment"),
    [
        ([("[mcmc]\n", "[sampler]\n")], "sampler", "unknown key"),
        (
            [("seed = 0\n", "seed = 0\nextra = 1\n")],
            "manufacture.extra",
            "unknown key",
        ),
        (
            [("seed = 0\n", "seed = -1\n")],
            "manufacture",
            "seed must be non-negative, got -1",
        ),
        (
            [("noise_level = 0.05", "noise_level = 0.0")],
            "manufacture",
            "noise_level must be positive",
        ),
        ([("seed = 1\n", "seed = -1\n")], "mcmc", "seed must be non-negative"),
        ([("noise_level = 0.05\n", "")], "manufacture.noise_level", "missing key"),
        ([("n_steps = 20\n", "")], "mcmc.n_steps", "missing key"),
        (
            [("[mcmc.sampler]\n", "[other]\n")],
            "other",
            "unknown key",
        ),
        (
            [('move = "de"', 'move = "de"\nn_temps = 4')],
            "mcmc.sampler.n_temps",
            "reddemcee",
        ),
        (
            [("beta = 0.8", "gamma = 0.8")],
            "manufacture.true_prior_params",
            "missing ['beta'], extra ['gamma']",
        ),
        (
            [("alpha = 0.7", "alpha = nan")],
            "manufacture.true_prior_params.alpha",
            "values must be finite",
        ),
        (
            [("alpha = 0.7", "alpha = 1")],
            "manufacture.true_prior_params.alpha",
            "expected a float, got the integer 1; write 1.0",
        ),
        (
            [("n_steps = 20", "n_steps = true")],
            "mcmc.n_steps",
            "expected an integer, got the boolean true",
        ),
        (
            [("n_walkers = 4", "n_walkers = 3")],
            "mcmc.sampler",
            (
                "2 * 2 = 4, for emcee; got 3 (the prior's flat layout has 2 values: "
                "alpha, beta)"
            ),
        ),
        (REDDEMCEE_SWEEP, "mcmc.sampler", "not a multiple of steps_per_sweep 3"),
        ([("nt = 200", "Nt = 200")], "spec.Nt", "unknown key"),
        ([("nt = 200", "nt = 200.0")], "spec.nt", "expected an integer"),
        ([("dt = 0.2", "dt = 1")], "spec.dt", "expected a float"),
        ([("nt = 200", "nt = 0")], "spec", "nt must be at least 1"),
        (
            [('observation_file = "', 'observation_file = "x.txt" #')],
            "spec",
            ".npy path",
        ),
        (
            [("seed = 0\n", "seed = 0\n\n[manufacture.spec]\nnt = 0\n")],
            "manufacture.spec",
            "nt must be at least 1",
        ),
    ],
    ids=[
        "old-block",
        "unknown-key",
        "negative-manufacture-seed",
        "zero-noise-level",
        "negative-mcmc-seed",
        "missing-noise-level",
        "missing-n-steps",
        "missing-sampler",
        "n-temps-with-emcee",
        "true-prior-params-names",
        "true-prior-params-nan",
        "int-for-float",
        "bool-for-int",
        "too-few-walkers",
        "steps-per-sweep",
        "unknown-setting",
        "setting-float-for-int",
        "setting-int-for-float",
        "setting-rejected",
        "observation-file-suffix",
        "manufacture-setting-rejected",
    ],
)
def test_load_config_rejects_bad_keys(
    tmp_path: Path, replacements: list[tuple[str, str]], key: str, fragment: str
) -> None:
    """Check that a bad config raises ValueError naming the file and dotted key."""
    text = TINY_MCMC_CONFIG
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new, 1)
    path = write_mcmc_config(tmp_path, text)
    with pytest.raises(ValueError) as excinfo:
        load_config(path, FHN_SPEC)
    message = str(excinfo.value)
    assert message.startswith(f"{path}: {key}: ")
    assert fragment in message
    # only an error caused by the number of values names the prior's layout
    assert ("flat layout" in message) == ("n_walkers" in message)


def test_missing_sampler_block_is_named(tmp_path: Path) -> None:
    """Check that `[mcmc]` without `[mcmc.sampler]` names the missing block."""
    text = TINY_MCMC_CONFIG.split("[mcmc.sampler]")[0]
    path = write_mcmc_config(tmp_path, text)
    with pytest.raises(ValueError, match="mcmc.sampler: missing config block"):
        load_config(path, FHN_SPEC)


# toy config on two axes: 7 sampled values, 14 walkers
TOY_CONFIG = """\
[manufacture]
true_prior_params = { a = 1.1, w = [[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]] }
noise_level = 0.05
seed = 0

[mcmc]
n_steps = 20
seed = 1

[mcmc.sampler]
name = "emcee"
n_walkers = 14
move = "de"
"""
TOY_W = np.array([[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]])
TOY_FILE_CONFIG = TOY_CONFIG.replace(
    "w = [[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", 'w = { file = "w.npy" }'
)


def test_load_toy_config_true_prior_params_inline_and_file(tmp_path: Path) -> None:
    """Check an inline array and a `.npy` file give the same flat true_prior_params."""
    np.save(tmp_path / "w.npy", TOY_W)
    inline = load_config(
        write_mcmc_config(tmp_path, TOY_CONFIG, "inline.toml"), TOY_SPEC
    )
    from_file = load_config(
        write_mcmc_config(tmp_path, TOY_FILE_CONFIG, "file.toml"), TOY_SPEC
    )
    inline_block = require_block(inline, "manufacture")
    file_block = require_block(from_file, "manufacture")
    expected = (1.1, *TOY_W.ravel().tolist())
    assert inline_block.true_prior_params == file_block.true_prior_params == expected
    assert inline.spec_settings == {}
    assert inline_block.true_prior_params_files == {}
    assert file_block.true_prior_params_files == {
        "w": TruePriorParamsFile(tmp_path / "w.npy", sha256_file(tmp_path / "w.npy"))
    }


@pytest.mark.parametrize(
    ("replacements", "key", "fragment"),
    [
        (
            [("[0.0, 0.1, -0.4]", "[0.0, 0.1]")],
            "manufacture.true_prior_params.w[1]",
            "expected an array of 3 entries, got 2",
        ),
        (
            [("[0.0, 0.1, -0.4]", "[0.0, 1, -0.4]")],
            "manufacture.true_prior_params.w[1][1]",
            "expected a float, got the integer 1",
        ),
        (
            [("a = 1.1", "a = [1.1]")],
            "manufacture.true_prior_params.a",
            "expected a float, got an array",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "missing.npy" }')],
            "manufacture.true_prior_params.w.file",
            "cannot read",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "wT.npy" }')],
            "manufacture.true_prior_params.w.file",
            "has shape (3, 2), expected (2, 3) of variable 'w'",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "w.npy", x = 1 }')],
            "manufacture.true_prior_params.w.x",
            "unknown key",
        ),
        (
            [("[mcmc]", "[spec]\nnt = 10\n\n[mcmc]")],
            "spec.nt",
            "unknown key",
        ),
    ],
    ids=[
        "short-row",
        "int-in-array",
        "array-for-scalar",
        "missing-file",
        "file-shape",
        "file-extra-key",
        "settings",
    ],
)
def test_load_toy_config_rejects(
    tmp_path: Path, replacements: list[tuple[str, str]], key: str, fragment: str
) -> None:
    """Check that a bad toy config raises ValueError naming the file and dotted key."""
    np.save(tmp_path / "w.npy", TOY_W)
    np.save(tmp_path / "wT.npy", TOY_W.T)
    text = TOY_CONFIG
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path = write_mcmc_config(tmp_path, text, "toy.toml")
    with pytest.raises(ValueError) as excinfo:
        load_config(path, TOY_SPEC)
    message = str(excinfo.value)
    assert message.startswith(f"{path}: {key}: ")
    assert fragment in message
