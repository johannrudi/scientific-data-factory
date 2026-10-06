"""Baseline of the M1 array output, frozen before any M2 edit.

This is a temporary migration test of plan 2026.001 M2: it proves that M2 does
not change a byte of the ``.npy`` files written by ``fhn``, ``ar1``, and
``lorenz63`` (plan §1.4, §6a), and it is deleted in §9 step 13 after
verification.

Regenerate the frozen values with ``uv run python tests/test_m1_baseline.py``
and paste the printed dict over ``BASELINE``. The values were generated with
numpy 2.5.3 and scipy 1.18.1.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from scientific_data_factory import cli

BASELINE: dict[str, dict[str, str]] = {
    "fhn": {
        "fhn/fhn_test_N8_params.npy": "977aa7dd29a90dd33d98bfaf78c0c98886f6834a4b8ee182cb650aab1f11e999",
        "fhn/fhn_test_N8_states_Nt2000_dt0.2.npy": "4f4f789926f5bfd94a62311b00e461135e8bcf2ae6f2f7bd831ec7ffc1413cb0",
        "fhn/fhn_test_N8_stats_Nt2000_dt0.2.npy": "5604e3d291872798f9084dd99954c457752a7bb6c861c4e1939fe9f65cb555fd",
        "fhn/fhn_timesteps_Nt2000_dt0.2.npy": "25fbec06df93799885760c70dbd8d6f393cbbb66f0a0630d4a7851e51d469fe2",
        "fhn/fhn_train_N8_params.npy": "d1254c2c7a29fa467b10ba3bbc8557bdaf051e963c2ad8874a91871339b37b63",
        "fhn/fhn_train_N8_states_Nt2000_dt0.2.npy": "d82aa2457e5ecb12b5360e06b9c192ce3994003f7df2541c7965ec3e8beadb6e",
        "fhn/fhn_train_N8_stats_Nt2000_dt0.2.npy": "1dc345e54f2f662cb7fa10885ef829d178c93b410ec66a3da5687099ef7debd0",
    },
    "ar1": {
        "ar1/ar1_test_N8_params.npy": "483028c23db2cd2b525d6de09cdd932a5b19f9afe4515e4918e806ebeac14ce4",
        "ar1/ar1_test_N8_states_nvars1_Nt200_dt0.2.npy": "04df30ee0cb876c4caf62a6131e5380473c34a8c630121890729befe8b1b460c",
        "ar1/ar1_timesteps_Nt200_dt0.2.npy": "636314b000687457f3ecb57f4328cf5e10029e6cc2f2e9a818321af0d00361ec",
        "ar1/ar1_train_N8_params.npy": "9ca0c02813d5940d7325ece2f6229f51bc9a9d9bd29ab912df9329f4a7eaee9c",
        "ar1/ar1_train_N8_states_nvars1_Nt200_dt0.2.npy": "a61d32eebe55731ef67595e40616438457a11e35a6889645a7b49aedd24e65fc",
    },
    "lorenz63": {
        "lorenz63/lorenz63_test_N8_params.npy": "0739f9a540eb5c49b411c47685027ebc63a7fdd40efc7fa139885b3651ba0ae5",
        "lorenz63/lorenz63_test_N8_states_Nt200_dt0.025.npy": "25d53e8ad3776597b559bfd2da6f77d3b0be7e56b63741beaf3ba03700ea4442",
        "lorenz63/lorenz63_timesteps_Nt200_dt0.025.npy": "ec282118f9d0e3d2ba9c273a28b3afb10a1681cc0cd3d07069e98c5d6c420627",
        "lorenz63/lorenz63_train_N8_params.npy": "7c71abbbf624fc5ecd5f4afbb52b66392be34954087867844fd2e857e4ace34a",
        "lorenz63/lorenz63_train_N8_states_Nt200_dt0.025.npy": "67ba70c265192f0a31091f00054b6d7fa34730bf6964ed39a359b98d9e7dd5df",
    },
}


def commands(tmp: Path) -> dict[str, list[str]]:
    """Return the baseline command line of each factory.

    Args:
        tmp: Output directory passed as ``--save-dir``.

    Returns:
        Arguments of ``cli.main`` per factory name.
    """
    common = ["all", "--n-samples", "8", "--seed", "1"]
    return {
        "fhn": ["fhn", *common, "--save-dir", str(tmp)],
        "ar1": ["ar1", *common, "--Nt", "200", "--save-dir", str(tmp)],
        "lorenz63": ["lorenz63", *common, "--Nt", "200", "--save-dir", str(tmp)],
    }


def npy_hashes(tmp: Path) -> dict[str, str]:
    """Return the sha256 of every ``.npy`` file under a directory.

    Args:
        tmp: Directory to search recursively.

    Returns:
        Hex digest per path relative to ``tmp`` in POSIX form.
    """
    return {
        path.relative_to(tmp).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(tmp.rglob("*.npy"))
    }


def run(factory: str, tmp: Path) -> dict[str, str]:
    """Run the baseline command of a factory and hash its arrays.

    Args:
        factory: Factory name, a key of ``commands``.
        tmp: Empty output directory.

    Returns:
        Hex digest per ``.npy`` path relative to ``tmp``.

    Raises:
        RuntimeError: If the command returns a nonzero status.
    """
    status = cli.main(commands(tmp)[factory])
    if status != 0:
        raise RuntimeError(f"{factory} exited with status {status}")
    return npy_hashes(tmp)


# factories of the baseline, in the order of the commands
FACTORIES = list(commands(Path()))


@pytest.mark.parametrize("factory", FACTORIES)
def test_npy_bytes_unchanged(tmp_path: Path, factory: str) -> None:
    """Check that every ``.npy`` file equals the frozen M1 baseline."""
    assert run(factory, tmp_path) == BASELINE[factory]


if __name__ == "__main__":
    # regenerate the frozen values
    result: dict[str, dict[str, str]] = {}
    for name in FACTORIES:
        with tempfile.TemporaryDirectory() as directory:
            result[name] = run(name, Path(directory))
    print("BASELINE: dict[str, dict[str, str]] = " + json.dumps(result, indent=4))
