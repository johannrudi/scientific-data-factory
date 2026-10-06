"""Index selector of the FHN factories: samples nearest to representative params."""

import sys

import numpy as np

from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    IndexSet,
    nearest_param_index_set,
)

# placeholder targets from explore §14.3, kept until real ones are chosen (§11)
PLACEHOLDER = {"regular": (0.7, 0.8), "fast": (0.3, 0.2)}
REPRESENTATIVE = {
    "train": PLACEHOLDER,  # name -> (alpha, beta)
    "validation": PLACEHOLDER,
    "test": PLACEHOLDER,
}


def select_indices(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Pick, per subset, the row nearest to each representative FHN parameter.

    Subsets without targets (e.g. an extra split) get no index sets. If two
    targets select the same sample, a warning is printed and the subset gets no
    ``representative`` set.

    Args:
        data: Dataset slice of one subset.
        rng: Random number generator; unused.

    Returns:
        ``{"representative": index set}``, or ``{}`` for a subset without
        targets or with a duplicate selection.
    """
    del rng  # unused
    if data.subset not in REPRESENTATIVE:
        return {}
    targets = np.array(list(REPRESENTATIVE[data.subset].values()))
    try:
        return {"representative": nearest_param_index_set(data, targets)}
    except DuplicateSelectionError as exc:
        print(
            f"warning: subset {data.subset}: {exc}; no representative index set",
            file=sys.stderr,
        )
        return {}
