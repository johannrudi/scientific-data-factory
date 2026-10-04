"""Command line interface of the data factory."""

from scientific_data_factory.factories import FACTORIES


def main(argv: list[str] | None = None) -> int:
    """Print the registered factories, one per line.

    Args:
        argv: Command line arguments; ``None`` means ``sys.argv[1:]``. Unused
            until the stage commands are added.

    Returns:
        The exit status, always ``0``.
    """
    del argv
    if not FACTORIES:
        print("no factories registered")
    for name in FACTORIES:
        print(name)
    return 0
