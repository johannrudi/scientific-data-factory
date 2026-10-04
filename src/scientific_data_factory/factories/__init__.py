"""Registry of the available factories.

Factory modules import from the submodules (``scientific_data_factory.spec``,
``.prior``, ``.cli``, ...), never from the package root, so importing the
package does not cycle; ``cli.main`` imports this registry lazily.
"""

from scientific_data_factory.spec import FactorySpec

# filled with FactorySpec objects in later steps
FACTORIES: dict[str, FactorySpec] = {}
