# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Registry of the available factories.

Factory modules import from the submodules (`scientific_data_factory.factory`,
`.prior`, `.cli`, ...), never from the package root, so importing the
package does not cycle; `cli.main` imports this registry lazily.
"""

from scientific_data_factory.factories import ar1, fhn, lorenz63, lorenz96
from scientific_data_factory.factory import FactorySpec

FACTORIES: dict[str, FactorySpec] = {
    "ar1": ar1.SPEC,
    "fhn": fhn.SPEC,
    "fhnsg": fhn.SG_SPEC,
    "lorenz63": lorenz63.SPEC,
    "lorenz96": lorenz96.SPEC,
}
