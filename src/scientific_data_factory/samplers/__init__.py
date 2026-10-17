# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC samplers behind one interface, ``base.run_sampler``.

``run_sampler`` takes one config per package. ``base`` imports no sampler
package; the adapter modules ``emcee_sampler``, ``reddemcee_sampler``, and
``pints_sampler`` import theirs and are imported lazily by ``run_sampler``, so
the packages of the ``mcmc`` extra stay optional.
"""
