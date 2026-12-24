# SPDX-License-Identifier: Apache-2.0
"""Immutable program contracts for the diffusion V2 runtime.

The package root intentionally exports nothing.  Consumers import the
versioned IR, operation, validator, or compiler module explicitly so adding a
runtime implementation later cannot make contract-only imports heavyweight.
"""

__all__: tuple[str, ...] = ()
