# Stage checkpoints

## Stage 0: architecture

Design recorded in `architecture.md`. Behaviour of tblite 0.8.0 that its API page does not
specify was measured directly on distorted water:

- `gradient` is +dE/dR (matches central differences), so forces are its negative
- `uhf` is the number of unpaired electrons, i.e. multiplicity - 1
- SCF non-convergence raises `TBLiteRuntimeError("SCF not converged in N cycles")`
- an odd-electron system with `uhf=0` is accepted silently and computed as a doublet,
  so the adapter must reject a charge/multiplicity mismatch itself

## Stage 1: core SDK

Models, interfaces, result type, units, validity and comparability checks.
`pytest`: 49 passed.

## Stage 2: scientific validation

Custom adapter, comparison, energy-force and translation validators, V1 to V4 faults.
The harmonic potential is checked against a hand calculation. `pytest`: 91 passed.

## Stage 3: backends

tblite 0.8.0 and OpenMM 8.6.1, real calculations. xTB is checked against the SiH4 energy in
the tblite documentation and against raw tblite output; OpenMM against the analytical
expression and a dimer worked out by hand. `pytest`: 122 passed.

## Stage 4: regression and batch execution

Baseline store without overwrite, sequential runner with exception isolation.
`pytest`: 161 passed.

## Stage 5: quality assurance

- Full suite: 180 passed. T01 to T12 and all four examples are covered end to end.
- Wheel installed without backends: 153 passed, 15 skipped (all need tblite or OpenMM).
- Python 3.10, NumPy 1.24.0, tblite 0.4.0, OpenMM 8.1.1: 180 passed.
- Python 3.12, tblite 0.6.0, OpenMM 8.4.0: 180 passed.
- tblite 0.5.0 on Python 3.10: not tested, no wheel for this machine and its build failed.
- Random energy noise of 1e-10 to 1e-6 eV on the correct harmonic potential, 1200 runs of the
  gradient check: only PASS or INCONCLUSIVE, no false FAIL.
- 14 deliberate defects put into the SDK one at a time (sign, units, tolerances, error
  estimates, checks): the unit and integration tests caught all of them.

## Stage 6: delivery

README (its first example was executed), test report, batch report, requirements review.
