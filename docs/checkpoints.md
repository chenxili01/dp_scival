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
