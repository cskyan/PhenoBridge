# Contributing

Install an editable environment with `python -m pip install -e ".[train,dev]"`.
Run `pytest -q`, `ruff check .`, `ruff format --check .`, and `python -m build` before submitting a change.

Changes to scoring or training should identify the affected manuscript equation or document a new assumption in `docs/METHODS.md`. Add tests with an independent mathematical expectation for substantive algorithm changes. Preserve graph and embedding provenance, deterministic ties, common evaluation denominators and validation/test separation.

Keep cohort records, credentials, external resources and generated models out of pull requests. Use minimal test cases for reproducible bug reports. New import adapters should report excluded or unmapped records.

When reporting results, include the graph release, mappings, configuration, candidate set and split procedure.
