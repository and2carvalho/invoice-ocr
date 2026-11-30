# Public release gate
- Confirm destination is a separate repository with no inherited Git objects or refs.
- Run the gate and tests against the exact candidate commit. Generate synthetic data locally, run the benchmark, inspect results without committing generated files.
- Manually audit all refs, tags, release assets, Git LFS pointers/objects, workflow artifacts and logs, forks, dependencies, secrets and author metadata.
- Confirm the model and fixture provenance; verify no customer identifiers or real invoices are present.
- Confirm permissions and licensing with the maintainer. Obtain human release approval before changing visibility.
- Historical metrics are not reproduced public benchmarks. Do not claim production deployment or marketplace certification.

Local validation is sufficient for the execution gate; a paid hosted runner is not required. Run `make validate-local` and record its result. If distributing the historical model, first review it using `scripts/audit_model.py` and the model reuse guide.
