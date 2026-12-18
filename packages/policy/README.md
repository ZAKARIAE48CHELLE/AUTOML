# packages/policy

Shared governance policy, owned by E3 and enforced by E4: operation classes L0 to L3 × modes auto/guided/expert.

- `py/aistudio_policy.py`: pure functions, no I/O.
  - `assistant_may` is E3's own tool gate.
  - `requirements`, `satisfies`, `missing_requirements` and `policy_issues` define what E4 checks before an execution.
  - `MATRIX` holds the display text, which must match `packages/contracts/policy.json`.
- Loaded the same way as `packages/contracts`: by file path, from `POLICY_DIR` (mounted at `/policy` in Docker) or from the repository copy locally. See `services/e3-assistant-service/app/policy.py` and `services/e4-studio-service/app/policy.py`.
- Tests: `python -m pytest packages/policy/tests`.
