# Sample app (target repo for the Autonomous DevOps Agent)

Copy this file into each sample repo as AGENTS.md.

- Public GitHub repo. Small Python app with pytest tests and one GitHub Actions workflow (.github/workflows/ci.yml) that installs from requirements.txt and runs `pytest`.
- Keep app code under about 150 lines. Tests live in tests/. All tests pass on main.
- requirements.txt pins exact versions, so a failure injector can later change one pin.
- Allowed deps: Flask or FastAPI (web app) or numpy and scikit-learn (ML utility), plus pytest. Ask before adding anything else.
- Do not add failing or flaky tests. Failures are injected later on branches by scripts in the agent repo.
- Do not read or edit files outside the task's Touch list. Final reply: at most 5 lines.
