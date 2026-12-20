# Repository guidance

Install with `python -m pip install -e '.[dev]'`. Run `ruff check src tests --select F`, `node --check src/pedot_sim/web/app.js`, `node --test tests/test_live_view.js` and `MPLBACKEND=Agg pytest tests`. Keep the separate numerical-verification CI job. Numerical convergence does not establish experimental validity; retain units, provenance and model limitations.
Define an observable completion criterion before a behavior change. Use a small regression test or a real interaction when it provides meaningful evidence. Report checks actually run and any blockers; do not weaken checks to obtain a pass.

Keep persistent instructions limited to project facts, constraints and commands that are not reliably discoverable. Put enforceable requirements in tests or CI, and read detailed documentation only when relevant.
