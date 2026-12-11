# UI & Tables Redesign Implementation Plan

> **Spec:** [2026-12-11-ui-tables-redesign.md](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/docs/superpowers/specs/2026-12-11-ui-tables-redesign.md)

- [x] **Task 1:** Write Superpowers spec & plan docs and upgrade `DESIGN.md` to full 9-section `awesome-design-md` standard.
- [ ] **Task 2:** Expose `real_external_funsd` in `src/forensic_watermark/server/app.py` and extend `tests/test_adversarial_and_xai.py` contract assertions.
- [ ] **Task 3:** Rebuild `src/forensic_watermark/server/static/index.html` with full-width stacked tables, toolbars, filter pills, count badges, sortable headers, clean FUNSD table, and clean roster containers.
- [ ] **Task 4:** Rebuild `src/forensic_watermark/server/static/styles.css` implementing 9-section `DESIGN.md` ledger tokens, `.cell-meter`, `.status-chip`, `.roster-card`, sticky `thead`, `.table-toolbar`, and responsive rules.
- [ ] **Task 5:** Upgrade `src/forensic_watermark/server/static/app.js` with Turkish date/engine formatters, sorting, filter pills, `.roster-card` row deletion, FUNSD benchmark rendering, and academic multi-table rendering.
- [ ] **Task 6:** Verify WCAG AA contrast (`contrast-check.py`), `node --check`, static DOM/em-dash contract, full `pytest -v`, and live `http://127.0.0.1:8000` health/endpoints.
- [ ] **Task 7:** Update `graphify-out/GRAPH_REPORT.md` & `graph.json`, commit, and push to `origin main`.
