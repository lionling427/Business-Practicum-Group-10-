# Ask AI ↔ page result parity

Ask AI does not run arbitrary analysis. It retrieves **executed results** from
`src/tools/analyst_catalog.py`; every result carries a `result_id`, a binding
(user, role, upload, scope, team, wave, assumptions, rule version) and an explicit
`ranking_basis` / `availability`. Charts and deck slides are built only from a stored
`result_id` (`src/tools/analyst_artifacts.py`) and are revalidated before display or
export. No analytical formula was changed for this guardrail.

This file lists which page results the agent can reproduce exactly, how each is
tested, and what is still unsupported. "Covered" means a test compares the catalog
result with the page's own owner function on the same upload.

## Guardrails added with the Tools work

| Gap | Fix | Test |
|---|---|---|
| First 25 heatmap teams hit the result-size limit | Results are stored up to 60k characters. What the model sees is bounded separately by `analyst_runtime.model_view`. It keeps the top rows in rank order and reports `rows_total`. Charts use every stored row. | `test_page_result_parity.py::test_heatmap_top_25_*`, `::test_model_receives_bounded_top_25_*` |
| Watchlist top 25 exceeded the limit (about 12k characters) | Same as above | `::test_watchlist_top_n_*` |
| "Choose teams by watchlist urgency and chart their Q12 averages" became a generic Q12 result | `rank_teams` rows now carry numeric `rank`, `q12_average` and `urgency`. `requested_basis` detects a named rule (heatmap, watchlist/urgency, Priority teams, Strategy list, productivity ranking). The answer is rejected and corrected once if it does not use that rule, or if a chart was built from another result. If the correction also fails, the app retrieves the rule itself and builds the chart from that result ID. | `::test_watchlist_chart_request_never_falls_back_*`, `::test_named_rules_are_detected_*` |
| A watchlist with no urgency signal was labelled `watchlist` | `ranking_basis` is `urgency_then_q12` or `q12_descriptive`, using the same rule as the heatmap. The verdict says the order is descriptive. | `::test_watchlist_top_n_*` (survey-only case) |
| Page watchlist filters had no catalog equivalent | `rank_teams` watchlist accepts `department` and `attention_only`. Attention-only is `unassessable` without tested outcomes or a useful risk model, and `zero_matches` only when it was assessed. | `::test_watchlist_page_filters_*`, `::test_attention_only_*` |
| Charts of a ranking were re-sorted alphabetically | Nominal x axes keep the result's row order (`sort=None`) | `::test_chart_is_built_from_the_ranking_result_id_*` |

Test uploads are generated with arbitrary wave numbers, team counts and outcome
coverage: survey-only, multi-wave, partial outcomes, and assessable zero-match. No
demo file or wave number is hard-coded.

## Covered result pairs

| Page result | Catalog operation | Parity test |
|---|---|---|
| Team drill-down → Watchlist (order, department filter, needs-attention filter) | `rank_teams` basis=watchlist (+ `department`, `attention_only`) | `test_page_result_parity.py` |
| Team drill-down → Heatmap (first 25, cell suppression, basis) | `rank_teams` basis=heatmap | `test_page_result_parity.py`, `test_result_contract.py::test_survey_only_heatmap_*`, `::test_small_team_item_cell_*` |
| Team drill-down → selected-team Priority / Needs attention panel | `team_evidence` | `test_team_followups.py`, `test_team_evidence.py` |
| Team drill-down → Teams that moved | `change` kind=teams | `test_result_contract.py::test_team_movers_chart_*` |
| Strategy → Start here | `rank_teams` basis=strategy | `test_strategy_binding.py`, `test_analyst_workbench.py::test_existing_strategy_rule_*` |
| Priority teams | `rank_teams` basis=priority | `test_result_contract.py::test_partial_outcomes_*`, `test_page_result_parity.py::test_assessable_zero_match_*` |
| Recommendations team plans / levers | `rank_teams` basis=productivity, `recommendation_levers` | `test_result_contract.py::test_recommendations_catalog_*` |
| Executive summary tiles and scorecard | `overview_tiles`, `overview_scorecard` | `test_result_contract.py::test_survey_only_heatmap_*`, `::test_executive_scorecard_*` |
| Trends → item change for a wave pair | `change` kind=items | `test_result_contract.py::test_change_chart_and_catalog_*` |
| Financial impact receipts, department costs, factor scenario | `financial_receipt`, `financial_scenario` | `test_result_contract.py::test_multiwave_financial_*`, `::test_department_*`, `::test_financial_factor_*` |
| Predictions → engagement forecast | `forecast` | `test_result_contract.py::test_multiwave_financial_page_receipt_and_forecast_*` |
| Predictions → turnover risk by group | `group_risk` | `test_result_contract.py::test_group_risk_*` |
| Strengths company/team profiles and pilot | `strengths`, `strengths_pilot` | `test_result_contract.py::test_strengths_*` |
| Trust → data health, audit, analytical checks | `data_health`, `audit_summary`, `analytical_traps` | `test_result_contract.py::test_trust_*`, `::test_completed_audit_*` |
| Manager Act focus and practices | `coach_basis` (Manager) | `test_manager_workbench.py::test_plan_uses_the_same_focus_*` |
| Manager Tools team charts (Q12 by item, by wave, change, forecast) | `q12_items`, `series`, `change`, `forecast` with the selected team | `test_manager_workbench.py` |

## Not yet supported, or not parity-tested

- **Watchlist risk-percentage columns** (`turnover_risk_pct`, `absence_risk_pct`)
  are not returned; only risk bands are.
- **Heatmap department filter**: the page heatmap uses the full watchlist, and so
  does the catalog, but the catalog does not accept a filter for it.
- **Heatmap top-N other than 25 via page link**: the view handoff always requests
  25. A chat request may ask for fewer, never more than 25.
- **Ad-hoc team sorting** (for example "top 10 teams by Q04" or by department
  average) has no named page rule. `series` grouped by team returns reportable
  teams in grouping order, not a ranking, and is never labelled Priority or
  Strategy.
- **Scenarios page**: `scenario` reuses the page simulator, but no test compares a
  page simulation with the catalog result.
- **Outcomes page drivers chart and Engagement page distributions**: available
  only through `findings` and `section` summaries, without row-level parity tests.
- **Predictions → monthly risk** (hidden section) and **Data page row checks**:
  no catalog operation.
- **Report pack default Board deck**: separate from the custom deck. The agent
  cannot edit it.
- **Manager view**: Priority, Needs attention, risk bands and every cross-team or
  company result are deliberately unavailable.
- **Rule detection is keyword-based** (`RULE_REQUESTS`). A rule named in unusual
  wording is not forced. It still has to be retrieved, and the numeric checks
  still apply.
