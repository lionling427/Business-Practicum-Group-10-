# CHANGES v4: Oct 17 agent + v3 merge + multi-year data + prediction fixes

Base: Selvi's Oct 17 version (`gallup-engagement-agent/`). **All of her content is kept**
(model_spec, traps, financials ranking, Gallup resources, prompt rules 42–44, check_upload,
HealthCheckBlocked, every page). v4 adds three things on top:

1. The v3 fixes her version did not have yet (1, 2, 4, 5, 6; fix 3 and 7 were already in).
2. Multi-year synthetic data (5 waves) and the matching health check and validator.
3. The five fixes from *Prediction Review: Issues and Fixes*, in both the team model
   (`prediction.py`) and the monthly model (`survival.py`).

## 1. Files to copy into the GitHub repo

### Agent app (`gallup-engagement-agent/`)

| File | Status | What changed |
|---|---|---|
| `src/agent.py` | modified | v3 fix 1: `health_gate()` (all blocked → refuse; asked outcome blocked → refuse and list what is allowed; no outcome named → answer from allowed outcomes with an exclusion note). `outcome_is_allowed(analysis, None)` is no longer always True. `HealthCheckBlocked` from the pipeline becomes a polite refusal with no language-model call. v3 fix 6: `call_with_retry()` (429, 408/409/5xx, timeouts, empty answers; 3 retries, 2/4/8 s or Retry-After). `add_patterns_and_exclusions()`. The dev dashboard's health check now runs on the whole dev file. Prompt rules 45 (exclusions), 46 (threshold/subgroup patterns), 47 (predictions are warning signs; survey-response warning; hidden percentages; blocked predictions). |
| `src/tools/analytics.py` | modified | v3 fix 2: blocked outcomes are never fitted (`run_standard_models(..., outcomes)`), `collect_model_results` loops over fitted models, robustness diagnostics only for fitted outcomes, an analysis with every outcome blocked raises `HealthCheckBlocked`. New keys `status` (OK/PARTIAL), `allowed_outcomes`, `blocked_outcomes`, `special_findings`. v3 fixes 4–5: `threshold_diagnostics()` reads the pre-registered `q01_low` term from her absence spec (X4); `subgroup_diagnostics()` (12 item × new-hire terms, FDR) (X5); patterns attached to payloads as `related_patterns`. `analyze_dataframe` runs the health check before dropping non-respondents. |
| `src/tools/health_check.py` | modified | One file for the app and the data tools (checker 3.1). Her `check_upload` / `model_controls` API kept; v3 names added (`run_checks`, `check_dataframe`, `check_folder`, `write_report`). Multi-year checks (only with 3+ waves or `manager_id`): `OUT_PENDING`, `SV_STAYER_SHARE_wA_wB`, `NR_LEAVERS_BY_WAVE`, `RS_TEAM_JUMP`, `MG_MANAGER_CHANGE`. On every 2-wave dataset the 45 checks give the same results as before. |
| `src/tools/prediction_checks.py` | **new** | Shared prediction checks: within-department permutation test, change gate, binned calibration, health gate (`PredictionBlocked`), smoothing, survey-response (X7) warning. |
| `src/tools/prediction.py` | modified | Team risk: target = smoothed rate (k = 20) from **all** employees, 3+ points above the company rate; change features (item and index deltas, new manager); model B (department + size) and a 200-shuffle permutation test; Q12 "warning signs" listed only if the test passes; change gate; calibration (percentages hidden when off or pending); health gate; X7 warning; result cache. Employee model: health gate, calibration, X7 warning. Wording "Warning signs", not "Pushing risk up". All old keys kept. |
| `src/tools/survival.py` | modified | Monthly model: health gate, smoothed team-rate baseline, engagement attribution (100 shuffles), change gate on people whose engagement moved 0.5+ or got a new manager, binned calibration (old `calibration` ratio kept). |
| `src/tools/agent_context.py` | modified | Predictions use the health report; `team_risk_model_checks` (test result, Q12 signal, change gate, calibration, what "above normal" means, X7 warning); expected leavers hidden when not calibrated; blocked data → no predictions. |
| `src/tools/dashboard.py` | modified | Risk % only when calibrated. |
| `src/tools/insights.py` | modified | Risk outlook gives bands only when not calibrated; "warning sign" wording. |
| `src/tools/action_story.py` | modified | Passes the health report; "warning signs, not proven causes"; X7 warning. |
| `app_pages/teams.py` | modified | Passes the health report; shows the survey-response warning. |
| `app_pages/predictions.py` | modified | Passes the health report (group risk, and monthly risk for uploads); hides expected leavers / chances when not calibrated; shows calibration and X7 notes. |
| `app_pages/recommendations.py` | modified | Passes the health report to team risk. |
| `tests/test_v3_fixes.py` | **new** | 17 tests for v3 fixes 1–6, adapted to her API (`HealthCheckBlocked`). |
| `tests/test_prediction_checks.py` | **new** | 15 tests for the five prediction fixes. |

Nothing to delete or rename in the app.

### Data tools and data (`synthetic_data_v2/`)

| File | Status | What changed |
|---|---|---|
| `gallup_v2_code/generate_synthetic_data.py` | modified | v3.0: `--waves`, `--hide-last-outcome`, variants `long_main`, `long_null`, `long_purenull`, `long_seed`. 2-wave output byte-identical. |
| `gallup_v2_code/validate_synthetic_data.py` | modified | Multi-year checks. |
| `gallup_v2_code/health_check.py` | modified | Same file as the app's. |
| `gallup_v2_code/stats_tools.py` | modified | Same file as the app's (adds `extra_categorical`). |
| `gallup_v2_code/README.md` | modified | v4 commands and change table. |
| `gallup_v2_testsets/README.md` | modified | Four new rows and expected app results. |
| `gallup_v2_testsets/long_main/`, `long_null/`, `long_purenull/`, `long_seed2/` | **new** | 50,000 employees × 5 waves each (~46 MB each). |

The old data files were **not** regenerated (they would be identical). Their health reports
still say checker 3.0; the results are the same as 3.1.

## 2. Results

| Check | Result |
|---|---|
| App test suite (stand-ins for streamlit/openai) | 290 run (3 skipped): 284 pass; the 3 failures also fail on Selvi's original (`test_browser_e2e` needs a real browser + streamlit; `test_time_series::test_vanishing_people…` pandas version; `test_recommendations::test_team_plan_is_plain_language[-1]` known) |
| Dirty A/B/C, 5 questions each | 15 of 15 refused, 0 language-model calls |
| 2M analysis | T1–T5 ROBUST (Q04 0.62, Q05 0.81, Q12 0.78, Q05 absence 0.86, Q01 perf 0.13); X4 RR 1.83; X5 new hires OR 0.50 vs 0.71 (same as v3) |
| Validator, 2-wave sets | 5K 36/36, null 19/19, weak 36/36, seed2 36/36, dirty 10/10, 10/10, 5/5 |
| Validator, multi-year sets | long_main 52/52, long_seed2 52/52, long_null 35/35, long_purenull 35/35 |
| Team turnover model, long_main | passed; Q12 permutation p = 0.005; change gate passed; calibrated; graded on hidden wave 5: AUC 0.93 against true team risk |
| long_purenull (nothing in the survey predicts turnover) | model did not pass; Q12 permutation p = 0.33 → no warning signs listed |
| long_null (X7 on) | Q12 passes the permutation test because of nonresponse; the survey-response warning is shown, as planned |

## 3. Things to know

- **Speed.** The permutation test refits the team model up to 200 times (40 on very large
  files). 5K: about 2 s per outcome. 50K × 5 waves: about 13 s. 2M: about 70 s per outcome the
  first time; results are cached afterwards.
- **FDR with a blocked outcome** now runs over the 24 tests of the allowed outcomes (blocked
  outcomes are not fitted), as in v3.
- Her app already removed blocked outcome columns from every page (`app.py`); the new gates in
  `team_risk`, `employee_risk_by_group` and `monthly_risk` are a second safety layer.
- **Before merging, run on a laptop:** `python -m pytest -v` and a browser smoke test
  (no upload, clean upload, dirty upload, and one long_* set merged into one CSV).
- No `.env` was opened, copied or changed.

---

## 4. Subsequent EngagAI changes on `Sunee` (Nov 30-Dec 1, 2026)

This section records three later commits. The v4 integration, results, and caveats above are a historical record; their test counts do **not** validate these later changes. Paths in the tables below are relative to `gallup-engagement-agent/` unless otherwise noted. The descriptions come from the committed diffs, not from a complete log of intermediate edits or live API calls.

### 4.1 `a922c5f` - Add EngagAI analyst and shared result work (Nov 30)

This broad commit introduced prototype authentication and role-scoped Manager pages, corrected Priority eligibility, added an authorized analytical result contract and catalog, and connected pages and Ask AI to those results. It also added session-bound conversation, selected-team/view handoffs, chart and deck artifacts, presentation documents, and focused tests.

#### Application entry, roles, and navigation

| File | Status | What changed |
|---|---|---|
| `app.py` | modified | Added login before upload/navigation, sign-out state clearing, ManagerID authorization after upload, authorized dataframe creation before analysis, Manager team scope selection, and upload/scope state invalidation. Manager uploads without an associated ManagerID stop safely. |
| `src/auth.py` | **new** | Added separate `CEO_CFO`, `HR`, and `MANAGER` roles; five prototype accounts; latest-wave ManagerID-to-team resolution; and an authorized dataframe covering the Manager's currently assigned team(s). Credentials in this file are demo-only. |
| `src/hub.py` | modified | Added role-aware page construction and a Manager page renderer. Preserved the Tools Ask AI tab when arriving through a team handoff. |
| `src/layout.py` | modified | Added Manager navigation: Overview, Act, Predictions & Risk, Trust, and Tools. The full-access navigation remains for CEO/CFO and HR. |
| `src/manager_views.py` | **new** | Added initial aggregate-only Manager Overview, Act, Predictions & Risk, Trust, and resources-only Tools pages; five-respondent team/wave reporting gate; and Manager Coach with verified-brief fallback. Manager chat and deck export were explicitly unavailable. |
| `assets/engagai_logo_login.svg` | **new** | Added the horizontal logo used on the signed-out form. |

#### Ask AI, shared results, and artifacts

| File | Status | What changed |
|---|---|---|
| `app_pages/agent.py` | modified | Added general/team/view conversation selection, context banners and leave controls, current-evidence rebuilding, source display, result revalidation, chart/table/finding display, and a custom Board deck interface. Accepted AI output is identified separately from verified fallback content. |
| `src/agent.py` | modified | Replaced a rigid report-shaped answer instruction with a concise conversational style for simple questions and follow-ups; retained evidence and claim constraints. |
| `src/tools/agent_context.py` | modified | Distinguished unavailable Priority evidence from an assessed result; strengthened number/claim/source verification and sanitized issue codes for rejected answers. |
| `src/tools/agent_dialogue.py` | **new** | Added session conversation threads bound to account, role, upload, scope, team, waves, reportability and assumptions; bounded recent accepted context; pending offers, goals and retry state; and superseded-thread handling. Rejected model text is not retained as accepted evidence. |
| `src/tools/analyst_catalog.py` | **new** | Added authorized operations for retrieving existing overview, Q12, team, financial, scenario, prediction, change, strengths, audit and methodology results. Results carry rule, availability, wave/scope, ranking and provenance metadata. This layer calls existing analytical functions rather than defining a second calculation engine. |
| `src/tools/result_contract.py` | **new** | Added versioned rule definitions, result bindings and IDs, availability/verdict handling, and current-context checks for stored results. |
| `src/tools/analyst_runtime.py` | **new** | Added bounded model tool execution for result retrieval, findings, tables, charts and deck editing; checks for unsupported verdicts, plans and team references; and a verified fallback. |
| `src/tools/analyst_artifacts.py` | **new** | Added session workspaces for result-backed findings/tables/charts, presentation revisions, pinned deck slides, chart rendering, preview, PDF export and explicit refresh from current results. |
| `src/tools/team_evidence.py` | **new** | Added deterministic selected-team Priority and Needs attention explanation with separate waves, reportability and unavailable-evidence handling. |
| `src/tools/team_followups.py` | **new** | Added HR team handoff, fresh authorized team-record building, bounded follow-up questions, team claim checks, Q12/flag responses and a Coach-based draft/fallback. |
| `src/tools/view_handoff.py` | **new** | Added identifier-only view handoff and validation against the active upload/wave; handoff identifiers do not grant access or carry result values. |

#### Page and analytical integration

| File | Status | What changed |
|---|---|---|
| `app_pages/action_story.py` | modified | Obtained factor results through the shared catalog and distinguished an assessable zero-match result from unavailable Strategy evidence. |
| `app_pages/audit.py` | modified | Read audit verdict and summary through the shared catalog. |
| `app_pages/change.py` | modified | Used executed change results for charts and team movers, including suppression state. |
| `app_pages/data_quality.py` | modified | Used a shared data-health result for its summary. |
| `app_pages/financials.py` | modified | Read cost receipts, department costs and scenario outputs through current-assumption result records; distinguished partial availability from unavailable estimates. |
| `app_pages/outcomes.py` | modified | Read the outcome trap-check states through a result record. |
| `app_pages/overview.py` | modified | Used shared overview tile and scorecard results; bound the executive readout to their current values and respected scorecard suppression. |
| `app_pages/predictions.py` | modified | Used shared group-risk and forecast results and their availability metadata. |
| `app_pages/recommendations.py` | modified | Used shared lever results before building team plans. |
| `app_pages/report_pack.py` | modified | Bound the Board/report pack to a current financial result and blocked stale financial content pending rebuild. |
| `app_pages/scenarios.py` | modified | Used scenario result records and a wave/assumption comparison binding. |
| `app_pages/strengths.py` | modified | Bound strengths and pilot outputs to current results; labeled demo strengths as illustration rather than team evidence. |
| `app_pages/teams.py` | modified | Added the HR-only selected-team evidence panel and team Ask AI link; added a heatmap Ask AI link for CEO/CFO and HR. Used shared Priority result state and a distinct heatmap projection/ranking description. |
| `src/tools/action_story.py` | modified | Added assessability metadata for Strategy's start-team evidence so missing outcomes are not described as zero qualifying teams. |
| `src/tools/dashboard.py` | modified | Added `heatmap_projection` and refined watchlist ordering/metadata for the displayed heatmap. |
| `src/tools/financial.py` | modified | Required observed numeric turnover/absence values before calculating the corresponding current cost; column presence alone no longer sufficed. |
| `src/tools/insights.py` | modified | Corrected `team_scorecard` Priority selection: only rows meeting the rule with finite priority scores enter the capped ranking. Zero/fewer-than-cap qualifiers remain zero/fewer flags. |
| `src/tools/recommendations.py` | modified | Applied reportability checks to team performance/item inputs and gap chart data; handled empty plan results. |
| `src/tools/report_pack.py` | modified | Allowed the report pack to consume the same financial result ID/rows used by the application. |
| `src/tools/visualization.py` | modified | Described heatmap order separately from Priority eligibility and stated how many displayed teams satisfy the separate Priority rule. |

#### Documentation, data and tests included in this commit

| File | Status | What changed |
|---|---|---|
| `docs/hr_ceo_presentation/HR_CEO_PRESENTATION_RISKS.md` | **new** | Added presenter-facing risks and caveats. |
| `docs/hr_ceo_presentation/HR_CEO_PRESENTER_GUIDE.md` | **new** | Added a guide for presenting HR/CEO views. |
| `docs/hr_ceo_presentation/HR_CEO_VISUAL_CALCULATION_MAPPING.md` | **new** | Mapped presentation visuals to calculations. |
| `synthetic_data_v2/strengths_format.csv` | **new** | Added a strengths-input format example. |
| `tests/test_agent_context.py` | modified | Updated Ask AI context/verification coverage. |
| `tests/test_agent_dialogue.py` | **new** | Added conversation binding, context, clarification, offer and retry tests. |
| `tests/test_analyst_workbench.py` | **new** | Added result retrieval, artifact, chart, deck and stale-result tests. |
| `tests/test_app_pages.py` | modified | Updated page integration checks. |
| `tests/test_auth.py` | **new** | Added account, authorization, scope and session-state checks. |
| `tests/test_health_enforcement.py` | modified | Updated health-gate regression coverage. |
| `tests/test_insights.py` | modified | Added Priority eligibility/cap regression coverage. |
| `tests/test_manager_views.py` | **new** | Added initial Manager role/page checks. |
| `tests/test_recommendations.py` | modified | Updated reportability/plan checks. |
| `tests/test_report_pack.py` | modified | Updated report-pack result binding checks. |
| `tests/test_result_contract.py` | **new** | Added typed result, availability, wave, assumption and ranking-basis checks. |
| `tests/test_result_page_render.py` | **new** | Added focused result-to-page rendering checks. |
| `tests/test_scenario.py` | modified | Updated scenario/result binding checks. |
| `tests/test_strategy_binding.py` | modified | Updated Strategy binding checks. |
| `tests/test_team_evidence.py` | **new** | Added selected-team Priority, risk-only, missing evidence and suppression cases. |
| `tests/test_team_followups.py` | **new** | Added team handoff, grounded reply, plan and fallback tests. |
| `tests/test_view_handoff.py` | **new** | Added heatmap view handoff and stale-context tests. |

### 4.2 `0d9d878` - Improve Manager Overview charts and scorecard (Dec 1)

| File | Status | What changed |
|---|---|---|
| `src/manager_views.py` | modified | Replaced Overview's Q12-question chart with an engaged-employees metric; placed gauge, survey trend and metric in equal-height cards. Added a 0-5 Q12 y-axis and light horizontal grid to the Manager survey trend. Added latest-wave reportable Q12 item averages and an Act horizontal bar chart: default three poorest, Filter with Default/Select all/individual items, Sort poorest/best, corresponding red/green palettes, and scores inside bars. Added Generate Manager Coaching Note with expand/collapse. Added a contextual Predictions Interpretation of Everyone versus Same people and a separate table for other wave pairs, including matched-person rose/fell/unchanged counts. |
| `src/tools/longitudinal.py` | modified | Allowed the existing change chart to display the label `Statistically uncertain` for the no-clear-change category; the statistical calculation was not replaced. |
| `tests/test_manager_views.py` | modified | Added checks for the Manager Q12 chart/filter, interpretation and wave table behavior. |

### 4.3 `c6bf01a` - Refine manager views and engagement guidance (Dec 1)

#### Manager behavior and shared brief

| File | Status | What changed |
|---|---|---|
| `src/manager_views.py` | modified | Grouped the three Manager Overview visuals in one bordered area; tightened the introduction, added prior-wave respondent overlap and an Overview Focus pointer to Act/Predictions. Made the Manager-specific coaching focus the lowest reportable Q12 item in the team's latest survey. Split Act into bordered Where to start, What changed, coaching-note and chart sections. Added largest observed decline with its existing statistical-check status. Moved Filter/Sort controls inward, improved Coach fallback labeling, and rendered the Manager destination as `Predictions`. |
| `src/tools/insights.py` | modified | Updated `brief_markdown` so the Manager-specific verified brief describes latest-wave scores and the lowest-item discussion focus without mislabeling the selected scope as the whole company; retained distinct wording for other briefs. |
| `src/tools/manager_coach.py` | modified | Instructed the model not to name an external provider and fell back to the verified brief if its output did. |
| `src/layout.py` | modified | Renamed the Manager navigation item from `Predictions & Risk` to `Predictions`. |

#### User-facing wording and resources

| File | Status | What changed |
|---|---|---|
| `app.py` | modified | Removed the named external provider from sidebar/help descriptions. |
| `app_pages/engagement.py` | modified | Reworded the engagement-classification caveat without naming an external provider. |
| `app_pages/overview.py` | modified | Reworded the benchmark comparison caveat. |
| `app_pages/recommendations.py` | modified | Renamed the action-plan CSV download and action-planning resource labels to generic wording. |
| `app_pages/strengths.py` | modified | Reworded strengths-input guidance and ownership/disclaimer text. |
| `config/gallup_resources.json` | modified | Reworded resource titles/descriptions and reformatted Q12 link entries; the external reference URLs remained. |
| `src/agent.py` | modified | Updated Ask AI instructions to use only supplied external-resource links without naming the provider. |
| `src/tools/action_tools.py` | modified | Reworded external-resource and planning-platform labels and disclaimer. |
| `src/tools/agent_context.py` | modified | Added a named-provider claim check and corrective instruction; reworded action-plan references. |
| `src/tools/analyst_catalog.py` | modified | Reworded the Manager Coach basis caveat. |
| `src/tools/report_pack.py` | modified | Reworded the exported report disclaimer. |
| `src/tools/team_followups.py` | modified | Reworded selected-team action provenance and the planning prompt to avoid naming an external provider. |
| `src/ui.py` | modified | Reworded the Q12 glossary definition. |

#### Tests updated

| File | Status | What changed |
|---|---|---|
| `tests/test_action_tools.py` | modified | Updated external-resource wording assertions. |
| `tests/test_app_pages.py` | modified | Updated page-copy assertions. |
| `tests/test_auth.py` | modified | Updated Manager navigation/role expectations. |
| `tests/test_genai_reliability.py` | modified | Added or updated named-provider rejection coverage. |
| `tests/test_manager_coach.py` | modified | Added or updated Coach fallback/provider-name coverage. |
| `tests/test_manager_views.py` | modified | Added Manager Overview/Act/Predictions refinements and focus checks. |

### 4.4 Validation boundary and remaining work

The tables above are a **committed change log**, not a claim that every new feature passed a live browser session or a GW Azure OpenAI request. The commits include focused test code, but Git history alone does not establish the tests' exit status. The v4 test numbers in section 2 above precede these commits and must not be reused as their validation results.

At the end of `c6bf01a`, CEO/CFO and HR share general Ask AI and the heatmap handoff, while the selected-team evidence panel and team-bound Ask AI handoff remain HR-only. Manager Tools remains a resources page without Ask AI or a custom deck. See `HANDOVER_REMAINING_WORK.md` for proposed next work; that handover file is currently local and untracked, so it is not part of these commits or automatically available to someone who pulls the branch.
