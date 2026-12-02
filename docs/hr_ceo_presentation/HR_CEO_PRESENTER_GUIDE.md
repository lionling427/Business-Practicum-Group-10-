# HR/CEO presenter guide: Predictions, Teams, Trust, Tools

Use the companion [visual calculation map](HR_CEO_VISUAL_CALCULATION_MAPPING.md) to locate any individual visual ID and its line references. This guide describes the current HR/CEO path on `Sunee` at `0bd56168` plus the uncommitted RBAC layer. HR and CEO/CFO share the same pages and full-upload analysis (`src/hub.py:92-122`; `src/layout.py:27-111`; `app.py:163-208`). The new Manager-only views and login are outside the presentation.

Code references are relative to `gallup-engagement-agent/`. Shorthand `predictions.py`, `change.py`, `teams.py`, `strengths.py`, `outcomes.py`, `data_quality.py` and `report_pack.py` refers to `app_pages/` when naming a page; `prediction.py`, `longitudinal.py`, `insights.py`, `visualization.py`, `strengths.py`, `traps.py` and `audit.py` refers to `src/tools/` when naming a calculation. Full paths are given at first relevant mention and in the visual map.

## Opening explanation for executives

“These pages answer four questions: where engagement appears to be heading, which teams need a closer conversation, whether the evidence survives quality and model checks, and how to turn verified results into a board-ready explanation. Forecasts and risk scores are conditional estimates. Team priorities are defined rules applied to observed survey and HR data. The app does not show that changing a Q12 answer *causes* turnover, absence, performance or savings to change.”

## 1. Predictions & Risk

### A. Page purpose

Show a cautious next-survey Q12 forecast, separate changes in scores from changes in respondent composition, and locate concentrations of modeled voluntary-turnover risk. This is the CEO/HR page, not the newer Manager Predictions view. It stacks three sections (`src/layout.py:60-74`).

### B. Presentation sequence

1. Set the forecast scope to Company; explain next-wave point, range, historical error, then chart (PR-01–06).
2. Select the survey pair; compare matched people with everyone and inspect the Q12 change bars (PR-07–11).
3. Group turnover risk by department; explain the three model/fairness KPIs, 20% dashed reference and details table (PR-12–17). Change the grouping only after explaining the denominator.

### C. Business speaking notes

- **Forecast controls/tiles/chart (PR-01–06):** “The points are mean Q12 scores of respondents with enough answered items. The app tests two simple methods against past waves—straight-line trend and repeating the last score—and uses the one that missed by less. The next point is an estimate; the whisker is an approximate band from past misses. With fewer than four usable waves, there is no forecast.” Caveat: the band is based on very few errors and assumes comparable, evenly spaced surveys (`src/tools/prediction.py:506-550,639-670`).
- **Wave and same-person controls (PR-07):** “This lets us separate an actual within-person move from a change in who responded.” Caveat: the repeat cohort does not represent people who joined, left or skipped one of the chosen waves (`app_pages/change.py:58-85`).
- **Average Q12 and clear changes (PR-08–09):** “The score is the average of individual Q12 indices for the selected comparison; the delta is score points. Each question is tested with a paired test for repeat respondents, or Welch's test for different respondent groups. The count includes only Q12 item changes passing false-discovery control.” Caveat: an item without a clear change is not proven stable (`src/tools/longitudinal.py:202-243`).
- **Everyone vs the same people (PR-10):** “If the lines diverge, workforce composition may affect the apparent trend. The gray line is whoever answered each wave; the red line follows the IDs present in both chosen waves.” Caveat: this display uses a direct page-level mean, with looser item completeness rules than the change KPI (`app_pages/change.py:115-159`).
- **What changed (PR-11):** “Each bar is an item's later mean minus earlier mean; colors mark statistically clear rises, falls or inconclusive moves.” Caveat: score movement is not a verified effect on business outcomes (`src/tools/longitudinal.py:499-527`).
- **Risk group controls and KPIs (PR-12–15):** “The model estimates voluntary-exit probability for eligible respondents. We aggregate those probabilities by department or another group. AUC tells us how often an eventual leaver ranks above a stayer, not the share of correct yes/no decisions. The fairness check compares calibration and AUC across groups.” Caveat: this checks only the selected grouping and is not a demographic fairness audit (`src/tools/prediction.py:434-501`).
- **Risk bars/details (PR-16–17):** “The bar is the share of this group among the scored population's riskiest 20%. A 20% bar is the neutral benchmark; higher means concentration of relative risk. The table provides underlying people, predicted rates, held-out actual rates where available, and fairness flags.” Caveat: 20% is a *rank share*, not a 20% probability; groups under five and incomplete-model rows are excluded (`src/tools/prediction.py:170-173,457-501,704-731`).

### D. Technical explanation

For respondent (i) in wave (t), (Q_{it}=mathrm{mean}(Q01,…,Q12)) after at least nine valid items; for forecast scope (g), (y_t=mathrm{mean}_{i\in g,t}Q_{it}), provided at least five people. At each backtest step (k\ge2), fit a line to waves (1\ldots k) and compare prediction for (k+1) with persistence (y_k). Select the smaller MAE. The displayed approximate 80% band is point forecast ± a Student-t 90th quantile times root-mean-square backtest error (`src/tools/prediction.py:514-550`). This is a short-history extrapolation, not a multivariate forecast with external drivers.

For matched change, (\Delta_j=\overline{Q_{j,after}-Q_{j,before}}) on complete employee pairs; the unmatched version subtracts two respondent means. The code reports rounded before, after and change, tests 12 item p-values under BH FDR .05, and uses an unadjusted .05 test for overall Q12 index (`src/tools/longitudinal.py:202-243`). The page's composition chart instead computes row means of present items directly (`app_pages/change.py:115-159`).

Employee exit risk is L2-penalized logistic regression on Q12 and optional tenure. Lambda 0.1, 1 or 10 is chosen by five-fold AUC. It tests earlier labeled waves against the latest labeled wave where possible; otherwise it cross-validates within one labeled wave. AUC≥.60 and ≥.02 above the available reference is the programmed useful gate. The latest wave is scored, rank top 20% is called High, and group expected exits are rounded sums of mean probability×group size (`src/tools/prediction.py:66-75,82-238,434-501`). Calibration and fairness use a held-out wave when present. The UI's 12-month language relies on the `left_voluntarily_12m` label being genuinely prospective and comparable.

### E. Likely questions and answers

- **“Is this a machine-learning model?”** The turnover group path contains fitted ridge logistic regression; the Q12 forecast chooses between two simple time-series rules. Neither establishes causal intervention effects.
- **“How reliable is the likely range?”** It is a t-multiplied RMS of expanding-window errors, with only (n-2) errors; with four waves it is especially fragile. It does not include survey sampling error or structural breaks (`prediction.py:530-550`).
- **“Why can everyone rise while the same people fall?”** Respondent composition can change. The intersection cohort holds the ID set fixed, whereas the all-response series includes joiners/leavers and changing response (`change.py:115-159`).
- **“Does 20% mean one in five will quit?”** No. It marks the top fifth of *relative predicted risk*. The actual predicted leaving rates are a separate quantity (`prediction.py:170-173,704-731`).
- **“Is the fairness tile a protected-group audit?”** No. It checks the selected workplace grouping for AUC and mean calibration gaps; protected attributes are not modeled here (`prediction.py:442-450,480-500`).
- **“What if the data are too thin?”** Forecast gives an unavailable state below four usable waves; risk hides rankings if core validation is weak, and known data-health blocks stop invalid outcomes (`predictions.py:78-90,192-196`; `prediction_checks.py:71-95`).

## 2. Team Drill-down

### A. Page purpose

Turn company-wide engagement evidence into a team conversation: rank teams needing attention, see item-level deviations, inspect a verified coaching brief, compare team movement between waves, and optionally combine strengths data. HR and CEO/CFO see the same hub; the new Manager role uses a separate presentation (`src/layout.py:76-87`; `src/hub.py:92-122`).

### B. Presentation sequence

1. On **Watchlist and coaching**, explain team and priority counts, any validated risk counts, and the model accuracy caption (TD-01–04).
2. Use the department/attention controls and watchlist; click a team, then contrast its focus item with the heatmap (TD-05–10).
3. Switch to **Teams that moved**, choose waves and show largest rises/falls and All teams (TD-11–13).
4. Switch to **Strengths** only if authentic strengths data are available; distinguish real upload from demo. Show company and team profiles, then the observational coaching-pilot comparison (TD-14–16).

### C. Business speaking notes

- **Team/priority/risk KPIs (TD-01–04):** “A reportable team has at least five model-wave people. The priority flag requires a low focus question and worse observed turnover or absence, then selects the highest combined scores. High risk counts only come from models passing the programmed AUC gate.” Caveat: priority is a decision rule; High is a relative model band (`src/tools/insights.py:396-445`; `src/tools/prediction.py:314-429`).
- **Watchlist filters/table/export (TD-05–07):** “The table orders teams by a transparent urgency score: three points for priority, two for each High risk and one for each Elevated risk. Click a row to see the coaching plan.” Caveat: the CSV exports the *full* watchlist even if the screen is filtered (`src/tools/dashboard.py:219-247`; `app_pages/teams.py:139-206`).
- **Heatmap (TD-08):** “Every cell is a team's average on a Q12 item; color compares it with the company respondent average for that item. The first 25 rows are the most urgent teams.” Caveat: below-company color is descriptive, not a hypothesis test, and is not affected by watchlist filters (`src/tools/visualization.py:432-454,684-720`).
- **Manager coach (TD-09–10):** “The verified brief combines team Q12/item scores, observed outcomes, useful risk bands and a fixed action library. Pressing Write coaching note may rewrite it with an LLM, but the verified brief remains the fallback. Strengths and Gallup resource links tailor examples.” Caveat: an AI-looking note is not proof an API answered; the AI tab and caption identify an accepted generated response (`app_pages/teams.py:225-285`; `src/tools/manager_coach.py:98-182`).
- **Team movement (TD-11–13):** “Each dot pair compares a team's Q12 mean in two selected surveys. The table gives every eligible team; the chart highlights up to eight biggest rises and falls.” Caveat: it compares team *groups*, not necessarily the same people, regardless of the same-people toggle (`src/tools/longitudinal.py:246-266,530-554`).
- **Strengths and pilot (TD-14–16):** “Domain percentages summarize recognized Top 5 themes, not Q12 scores. Team play suggestions come from an item-by-domain library. The pilot compares average before-to-after change in coached teams with other teams.” Caveat: demo themes are random and the pilot is observational, not proof coaching caused a difference (`src/tools/strengths.py:181-302`).

### D. Technical explanation

The scorecard takes model-wave respondents, aggregates Q12 item means per team and keeps unique employee count≥5. For item (j), team gap (g_{tj}=\bar Q_{tj}-\bar Q_{company,j}). Focus is the minimum gap among verified favorable items, falling back to all items. A team is eligible for priority if its focus score is in the bottom quarter of teams for that item *and* its observed turnover or absence exceeds the company respondent mean. The score adds a standardized negative focus gap and positive standardized outcome excess; at most `max(5,round(5%×teams))` eligible teams are flagged (`src/tools/insights.py:396-445`). This differs from the predictive risk model.

For team risk, the target uses **all employees with known outcomes**, not just survey respondents. The smoothed outcome rate is ((Y_t+20r_c)/(n_t+20)). A team is above normal for turnover if smoothed rate exceeds company rate by 3 percentage points; for absence, by 10% relative. Ridge logistic uses team Q12 means, change features, size and department. Earlier labeled waves are preferred for out-of-time AUC testing. Main watchlist gate is AUC≥.60 and ≥.02 over available baseline/chance. A Q12 within-department permutation test determines whether specific survey items may be named as warning signs; changed-team and calibration checks add warnings and may suppress absolute percentages (`src/tools/prediction.py:243-429`; `src/tools/prediction_checks.py:38-60,141-303`).

The movers chart takes `prepare`'s respondent Q12 index, averages within team and wave, requires five respondents in both selected waves, then subtracts means. Strengths domain shares count recognized Top 5 *entries*. Pilot difference is (\overline{\Delta Q}_{coached}-\overline{\Delta Q}_{other}); the interval is the 2.5th/97.5th percentiles of 2,000 bootstrap resamples by team within arms (`src/tools/longitudinal.py:246-266`; `src/tools/strengths.py:216-302`).

### E. Likely questions and answers

- **“Why only five people?”** The implementation suppresses team-level scorecards below `MIN_TEAM_SIZE=5` (`insights.py:57,415-416`). It is an operational confidentiality floor, not a proof of anonymity in all circumstances.
- **“Why did these teams get priority?”** Low focus item relative to other teams plus worse observed turnover/absence, followed by standardized score ranking. It is not a black-box prediction (`insights.py:419-445`).
- **“Can the same-people toggle change the movers?”** No. It affects the `item_change` object but `team_change` uses team-wave aggregates without that argument (`change.py:78-90,186`; `longitudinal.py:246-266`).
- **“Are coach actions AI recommendations?”** The verified brief uses a fixed item→action library; AI optionally rewrites the prose and falls back on error or unsupported numbers (`insights.py:583-652`; `manager_coach.py:98-182`).
- **“Is strengths coaching effective?”** The display measures an observational difference in two-wave team changes with a bootstrap range. Selection into coaching and other trends can explain it (`strengths.py:263-302`).
- **“What happens when no outcome is observed?”** Team Q12 views may still work, but priority/risk and verified outcome links may be unavailable (`teams.py:100-121`; `insights.py:396-445`).

## 3. Trust

### A. Page purpose

Show what was uploaded, which checks actually ran, whether outcome models pass numerical and stability checks, and which comparisons need caveats. The four views are Data quality, Statistical audit, Analytical checks and Prediction tests (`src/layout.py:89-99`).

### B. Presentation sequence

1. Start with Data quality raw counts, check summary, coverage and recognized columns (TR-01–07). Show one failing or warning check if available.
2. Run Statistical audit before the presentation if possible; explain its verdict and five areas, then open relevant check details (TR-08–14).
3. Show Analytical traps, sorting chart and one distribution (TR-15–17).
4. Finish with Prediction tests for turnover/absence, emphasizing validation method and calibration state (TR-17).

### C. Business speaking notes

- **Data quality (TR-01–07):** “This is an inventory and a collection of executable rules: row counts, ID integrity, score range, response patterns, sample sizes, reliability screens, label timing and coverage. Fatal problems block analysis; a warning calls for a caveat or an applied adjustment.” Caveat: the tile called Survey responses is total uploaded rows; if nonrespondents are included, it is not the count of answers (`src/tools/data_health.py:62-73`; `src/tools/health_check.py:92-544`).
- **Statistical audit (TR-08–14):** “The audit recomputes effects, checks stability across waves/departments, checks fit and modeled money ranges, then records versions and data fingerprints. Red means do not share, orange means share with caveats.” Caveat: a pass means these programmed checks passed, not that all assumptions or causal claims were established (`src/tools/audit.py:124-556`).
- **Analytical traps (TR-15):** “Naive links may differ from within-department or within-team comparisons; response differences may make survey answers unrepresentative. The screen reports reversals and big shrinkages rather than hiding them.” Caveat: team as a manager proxy cannot attribute an effect to a person (`src/tools/traps.py:97-326`).
- **Sorting (TR-16–17):** “The bar asks whether a higher Q12 item tends to distinguish better from worse outcome groups; stacked bars show how item answers distribute within each group.” Caveat: it is descriptive, without model controls; it is separate from risk-model AUC validation (`src/tools/visualization.py:159-242,1050-1117`).
- **Prediction tests (TR-17):** “These are the watchlist's turnover/absence team models, tested against held-out waves where possible. The Q12 shuffle asks whether survey answers add signal beyond department and size; calibration decides whether absolute percentages are shown.” Caveat: some gates only add caution rather than preventing band display (`src/tools/prediction.py:314-429,555-592`; `src/tools/prediction_checks.py:141-303`).

### D. Technical explanation

The data-health checker performs executable tests including duplicate employee-wave, Q12 range, negative absence/tenure, response patterns, group size, response-rate gaps, standardized mean differences, Cronbach alpha and item bias screens, timing of business outcomes, and survey-composition drift (`src/tools/health_check.py:92-544`). The application enforces global/outcome blocking and preregistered extra model controls in its upload/analysis pipeline (`app.py:175-208`; `src/ui.py:100-114`; `src/tools/health_check.py:617-628`). A displayed “adjustment” line should be checked against actual code, because some translated actions are advice or downstream suppression rather than a transformation of every analysis.

The statistical audit has 11 runner checks plus reproducibility checks: statsmodels coefficient/SE agreement; recomputation; BH FDR; replication; leave-one-department-out; VIF; approximate minimum detectable effect; absence overdispersion; in-sample outcome-regression turnover calibration; factor-value interval scenarios; replacement-cost sensitivity. `run_audit` aggregates statuses into fail/warn/pass (`src/tools/audit.py:124-556`). The 10-decile turnover fit check there is *in-sample*, unlike the team-risk held-out check. Audit money ranges substitute CI endpoints for turnover/absence effects while holding performance value at point estimate, so they are not a complete joint uncertainty distribution (`audit.py:358-451`).

Traps are comparative diagnostics. For department, fit models with and without department control; for team/manager, compare pooled linear associations with team-demeaned associations; nonresponse compares answered vs unanswered and reweights respondents by inverse response propensity within observed cells. An originally p<.05 link flags if adjusted coefficient reverses significantly or shrinks ≥50% (`src/tools/traps.py:45-95,97-326`). Sorting power is a rank AUC of a Q12 item for top/bottom outcome groups; its thresholds .70/.60/.45 are program rules, not external validity claims (`src/tools/visualization.py:101-109,159-242`).

### E. Likely questions and answers

- **“Does green Data health mean predictions are accurate?”** No. It evaluates input checks. Predictions have separate held-out/CV AUC, calibration and other tests (`health_check.py:92-544`; `prediction.py:191-238`).
- **“Is the statistical audit independent?”** It refits fixed outcome models with statsmodels and redoes several checks, but runs on the same supplied data and coded model specification. It is a numerical cross-check, not external replication (`audit.py:124-216`).
- **“Are the money ranges confidence intervals for realized profit?”** No. They are modeled value scenarios using effect bounds and cost assumptions; the code keeps the performance term at its point estimate (`audit.py:384-420`).
- **“Is privacy enforced?”** Small team and group displays are suppressed, but HR/CEO can open raw first-20-row preview and employee-level values can be present there. Claims of no individual scores must be qualified for this view (`data_quality.py:224-229`).
- **“Why may a check be skipped?”** Required waves, outcomes, groups or a statistics package may be absent. “Not checked” is not a pass (`audit.py:124-131,201-216,221-238`).
- **“What is the sorting AUC?”** A rank-separation score for the selected outcome extremes. It is not the fitted risk model's out-of-time AUC (`visualization.py:101-109,219-242`).

## 4. Tools

### A. Page purpose

Let an HR/executive user ask a plain-language question about already calculated results, or export a deterministic board report. Tools contains **Ask AI** and **Board deck** only (`src/layout.py:101-109`).

### B. Presentation sequence

1. Open Ask AI, show example prompts and explain the upload/development-data caption; submit one question and open **Based on** (TL-01–02).
2. Explain the generated-mode caption versus a provider/verification failure. Do not claim an LLM calculated statistics.
3. Open Board deck; set organization, color and slide sections; preview and download the PDF (TL-03–05).

### C. Business speaking notes

- **Ask AI (TL-01–02):** “The app calculates the facts first. The assistant selects verified sections relevant to the question, asks Azure to explain them, checks numerical and high-risk claims, and shows an evidence expander. If verification or the provider fails, it withholds the answer.” Caveat: language screening cannot prove all qualitative statements; only a verified mode caption indicates accepted generated wording (`app_pages/agent.py:93-106,182-270`; `src/tools/agent_context.py:527-609`).
- **Board deck (TL-03–05):** “The report draws from the same fixed analysis used by the dashboard. These controls choose branding and which sections to include; the preview and PDF have the same content.” Caveat: it is not an AI-generated deck, and money values depend on user cost assumptions (`app_pages/report_pack.py:39-90`; `src/tools/report_pack.py:64-123`).

### D. Technical explanation

Both example pills and typed questions converge on `generate_verified_reply`, which calls `ask_agent`. `route_sections` chooses context identifiers; `fact_sheet`/`focus_context` pull application outputs and restrict named wave comparisons. Azure uses a 30-second per-request timeout; SDK retries are disabled, application retries are bounded at three for eligible provider failures/empty replies. A verification failure allows at most one corrective generation (itself subject to provider retries); second failure withholds the text. `check_numbers` compares answer numbers to evidence with selected rounding/percentage equivalence; `check_high_risk_claims` uses regex screens for causal/guaranteed/profit/individual/source language (`src/agent.py:724-754,999-1143`; `src/tools/agent_context.py:68-100,431-609`). The LLM is an explanatory layer; all dashboard statistics come from normal application functions.

The board deck calls `build_ceo_brief`, `build_action_story`, `factor_value` and traps, optionally adding audit verdict and change analysis. It always has title and About slides, conditionally adds selected available sections, then renders PDF. A `to_pptx` function exists but the current UI exposes only PDF (`src/tools/report_pack.py:64-123,163-266,348-359`; `app_pages/report_pack.py:85-90`).

### E. Likely questions and answers

- **“Is Ask AI necessary for any chart?”** No. Its prose consumes computed facts; the four pages' calculations run without Azure (`agent.py:93-106`; `src/tools/agent_context.py:431-475`).
- **“Does a suggested prompt have a prepared answer?”** No. It queues a question into the same generation route as typed input (`agent.py:123-126,218-240`).
- **“Can I use it without credentials?”** The Azure client requires `GW_AZURE_OPENAI_KEY`; missing/provider failure shows a nontechnical unavailable message, not a generated answer (`src/agent.py:724-754`; `agent.py:254-262`).
- **“Does the Based on expander prove every word?”** No. It shows supplied evidence sections and screens some unsupported numbers/phrases; qualitative checks are bounded (`agent_context.py:527-609`).
- **“Is the board deck PowerPoint?”** The UI offers a PDF. PowerPoint conversion exists internally but is not a current button (`app_pages/report_pack.py:85-90`; `src/tools/report_pack.py:163-266,348-359`).
- **“Can users send or download sensitive data?”** HR/CEO can see raw preview on Trust and export the full team watchlist and PDF. Organizational policy for those outputs is outside the code path audited here (`data_quality.py:224-229`; `teams.py:200-206`).

## Closing statement

“Our strongest claims are descriptive associations and model-conditional risk rankings. We can show exactly which dataset slice and formula produced each result, and we disclose when models lack enough history or fail tests. The next business step is to use the results to guide conversations and then evaluate any intervention with an appropriate prospective design.”
