"""Display facts for one selected HR Team drill-down row."""

import numpy as np
import pandas as pd

from src.tools.insights import MIN_TEAM_SIZE, OUTCOME_INFO, _fmt_outcome
from src.tools.longitudinal import prepare
from src.tools.waves import latest_wave, model_wave, wave_label


def _finite(value):
    """Whether a comparison value can safely be shown as a number."""
    number = pd.to_numeric(value, errors="coerce")
    return pd.notna(number) and bool(np.isfinite(number))


def selected_team_evidence(df, scorecard, watch_row, risk_results):
    """Explain the existing Priority and Needs attention flags without reranking."""
    team_id = watch_row["team_id"]
    matches = scorecard.loc[scorecard["team_id"].eq(team_id)]
    if matches.empty or int(matches.iloc[0]["employees"]) < MIN_TEAM_SIZE:
        return {"reportable": False,
                "message": f"Team details require at least {MIN_TEAM_SIZE} respondents in the reporting survey."}

    team = matches.iloc[0]
    priority = bool(watch_row["priority"])
    qualifies = bool(team["meets_priority_rules"])
    priority_wave = wave_label(model_wave(df))
    risk_wave = wave_label(latest_wave(df))
    if priority != bool(team["priority"]) or (priority and not qualifies):
        return {"reportable": True, "consistent": False,
                "message": "The displayed Priority flag cannot be verified against its rule. Do not use it to prioritize this team."}

    focus = team["focus_item"]
    outcomes = []
    unavailable = []
    focus_values = (team.get(focus), team.get("company_focus_score"),
                    team.get("focus_quartile_cutoff"))
    focus_available = all(_finite(value) for value in focus_values)
    if focus_available:
        focus_line = (f"Focus: {team['focus_label']} ({focus}) — team {team[focus]:.2f}, "
                      f"company {team['company_focus_score']:.2f}; lower-quarter cutoff "
                      f"{team['focus_quartile_cutoff']:.2f}. "
                      f"{'Meets' if team['low_on_focus'] else 'Does not meet'} the focus condition.")
    else:
        focus_line = "Focus comparison unavailable."
        unavailable.append("focus comparison")
    available_outcomes = []
    for outcome in ("turnover", "absence"):
        label = OUTCOME_INFO[outcome]["label"]
        value = team.get(outcome)
        baseline = team.get(f"company_{outcome}")
        if _finite(value) and _finite(baseline):
            available_outcomes.append(outcome)
            comparison = "worse than" if team[f"worse_{outcome}"] else "not worse than"
            outcomes.append(f"{label}: team {_fmt_outcome(outcome, value)} vs company "
                            f"{_fmt_outcome(outcome, baseline)} ({comparison} company).")
        else:
            unavailable.append(f"{label.lower()} comparison")

    outcome_met = any(bool(team[f"worse_{outcome}"]) for outcome in available_outcomes)
    rule_assessable = focus_available and (
        len(available_outcomes) == 2 or (qualifies and outcome_met))

    if not rule_assessable:
        priority_text = "Priority: The rule cannot be assessed from the available evidence."
    elif priority:
        priority_text = "Priority: Yes. Both conditions are met, and this team was selected within the existing cap."
    elif qualifies and pd.notna(team["priority_score"]) and np.isfinite(team["priority_score"]):
        priority_text = "Priority: No. Both conditions are met, but this team is outside the selection cap."
    elif qualifies:
        priority_text = "Priority: No. Both conditions are met, but the Priority score is unavailable."
        unavailable.append("Priority score")
    else:
        priority_text = "Priority: No. The team does not meet both required conditions."

    # Risk bands describe the latest survey, which can differ from the wave
    # used for the observed-outcome Priority flag. Match the risk model's own
    # five-respondent team/wave cell before explaining a band.
    prepared = prepare(df)
    if "team_id" in prepared and not prepared.empty:
        cell = prepared.loc[prepared["team_id"].eq(team_id)]
        if "wave" in cell and latest_wave(df) is not None:
            cell = cell.loc[cell["wave"].eq(latest_wave(df))]
        risk_reportable = len(cell) >= MIN_TEAM_SIZE
    else:
        risk_reportable = False

    risk_flags = []
    usable_model = False
    for outcome in ("turnover", "absence"):
        result = (risk_results or {}).get(outcome)
        band = watch_row.get(f"{outcome}_risk")
        if result is not None and result.get("status") == "useful":
            usable_model = True
            if not risk_reportable:
                unavailable.append(f"{outcome} risk for {risk_wave} (reporting minimum)")
            elif band in ("High", "Elevated"):
                risk_flags.append(f"{band.lower()} {outcome} risk")
            elif band != "Typical":
                unavailable.append(f"{outcome} risk band for {risk_wave}")
        else:
            unavailable.append(f"{outcome} risk model")

    attention = bool(watch_row["needs_attention"])
    if attention != (priority or bool(risk_flags)):
        return {"reportable": True, "consistent": False,
                "message": "The displayed Needs attention status cannot be verified against reportable signals."}
    if risk_flags:
        risk_text = ("Needs attention: Yes. Separately, a model that passed its checks marks "
                     + " and ".join(risk_flags) + f" for {risk_wave}.")
    elif priority:
        risk_text = "Needs attention: Yes because of Priority; no High/Elevated risk band is used to explain it."
    else:
        risk_text = "Needs attention: No under the currently reportable signals. This is not a low-risk finding."

    return {"reportable": True, "consistent": True,
            "priority_wave": priority_wave,
            "risk_wave": risk_wave if usable_model else None,
            "priority_text": priority_text,
            "focus_line": focus_line,
            "outcomes": outcomes,
            "risk_text": risk_text,
            "unavailable": unavailable}
