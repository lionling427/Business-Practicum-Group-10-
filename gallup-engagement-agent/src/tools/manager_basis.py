"""Shared Manager coaching basis used by Act, Ask AI, and Manager decks."""

import pandas as pd

from src.tools.data_ingestion import Q12_ITEMS
from src.tools.insights import (
    ACTION_LIBRARY,
    ITEM_LABELS,
    MIN_TEAM_SIZE,
    manager_brief,
)
from src.tools.longitudinal import INDEX, prepare
from src.tools.waves import latest_wave, model_wave, wave_label


def manager_q12_scores(df):
    """Latest-survey Q12 item means for an authorized Manager scope."""
    data = prepare(df)
    if data.empty:
        return pd.DataFrame(columns=["item", "question", "value", "respondents"])
    wave = latest_wave(data)
    if wave is not None and "wave" in data:
        data = data.loc[data["wave"].eq(wave)]
    rows = []
    for item in Q12_ITEMS:
        if item not in data:
            continue
        scores = pd.to_numeric(data[item], errors="coerce").dropna()
        if len(scores) >= MIN_TEAM_SIZE:
            rows.append({
                "item": item,
                "question": f"{item} - {ITEM_LABELS.get(item, item)}",
                "value": float(scores.mean()),
                "respondents": len(scores),
            })
    return pd.DataFrame(
        rows, columns=["item", "question", "value", "respondents"])


def manager_coaching_brief(df, team_id, analysis=None):
    """Lowest reportable latest-survey item plus project-curated practices."""
    survey = prepare(df)
    if "wave" in survey:
        survey = survey.loc[survey["wave"].eq(latest_wave(survey))]
    try:
        brief = manager_brief(df, team_id, analysis=analysis)
    except (ValueError, KeyError, IndexError, TypeError):
        # The existing outcome-backed brief can be unavailable when this team
        # has only a later survey. Build its survey-only display fields from the
        # same latest-wave item means; no outcome status is inferred.
        scope = manager_q12_scores(df).set_index("item")
        team_scores = manager_q12_scores(survey.loc[survey["team_id"].eq(team_id)])
        if team_scores.empty:
            raise ValueError("No reportable latest-survey Q12 item is available.")
        first = team_scores.sort_values(["value", "item"]).iloc[0]
        brief = {"team_id": team_id,
                 "department": str(survey.loc[survey["team_id"].eq(team_id), "department"].iloc[0])
                 if "department" in survey else "",
                 "employees": len(survey.loc[survey["team_id"].eq(team_id)]),
                 "company_q12_average": float(scope["value"].mean()),
                 "focus": {"item": first["item"], "label": ITEM_LABELS[first["item"]],
                           "team": float(first["value"]),
                           "company": float(scope.loc[first["item"], "value"]),
                           "linked_outcomes": []},
                 "outcomes": {}, "risk": None, "priority": None,
                 "actions": ACTION_LIBRARY[first["item"]]["actions"],
                 "questions": ACTION_LIBRARY[first["item"]]["questions"]}
    # Outcome context is optional and belongs to its own model wave. It must
    # never decide whether the latest-survey focus is available.
    if model_wave(df) != latest_wave(df):
        try:
            outcome_frame = df.loc[df["wave"].eq(model_wave(df))]
            outcome_brief = manager_brief(outcome_frame, team_id, analysis=analysis)
        except (ValueError, KeyError, IndexError, TypeError):
            outcome_brief = None
        if outcome_brief:
            for key in ("outcomes", "risk", "priority"):
                brief[key] = outcome_brief[key]
    team_df = df.loc[df["team_id"].eq(team_id)]
    scores = manager_q12_scores(team_df)
    if scores.empty:
        raise ValueError(
            "No reportable latest-survey Q12 item is available for this team.")
    lowest = scores.sort_values(["value", "item"]).iloc[0]
    item = lowest["item"]
    scope_scores = manager_q12_scores(df).set_index("item")
    brief["focus"] = {
        "item": item,
        "label": ITEM_LABELS[item],
        "team": round(float(lowest["value"]), 2),
        "company": round(float(scope_scores.loc[item, "value"]), 2),
        "linked_outcomes": [],
    }
    current = prepare(team_df)
    if "wave" in current:
        current = current.loc[current["wave"].eq(latest_wave(current))]
    brief["employees"] = (
        int(current["employee_id"].nunique())
        if "employee_id" in current else len(current))
    brief["q12_average"] = round(float(current[INDEX].mean()), 2)
    brief["company_q12_average"] = round(float(prepare(survey)[INDEX].mean()), 2)
    strongest = scores.sort_values(
        ["value", "item"], ascending=[False, True]).head(2)
    brief["strengths"] = [{
        "item": row["item"],
        "label": ITEM_LABELS[row["item"]],
        "team": round(float(row["value"]), 2),
        "company": round(float(scope_scores.loc[row["item"], "value"]), 2),
    } for _, row in strongest.iterrows()]
    brief["strengths_heading"] = "Highest-scoring questions in the latest survey"
    brief["survey_wave"] = wave_label(latest_wave(current))
    brief["focus_respondents"] = int(lowest["respondents"])
    brief["outcomes_wave"] = (wave_label(model_wave(df))
                              if brief.get("outcomes") else None)
    brief["focus_basis"] = "lowest reportable Q12 average in the latest survey"
    brief["actions"] = ACTION_LIBRARY[item]["actions"]
    brief["questions"] = ACTION_LIBRARY[item]["questions"]
    return brief


def team_goal_brief(df, team_id, analysis=None, *, manager_scope=False,
                    goal=None, risk_results=None):
    """One Coach-owned practice direction for a team, scope and stated goal.

    Existing focus calculations remain authoritative. The requested goal is
    context for drafting, never evidence that the practice will achieve it.
    """
    brief = (manager_coaching_brief(df, team_id, analysis=analysis)
             if manager_scope else
             manager_brief(df, team_id, analysis=analysis,
                           risk_results=risk_results))
    return {**brief,
            "planning_goal": str(goal or "improving team engagement")[:120],
            "goal_source": "user" if goal else "default Coach discussion focus",
            "practice_provenance": "project-curated ACTION_LIBRARY",
            "planning_limit": "A discussion starting point, not a proven intervention; confirm with the team."}
