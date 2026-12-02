"""Manager Act coaching basis, shared by the Act page and Manager Ask AI.

The focus is the selected team's lowest reportable Q12 item in the latest survey,
compared only with the Manager's authorized scope. Keeping one owner ensures a
Manager Ask AI plan cannot drift from the Act coaching note for the same team.
"""

import pandas as pd

from src.tools.data_ingestion import Q12_ITEMS
from src.tools.insights import ACTION_LIBRARY, ITEM_LABELS, MIN_TEAM_SIZE, manager_brief
from src.tools.longitudinal import INDEX, prepare
from src.tools.waves import latest_wave, model_wave, wave_label


def manager_q12_scores(df):
    """Latest-survey Q12 item means for the authorized Manager scope."""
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
            rows.append({"item": item, "question": f"{item} - {ITEM_LABELS.get(item, item)}",
                         "value": float(scores.mean()), "respondents": len(scores)})
    return pd.DataFrame(rows, columns=["item", "question", "value", "respondents"])


def manager_coaching_brief(df, team_id, analysis=None):
    """Manager-only Coach brief: lowest reportable item in this team's latest survey."""
    brief = manager_brief(df, team_id, analysis=analysis)
    team_df = df.loc[df["team_id"].eq(team_id)]
    scores = manager_q12_scores(team_df)
    if scores.empty:
        raise ValueError("No reportable latest-survey Q12 item is available for this team.")
    lowest = scores.sort_values(["value", "item"]).iloc[0]
    item = lowest["item"]
    scope_scores = manager_q12_scores(df).set_index("item")
    brief["focus"] = {"item": item, "label": ITEM_LABELS[item],
                      "team": round(float(lowest["value"]), 2),
                      "company": round(float(scope_scores.loc[item, "value"]), 2),
                      "linked_outcomes": []}
    current = prepare(team_df)
    if "wave" in current:
        current = current.loc[current["wave"].eq(latest_wave(current))]
    brief["employees"] = int(current["employee_id"].nunique()) if "employee_id" in current else len(current)
    brief["q12_average"] = round(float(current[INDEX].mean()), 2)
    strongest = scores.sort_values(["value", "item"], ascending=[False, True]).head(2)
    brief["strengths"] = [{"item": row["item"], "label": ITEM_LABELS[row["item"]],
                           "team": round(float(row["value"]), 2),
                           "company": round(float(scope_scores.loc[row["item"], "value"]), 2)}
                          for _, row in strongest.iterrows()]
    brief["strengths_heading"] = "Highest-scoring questions in the latest survey"
    brief["survey_wave"] = wave_label(latest_wave(current))
    brief["outcomes_wave"] = wave_label(model_wave(team_df))
    brief["focus_basis"] = "lowest reportable Q12 average in the latest survey"
    brief["actions"] = ACTION_LIBRARY[item]["actions"]
    brief["questions"] = ACTION_LIBRARY[item]["questions"]
    return brief
