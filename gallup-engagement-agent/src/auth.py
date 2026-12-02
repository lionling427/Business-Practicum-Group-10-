"""Prototype accounts and current-team authorization for the local demo.

These credentials are intentionally simple and must not be used for deployment.
"""

from __future__ import annotations

import hmac

import pandas as pd

from src.tools.waves import latest_wave


CEO_CFO = "CEO_CFO"
HR = "HR"
MANAGER = "MANAGER"
ALL_MY_TEAMS = "All my teams"

# User ID: (password, role, visible manager ID). Prototype only.
ACCOUNTS = {
    "executive": ("EngagAI-Exec-2026", CEO_CFO, None),
    "hr": ("EngagAI-HR-2026", HR, None),
    "M000004": ("EngagAI-M000004", MANAGER, "M000004"),
    "M000013": ("EngagAI-M000013", MANAGER, "M000013"),
    "M000015": ("EngagAI-M000015", MANAGER, "M000015"),
}


def authenticate(user_id: str, password: str) -> dict | None:
    account = ACCOUNTS.get(user_id.strip())
    if account is None or not hmac.compare_digest(password, account[0]):
        return None
    return {"user_id": user_id.strip(), "role": account[1], "manager_id": account[2]}


def authorized_teams(df: pd.DataFrame, manager_id: str) -> tuple[str, ...]:
    """Find all teams owned by this ID in the latest available wave."""
    if not {"manager_id", "team_id"}.issubset(df.columns):
        return ()
    wave = latest_wave(df)
    current = df if wave is None else df.loc[df["wave"].eq(wave)]
    manager = current["manager_id"].astype("string").str.strip().str.upper()
    teams = current.loc[manager.eq(str(manager_id).strip().upper()), "team_id"]
    return tuple(sorted(teams.astype("string").str.strip().str.upper().dropna().unique()))


def scoped_frame(df: pd.DataFrame, manager_id: str, teams: tuple[str, ...],
                 selection: str) -> pd.DataFrame:
    """Return all historical rows for the Manager's currently owned teams."""
    current_teams = set(authorized_teams(df, manager_id))
    allowed = current_teams.intersection(teams)
    if selection != ALL_MY_TEAMS:
        allowed.intersection_update((selection,))
    if "team_id" not in df.columns or not allowed:
        return df.iloc[0:0].copy()
    team = df["team_id"].astype("string").str.strip().str.upper()
    return df.loc[team.isin(allowed)].copy()
