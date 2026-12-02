"""Seed an evidence-bound, editable Board deck for one authorized Manager team."""

from copy import deepcopy

from src.tools.analyst_artifacts import (
    create_artifact,
    deck_slides,
    edit_deck,
    remember_result,
    workspace,
)
from src.tools.analyst_catalog import EvidenceUnavailable, execute
from src.tools.longitudinal import survey_waves


def _add_result(thread, result, *, kind, title, chart_type="bar",
                x=None, y=None, color=None):
    remember_result(thread, result)
    artifact = create_artifact(
        thread, kind=kind, result_id=result["result_id"], title=title,
        chart_type=chart_type, x=x, y=y, color=color)
    edit_deck(
        thread, action="add", artifact_id=artifact["artifact_id"], title=title)
    return artifact


def seed_manager_deck(thread, ctx):
    """Create the Manager's default team deck once for this bound conversation."""
    book = workspace(thread)
    if book["active_deck"] and book["active_deck"] in book["decks"]:
        return book["decks"][book["active_deck"]]
    if not ctx.selected_team:
        raise EvidenceUnavailable("Select one authorized team before building its deck.")

    # All mutations occur in a private copy. Publish only a complete seed.
    draft = {"workbench": deepcopy(book)}
    deck = edit_deck(
        draft, action="new",
        name=f"Team {ctx.selected_team} Board deck",
        audience="Team leadership",
        purpose="Current engagement evidence and discussion priorities")

    series = execute(ctx, "series", {
        "measure": "q12_average", "group_by": "wave"})
    _add_result(
        draft, series, kind="chart", title="Average Q12 across surveys",
        chart_type="line", x="wave", y="value")

    items = execute(ctx, "q12_items", {
        "scope": "team", "id": ctx.selected_team,
        "rank_by": "lowest_score", "limit": 5})
    _add_result(
        draft, items, kind="chart", title="Current Q12 discussion priorities",
        chart_type="bar", x="item", y="score")

    evidence = execute(ctx, "metrics", {
        "measure": "q12_average", "scope": "team", "id": ctx.selected_team})
    _add_result(
        draft, evidence, kind="finding",
        title="Current team engagement snapshot")

    omitted = []
    waves = survey_waves(ctx.df)
    if len(waves) >= 2:
        try:
            change = execute(ctx, "change", {
                "kind": "items", "before": waves[-2], "after": waves[-1],
                "same_employees": False})
            if change["availability"] in {"available", "partial"} and change["rows"]:
                _add_result(
                    draft, change, kind="chart",
                    title="Latest Q12 item changes",
                    chart_type="bar", x="measure", y="change")
            else:
                omitted.append({"slide": "Latest Q12 item changes", "reason": "unavailable_evidence"})
        except EvidenceUnavailable:
            omitted.append({"slide": "Latest Q12 item changes", "reason": "unavailable_evidence"})
    else:
        omitted.append({"slide": "Latest Q12 item changes", "reason": "insufficient_waves"})

    try:
        forecast = execute(ctx, "forecast", {
            "group": "team_id", "value": ctx.selected_team})
        if forecast["availability"] in {"available", "partial"}:
            _add_result(
                draft, forecast, kind="chart",
                title="Q12 history and next-survey estimate",
                chart_type="line", x="wave", y="mean")
        else:
            omitted.append({"slide": "Q12 forecast", "reason": "unavailable_evidence"})
    except EvidenceUnavailable:
        omitted.append({"slide": "Q12 forecast", "reason": "unavailable_evidence"})

    coach = execute(ctx, "coach_basis", {"team_id": ctx.selected_team})
    _add_result(
        draft, coach, kind="finding",
        title="Manager Coach discussion basis")
    deck["optional_omissions"] = omitted
    deck_slides(draft, ctx=ctx)
    thread["workbench"] = workspace(draft)
    return deck
