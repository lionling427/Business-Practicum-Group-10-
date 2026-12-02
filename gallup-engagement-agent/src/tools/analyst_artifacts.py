"""Evidence-bound conversation artifacts and a separate custom deck workspace."""

from __future__ import annotations

import hashlib
import io
import json
from copy import deepcopy

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.tools.report_pack import Branding, slide_previews, to_pdf
from src.tools.analyst_catalog import EvidenceUnavailable, execute, revalidate_result


MAX_ARTIFACTS = 20
MAX_SLIDES = 12
CHARTS = {"bar", "line", "point"}


class ArtifactError(ValueError):
    pass


def workspace(thread):
    """Conversation binding owns results, artifacts and decks; no global cache."""
    return thread.setdefault("workbench", {"results": {}, "artifacts": {},
                                           "decks": {}, "active_deck": None})


def remember_result(thread, result):
    book = workspace(thread)["results"]
    book[result["result_id"]] = result
    return result["result_id"]


def _result(thread, result_id):
    result = workspace(thread)["results"].get(result_id)
    if not result:
        raise ArtifactError("That result is no longer available in this conversation.")
    return result


def _rows(result):
    rows = result["rows"] or ([result["values"]] if result["values"] else [])
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ArtifactError("This result has no tabular values to display.")
    return rows


def _forecast_frame(result, spec):
    if result.get("operation") != "forecast":
        return None
    if spec.get("chart_type") != "line" or spec.get("x") != "wave" or spec.get("y") != "mean":
        raise ArtifactError("Forecasts require an observed-history and predicted-value chart.")
    frame = pd.DataFrame(_rows(result))
    required = {"wave", "mean", "is_forecast", "low", "high"}
    if not required.issubset(frame) or frame["is_forecast"].fillna(False).sum() != 1:
        raise ArtifactError("A forecast chart needs one identifiable predicted value.")
    if frame["mean"].isna().any():
        raise ArtifactError("The forecast chart contains unavailable values.")
    predicted = frame.loc[frame["is_forecast"].astype(bool)].iloc[0]
    low, high, mean = predicted["low"], predicted["high"], predicted["mean"]
    if pd.notna(low) != pd.notna(high) or (pd.notna(low) and
                                         not float(low) <= float(mean) <= float(high)):
        raise ArtifactError("The forecast interval cannot be displayed faithfully.")
    return frame


def create_artifact(thread, *, kind, result_id, title="", chart_type="bar",
                    x=None, y=None, color=None):
    result = _result(thread, result_id)
    rows = _rows(result)
    if kind not in {"finding", "table", "chart"}:
        raise ArtifactError("Choose a finding, table or chart.")
    spec = {"title": str(title or result["measure"])[:100]}
    if kind == "chart":
        if chart_type not in CHARTS or not x or not y:
            raise ArtifactError("Choose a bar, line or point chart and its axes.")
        frame = pd.DataFrame(rows)
        if x not in frame or y not in frame or not pd.api.types.is_numeric_dtype(frame[y]):
            raise ArtifactError("Chart axes must be fields in the verified result; the value axis must be numeric.")
        if color is not None and color not in frame:
            raise ArtifactError("The color grouping must be a field in the verified result.")
        if frame[y].isna().any():
            raise ArtifactError("The selected series has unavailable values.")
        spec.update(chart_type=chart_type, x=x, y=y, color=color)
        _forecast_frame(result, spec)
    if len(workspace(thread)["artifacts"]) >= MAX_ARTIFACTS:
        raise ArtifactError("This conversation has reached its artifact limit.")
    ident = hashlib.sha256(json.dumps([kind, result_id, spec, len(workspace(thread)["artifacts"])],
                                   sort_keys=True).encode()).hexdigest()[:12]
    artifact = {"artifact_id": ident, "kind": kind, "result_id": result_id,
                "spec": spec, "source": result["source"], "wave": result["wave"]}
    version_id = hashlib.sha256(json.dumps([ident, 1, spec], sort_keys=True).encode()).hexdigest()[:16]
    artifact["version_id"] = version_id
    artifact["versions"] = {version_id: {"kind": kind, "result_id": result_id,
                                         "spec": deepcopy(spec), "version": 1}}
    workspace(thread)["artifacts"][ident] = artifact
    return artifact


def revise_artifact(thread, artifact_id, *, title=None, chart_type=None, x=None, y=None,
                    color=None):
    book = workspace(thread)["artifacts"]
    artifact = book.get(artifact_id)
    if not artifact:
        raise ArtifactError("That artifact is not in this conversation.")
    spec = dict(artifact["spec"])
    if title is not None:
        spec["title"] = str(title)[:100]
    if chart_type is not None or x is not None or y is not None or color is not None:
        if artifact["kind"] != "chart":
            raise ArtifactError("Only charts have a chart type and axes.")
        spec.update({k: v for k, v in {"chart_type": chart_type, "x": x, "y": y,
                                      "color": color}.items() if v is not None})
        result = _result(thread, artifact["result_id"])
        frame = pd.DataFrame(_rows(result))
        if (spec["chart_type"] not in CHARTS or spec["x"] not in frame or
                spec["y"] not in frame or not pd.api.types.is_numeric_dtype(frame[spec["y"]]) or
                (spec.get("color") is not None and spec["color"] not in frame)):
            raise ArtifactError("Those axes or chart type are not supported by this result.")
        _forecast_frame(result, spec)
    version = len(artifact["versions"]) + 1
    version_id = hashlib.sha256(json.dumps([artifact_id, version, spec],
                                            sort_keys=True).encode()).hexdigest()[:16]
    artifact["versions"][version_id] = {"kind": artifact["kind"],
                                         "result_id": artifact["result_id"],
                                         "spec": deepcopy(spec), "version": version}
    artifact["version_id"] = version_id
    artifact["spec"] = spec
    return artifact


def render_chart(thread, artifact):
    result = _result(thread, artifact["result_id"])
    spec = artifact["spec"]
    frame = pd.DataFrame(_rows(result))
    forecast = _forecast_frame(result, spec)
    if forecast is not None:
        observed = forecast.loc[~forecast["is_forecast"].astype(bool)]
        predicted = forecast.loc[forecast["is_forecast"].astype(bool)]
        history = alt.Chart(observed).mark_line(point=True, color="#2F6B3F").encode(
            x=alt.X("wave:N", title="Survey / forecast horizon"),
            y=alt.Y("mean:Q", title="Average Q12 (Q12 points)"),
            tooltip=["wave:N", "mean:Q", "size:Q"])
        point = alt.Chart(predicted).mark_point(filled=True, size=100, color="#8C2A3A").encode(
            x="wave:N", y="mean:Q",
            tooltip=[alt.Tooltip("wave:N", title="Predicted wave"),
                     alt.Tooltip("mean:Q", title="Predicted average Q12"),
                     alt.Tooltip("low:Q", title="Interval low"),
                     alt.Tooltip("high:Q", title="Interval high")])
        interval = alt.Chart(predicted).mark_rule(color="#8C2A3A", strokeWidth=2).encode(
            x="wave:N", y="low:Q", y2="high:Q")
        label = alt.Chart(predicted).mark_text(align="left", dx=9, dy=-8,
                                               color="#8C2A3A").encode(
            x="wave:N", y="mean:Q", text=alt.value("Predicted"))
        return (history + interval + point + label).properties(
            title=spec["title"], height=300)
    x, y = spec["x"], spec["y"]
    mark = {"bar": alt.Chart(frame).mark_bar(),
            "line": alt.Chart(frame).mark_line(point=True),
            "point": alt.Chart(frame).mark_point()}[spec["chart_type"]]
    x_type = "Q" if pd.api.types.is_numeric_dtype(frame[x]) else "N"
    enc = {"x": alt.X(f"{x}:{x_type}", title=x.replace("_", " ")),
           "y": alt.Y(f"{y}:Q", title=f"{y.replace('_', ' ')} ({result['unit']})"),
           "tooltip": list(frame.columns)}
    if spec.get("color"):
        enc["color"] = alt.Color(f"{spec['color']}:N")
        if spec["chart_type"] == "bar":
            enc["xOffset"] = alt.XOffset(f"{spec['color']}:N")
    return mark.encode(**enc).properties(title=spec["title"], height=300)


def _chart_png(thread, artifact):
    result = _result(thread, artifact["result_id"])
    spec = artifact["spec"]
    frame = pd.DataFrame(_rows(result))
    x, y = spec["x"], spec["y"]
    fig, ax = plt.subplots(figsize=(7, 4))
    forecast = _forecast_frame(result, spec)
    if forecast is not None:
        observed = forecast.loc[~forecast["is_forecast"].astype(bool)]
        predicted = forecast.loc[forecast["is_forecast"].astype(bool)].iloc[0]
        x_labels = forecast["wave"].astype(str).tolist()
        ax.plot(range(len(observed)), observed["mean"].astype(float), marker="o",
                color="#2F6B3F", label="Observed surveys")
        position = len(x_labels) - 1
        mean = float(predicted["mean"])
        low, high = predicted.get("low"), predicted.get("high")
        if pd.notna(low) and pd.notna(high):
            ax.errorbar([position], [mean], yerr=[[mean - float(low)], [float(high) - mean]],
                        fmt="o", color="#8C2A3A", capsize=5, label="Predicted with interval")
        else:
            ax.scatter([position], [mean], color="#8C2A3A", label="Predicted")
        ax.set_xticks(range(len(x_labels)), x_labels)
        ax.set_xlabel("Survey / forecast horizon")
        ax.legend()
        ax.set_title(f"Predicted {x_labels[-1]}")
    elif spec.get("color"):
        if spec["chart_type"] == "bar":
            frame.pivot(index=x, columns=spec["color"], values=y).plot.bar(ax=ax)
        else:
            for label, group in frame.groupby(spec["color"]):
                if spec["chart_type"] == "line":
                    ax.plot(group[x].astype(str), group[y].astype(float), marker="o", label=label)
                else:
                    ax.scatter(group[x].astype(str), group[y].astype(float), label=label)
            ax.legend()
    elif spec["chart_type"] == "bar":
        ax.bar(frame[x].astype(str), frame[y].astype(float), color="#2F6B3F")
    elif spec["chart_type"] == "line":
        ax.plot(frame[x].astype(str), frame[y].astype(float), marker="o", color="#2F6B3F")
    else:
        ax.scatter(frame[x].astype(str), frame[y].astype(float), color="#2F6B3F")
    ax.set_ylabel(f"{y.replace('_', ' ')} ({result['unit']})")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=120)
    plt.close(fig)
    return out.getvalue()


def edit_deck(thread, *, action, name=None, artifact_id=None, index=None, title=None,
              deck_id=None, audience=None, purpose=None):
    book = workspace(thread)
    if action == "new":
        name = str(name or "Custom Board deck").strip()[:80]
        if len(book["decks"]) >= 5:
            raise ArtifactError("This session has reached its custom deck limit.")
        ident = hashlib.sha256(f"{name}:{len(book['decks'])}".encode()).hexdigest()[:12]
        book["decks"][ident] = {"deck_id": ident, "name": name,
                               "audience": str(audience or "")[:80],
                               "purpose": str(purpose or "")[:160], "slides": []}
        book["active_deck"] = ident
        return book["decks"][ident]
    if action == "select":
        if deck_id not in book["decks"]:
            raise ArtifactError("Select a custom deck in this conversation.")
        book["active_deck"] = deck_id
        return book["decks"][deck_id]
    deck = book["decks"].get(book["active_deck"])
    if not deck:
        raise ArtifactError("Create a custom deck first.")
    slides = deck["slides"]
    if action == "add":
        if artifact_id not in book["artifacts"]:
            raise ArtifactError("Add an artifact from this authorized conversation.")
        if len(slides) >= MAX_SLIDES:
            raise ArtifactError("This deck has reached its slide limit.")
        artifact = book["artifacts"][artifact_id]
        slides.append({"artifact_id": artifact_id, "version_id": artifact["version_id"],
                       "title": str(title or artifact["spec"]["title"])[:100]})
    elif action == "update_slide":
        position = int(index) - 1
        if position < 0 or position >= len(slides):
            raise ArtifactError("Choose an existing slide number.")
        chosen = artifact_id or slides[position]["artifact_id"]
        if chosen not in book["artifacts"]:
            raise ArtifactError("Select an authorized chart or table to update this slide.")
        slides[position]["artifact_id"] = chosen
        slides[position]["version_id"] = book["artifacts"][chosen]["version_id"]
    elif action == "remove":
        position = int(index) - 1
        if position < 0 or position >= len(slides):
            raise ArtifactError("Choose an existing slide number.")
        slides.pop(position)
    elif action == "move":
        if not isinstance(index, list) or len(index) != 2:
            raise ArtifactError("Provide the source and destination slide numbers.")
        start, end = int(index[0]) - 1, int(index[1]) - 1
        if min(start, end) < 0 or max(start, end) >= len(slides):
            raise ArtifactError("Choose existing slide numbers.")
        slides.insert(end, slides.pop(start))
    elif action == "rename":
        deck["name"] = str(name or deck["name"])[:80]
        if audience is not None:
            deck["audience"] = str(audience)[:80]
        if purpose is not None:
            deck["purpose"] = str(purpose)[:160]
    elif action == "slide_title":
        position = int(index) - 1
        if position < 0 or position >= len(slides):
            raise ArtifactError("Choose an existing slide number.")
        slides[position]["title"] = str(title or slides[position]["title"])[:100]
    elif action != "show":
        raise ArtifactError("That deck edit is unavailable.")
    return deck


def deck_slides(thread, *, ctx=None):
    book = workspace(thread)
    deck = book["decks"].get(book["active_deck"])
    if not deck:
        return []
    slides = [{"kind": "title", "title": deck["name"],
               "subtitle": deck["audience"] or deck["purpose"] or "EngagAI custom evidence deck",
               "bullets": []}]
    for slide in deck["slides"]:
        artifact = book["artifacts"].get(slide["artifact_id"])
        if not artifact:
            raise ArtifactError("A slide is no longer available; remove or update it.")
        pinned = artifact.get("versions", {}).get(slide.get("version_id"))
        if pinned is None:
            raise ArtifactError("A slide version is stale; remove or update it.")
        result = _result(thread, pinned["result_id"])
        if ctx is not None and not revalidate_result(ctx, result):
            raise ArtifactError("A slide is stale or inaccessible; remove or update it before preview or export.")
        base = {"kind": "content", "title": slide["title"],
                "lead": f"{result['source']} · {result['measure']} · {result['wave'] or 'current survey'}",
                "bullets": [result["rule"], result["caveat"]]}
        if pinned["kind"] == "table":
            base.update(kind="table", table=pd.DataFrame(_rows(result)).iloc[:8, :5])
        elif pinned["kind"] == "chart":
            base["chart"] = _chart_png(thread, pinned)
        else:
            values = result.get("values") or {}
            focus = values.get("focus") if isinstance(values, dict) else None
            if isinstance(focus, dict):
                base["bullets"].append(
                    f"Suggested discussion focus: {focus.get('label', 'Q12 item')} "
                    f"({focus.get('item', 'item unavailable')}).")
            elif isinstance(values, dict) and isinstance(values.get("value"), (int, float)):
                base["bullets"].append(
                    f"{result['measure']}: {values['value']:,.2f} {result['unit']}.")
            else:
                base["bullets"].append(result.get("verdict") or
                                       "See the current authorized app result for details.")
        slides.append(base)
    return slides


def preview_and_pdf(thread, name="Your organization", *, ctx=None):
    if ctx is None:
        raise ArtifactError("Current authorization is required before preview or export.")
    slides = deck_slides(thread, ctx=ctx)
    if len(slides) < 2:
        raise ArtifactError("Add a table or chart before exporting the custom deck.")
    branding = Branding(company=name)
    return slide_previews(slides, branding, dpi=50), to_pdf(slides, branding)


def refresh_manifest(thread, ctx, manifest):
    """Rebuild a stale deck from current authorized results, atomically."""
    if (manifest.get("owner") != ctx.user_id or manifest.get("role") != ctx.role or
            manifest.get("context") != ctx.selected_team):
        raise ArtifactError("This previous deck is inaccessible in the current context.")
    temporary = {}
    edit_deck(temporary, action="new", name=manifest.get("name"),
              audience=manifest.get("audience"), purpose=manifest.get("purpose"))
    for slide in manifest.get("slides", []):
        try:
            result = execute(ctx, slide["operation"], slide.get("arguments") or {})
            if result.get("availability") not in {"available", "partial"}:
                raise ArtifactError("A slide has no current reportable result.")
            remember_result(temporary, result)
            spec = slide.get("spec") or {}
            artifact = create_artifact(
                temporary, kind=slide["kind"], result_id=result["result_id"],
                title=spec.get("title", ""), chart_type=spec.get("chart_type", "bar"),
                x=spec.get("x"), y=spec.get("y"), color=spec.get("color"))
            edit_deck(temporary, action="add", artifact_id=artifact["artifact_id"],
                      title=slide.get("title"))
        except (EvidenceUnavailable, KeyError, TypeError, ValueError) as exc:
            raise ArtifactError("A slide cannot be refreshed from the current authorized results.") from exc
    if not workspace(temporary)["decks"]:
        raise ArtifactError("There are no slides to refresh.")
    thread["workbench"] = workspace(temporary)
    return thread["workbench"]
