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

from src.tools.report_pack import Branding, slide_previews, to_pdf, to_pptx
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
    x, y = spec["x"], spec["y"]
    mark = {"bar": alt.Chart(frame).mark_bar(),
            "line": alt.Chart(frame).mark_line(point=True),
            "point": alt.Chart(frame).mark_point()}[spec["chart_type"]]
    x_type = "Q" if pd.api.types.is_numeric_dtype(frame[x]) else "N"
    # Nominal axes keep the result's own row order (for example a ranking rule's
    # order) instead of Altair's default alphabetical sort.
    enc = {"x": alt.X(f"{x}:{x_type}", title=x.replace("_", " "),
                      sort=None if x_type == "N" else "ascending"),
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
    if spec.get("color"):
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
            base["bullets"].extend(finding_lines(result))
        slides.append(base)
    return slides


def _readable(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict):
        return ", ".join(f"{k.replace('_', ' ')}: {_readable(v)}" for k, v in value.items()
                         if not isinstance(v, (dict, list)))
    if isinstance(value, list):
        return "; ".join(_readable(v) for v in value[:3])
    return str(value)


def finding_lines(result, limit=6):
    """Short, readable bullets of a verified result's own values (no new numbers)."""
    values = result.get("values") or {}
    lines = [f"{key.replace('_', ' ').capitalize()}: {_readable(value)}"
             for key, value in values.items()
             if value not in (None, "", [], {}) and key not in {"goal", "available"}]
    if not lines:
        lines = [_readable(row) for row in (result.get("rows") or [])[:3]]
    return [line[:220] for line in lines[:limit]]


def preview_and_pdf(thread, name="Your organization", *, ctx=None):
    if ctx is None:
        raise ArtifactError("Current authorization is required before preview or export.")
    slides = deck_slides(thread, ctx=ctx)
    if len(slides) < 2:
        raise ArtifactError("Add a table or chart before exporting the custom deck.")
    branding = Branding(company=name)
    return slide_previews(slides, branding, dpi=50), to_pdf(slides, branding)


def export_pptx(thread, name="Your organization", *, ctx=None):
    """PowerPoint export with the same current-authorization gate as the PDF."""
    if ctx is None:
        raise ArtifactError("Current authorization is required before preview or export.")
    slides = deck_slides(thread, ctx=ctx)
    if len(slides) < 2:
        raise ArtifactError("Add a table or chart before exporting the custom deck.")
    return to_pptx(slides, Branding(company=name))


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
