"""Phase 1 Marimo + Lonboard v0.17 reactive triage and traffic replay app (Spec §10.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from terran.config import ALL_TRUE_LABELS, Settings, load_attributions
from terran.db.repositories import DetectorRunRecord, ReviewEventRecord, TerranRepository


def _to_container_data_uri(uri: str) -> str:
    """Normalize local detection paths to container-relative /data/... paths for proxied TiTiler."""
    normalized = Path(uri).as_posix()
    for anchor in ("/data/", "/detections/", "/cubes/", "/rasters/"):
        idx = normalized.find(anchor)
        if idx >= 0:
            suffix = normalized[idx:]
            return suffix if suffix.startswith("/data/") else f"/data{suffix}"
    return normalized


def load_triage_queue(
    repo: TerranRepository,
    aoi_slug: str | None = None,
) -> list[dict[str, Any]]:
    """Load review events enriched with parsed correlation context, unreviewed highest-confidence first."""
    aois = repo.list_aois()
    slug_by_id = {a.aoi_id: a.slug for a in aois}

    aoi_id: str | None = None
    if aoi_slug is not None:
        aoi = repo.get_aoi_by_slug(aoi_slug)
        if aoi is None:
            return []
        aoi_id = aoi.aoi_id

    events = repo.list_review_events(aoi_id=aoi_id)
    queue: list[dict[str, Any]] = []
    for ev in events:
        queue.append(
            {
                **ev.model_dump(),
                "aoi_slug": slug_by_id.get(ev.aoi_id, ev.aoi_id),
                "correlation_summary": (
                    json.loads(ev.correlation_summary_json) if ev.correlation_summary_json else {}
                ),
                "caveat_flags": json.loads(ev.caveat_flags_json),
                "overpass_matches": (
                    json.loads(ev.overpass_matches_json) if ev.overpass_matches_json else None
                ),
                "source_license_tiers": json.loads(ev.source_license_tiers_json),
            }
        )

    queue.sort(
        key=lambda row: (
            0 if row["review_status"] == "unreviewed" else 1,
            -float(row["confidence"]),
            row["t1_utc"],
        )
    )
    return queue


def build_event_chip_urls(
    run: DetectorRunRecord,
    event: ReviewEventRecord,
) -> dict[str, str]:
    """Build plain reverse-proxied TiTiler /cog/preview.png chip URLs (zero client secrets)."""
    del event  # Reserved for future bbox-cropped chip URLs
    chips: dict[str, str] = {}
    if run.sar_change_pair_cog_uri:
        cog_path = quote(_to_container_data_uri(run.sar_change_pair_cog_uri), safe="/:")
        chips["sar_change_rgb"] = f"/cog/preview.png?url={cog_path}&algorithm=sar_change_rgb&pol=vv"
        chips["sar_change_vh"] = f"/cog/preview.png?url={cog_path}&algorithm=sar_change_rgb&pol=vh"
    if run.score_cog_uri:
        score_path = quote(_to_container_data_uri(run.score_cog_uri), safe="/:")
        chips["change_score"] = f"/cog/preview.png?url={score_path}&colormap_name=inferno&rescale=0,1"
    if run.mask_cog_uri:
        mask_path = quote(_to_container_data_uri(run.mask_cog_uri), safe="/:")
        chips["change_mask"] = f"/cog/preview.png?url={mask_path}"
    return chips


def submit_triage_verdict(
    repo: TerranRepository,
    event_id: str,
    review_status: str,
    true_label: str | None,
    notes: str | None,
) -> ReviewEventRecord:
    """Persist an operator HITL verdict to SQLite review_events and roll up incidents.status."""
    return repo.record_review_verdict(event_id, review_status, true_label, notes)


try:
    import marimo as _mo
except ImportError:  # pragma: no cover - UI extra is optional in headless CI
    _mo = None


if _mo is not None:  # pragma: no cover - interactive Marimo + Lonboard v0.17 runtime
    app = _mo.App(width="full")

    @app.cell
    def _init_state():
        settings = Settings()
        repo = TerranRepository(settings.sqlite_path)
        aois = [a.slug for a in repo.list_aois(active_only=True)]
        aoi_picker = _mo.ui.dropdown(
            options=aois or [""],
            value=aois[0] if aois else "",
            label="Active AOI",
        )
        return settings, repo, aoi_picker

    @app.cell
    def _render_queue(repo, aoi_picker):
        selected_slug = aoi_picker.value or None
        queue = load_triage_queue(repo, aoi_slug=selected_slug)
        event_options = {
            (
                f"{row['event_id'][:8]} | {row['detector_name']} "
                f"| conf={row['confidence']:.2f} | {row['review_status']}"
            ): row["event_id"]
            for row in queue
        }
        event_picker = _mo.ui.dropdown(
            options=event_options or {"(no events)": ""},
            label="Review Queue",
        )
        return queue, event_picker

    @app.cell
    def _render_map_and_dossier(repo, settings, queue, event_picker):
        selected_id = event_picker.value
        selected = next((r for r in queue if r["event_id"] == selected_id), None)
        if selected is None:
            return _mo.md("_Select an AOI and change event to inspect._"), None

        run = repo.get_detector_run(selected["run_id"])
        ev = repo.get_review_event(selected_id)
        chips = build_event_chip_urls(run, ev) if (run and ev) else {}

        map_widget = None
        try:
            import pyarrow.parquet as pq
            from lonboard import Map, PolygonLayer, TripsLayer

            layers = []
            if run and run.correlated_events_uri and Path(run.correlated_events_uri).exists():
                tbl = pq.read_table(run.correlated_events_uri)
                if tbl.num_rows > 0:
                    layers.append(PolygonLayer(table=tbl, get_fill_color=[255, 165, 0, 120]))
            if layers:
                view_state = {
                    "longitude": selected["centroid_lon"],
                    "latitude": selected["centroid_lat"],
                    "zoom": 12,
                }
                map_widget = Map(layers=layers, view_state=view_state)
            _ = TripsLayer  # Available for GeoArrow track replay layers
        except Exception:
            map_widget = None

        caveats = [k for k, v in selected["caveat_flags"].items() if v]
        chip_md = "\n".join(f"- **{name}**: `{url}`" for name, url in chips.items())
        summary_md = _mo.md(
            f"### Event `{selected['event_id']}` ({selected['change_type_pred']})\n"
            f"- **Geology**: {selected['correlation_summary'].get('dominant_bedrock_en')} | "
            f"Fault dist: {selected['correlation_summary'].get('nearest_fault_m')} m\n"
            f"- **Traffic**: {selected['correlation_summary'].get('unique_vessels', 0)} vessels, "
            f"{selected['correlation_summary'].get('unique_low_alt_aircraft', 0)} low-alt aircraft\n"
            f"- **Caveats**: {', '.join(caveats) if caveats else 'none'}\n"
            f"- **License Tiers**: {', '.join(selected['source_license_tiers'])}\n\n"
            f"#### TiTiler Preview Chips\n{chip_md}"
        )
        return _mo.vstack([map_widget, summary_md] if map_widget else [summary_md]), selected_id

    @app.cell
    def _verdict_form(selected_id):
        status_dd = _mo.ui.dropdown(
            options=["confirmed_change", "false_positive", "seasonal_artifact", "needs_followup"],
            value="confirmed_change",
            label="Review Status",
        )
        label_dd = _mo.ui.dropdown(
            options=list(ALL_TRUE_LABELS),
            value="construction",
            label="True Label",
        )
        notes_box = _mo.ui.text_area(label="Reviewer Notes")
        submit_btn = _mo.ui.run_button(label="Save Verdict to SQLite")
        return status_dd, label_dd, notes_box, submit_btn

    @app.cell
    def _handle_submit(repo, selected_id, status_dd, label_dd, notes_box, submit_btn):
        if submit_btn.value and selected_id:
            saved = submit_triage_verdict(
                repo, selected_id, status_dd.value, label_dd.value, notes_box.value or None
            )
            return _mo.md(f"Saved verdict `{saved.review_status}` / `{saved.true_label}` at `{saved.reviewed_at}`.")
        attributions = load_attributions()
        footer = " | ".join(entry.attribution_text for entry in list(attributions.values())[:5])
        return _mo.md(f"<small>Attributions: {footer}</small>")
else:
    app = None
