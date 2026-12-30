"""Detector run correlation orchestration, incident dedup/clustering, and deferred/license re-correlation."""

from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import h3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely import transform, unary_union, wkb
from shapely.geometry.base import BaseGeometry

from terran.config import LicenseProfile, LicenseTier, Settings, allowed_license_tiers
from terran.correlation.engine import (
    build_caveat_flags,
    correlate_geology_pattern1,
    correlate_traffic_pattern2,
    interpolate_overpass_pattern3,
)
from terran.db.duckdb_client import open_duckdb
from terran.db.repositories import (
    DetectorRunRecord,
    IncidentRecord,
    ReviewEventRecord,
    TerranRepository,
)
from terran.geo_utils import new_uuid7, write_geoparquet_1_1


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_iso_utc(val: Any) -> str:
    if isinstance(val, datetime):
        dt = val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    text = str(val).strip()
    if text.endswith("Z"):
        return text
    dt = datetime.fromisoformat(text)
    dt = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(val: str) -> datetime:
    text = val.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _to_metric(geom: BaseGeometry, transformer: Transformer) -> BaseGeometry:
    def _fn(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((xs, ys))

    return transform(geom, _fn)


def _sensor_tag(run: DetectorRunRecord) -> str:
    if run.orbit_direction in ("ASCENDING", "DESCENDING") and run.relative_orbit is not None:
        short_dir = "asc" if run.orbit_direction == "ASCENDING" else "desc"
        return f"s1_{run.source_catalog}_{short_dir}_rel{run.relative_orbit:03d}"
    return f"{run.detector_name}_{run.source_catalog}"


def _refresh_incident_license_tiers(repo: TerranRepository, aoi_id: str, incident_id: str) -> None:
    events = [ev for ev in repo.list_review_events(aoi_id=aoi_id) if ev.incident_id == incident_id]
    tiers: set[str] = set()
    for ev in events:
        tiers.update(json.loads(ev.source_license_tiers_json))
    if not tiers:
        tiers.add(str(LicenseTier.PERMISSIVE))
    repo.update_incident(incident_id, source_license_tiers_json=json.dumps(sorted(tiers)))


def correlate_detector_run(
    run_id: str,
    settings: Settings,
    repo: TerranRepository,
    *,
    mode: Literal["provisional", "final"] = "provisional",
    license_profile: LicenseProfile | None = None,
) -> Path:
    """Correlate immutable raw_events.parquet, cluster incidents, and atomically write correlated_events.parquet."""
    run = repo.get_detector_run(run_id)
    if run is None:
        raise KeyError(f"Detector run not found: {run_id}")
    if not run.raw_events_uri:
        raise ValueError(f"Detector run {run_id!r} has no raw_events_uri")
    raw_path = Path(run.raw_events_uri)
    if not raw_path.exists():
        raise FileNotFoundError(f"raw_events.parquet not found: {raw_path}")

    aoi = repo.get_aoi(run.aoi_id)
    if aoi is None:
        raise KeyError(f"AOI not found: {run.aoi_id}")

    effective_profile = license_profile or settings.license_profile
    run_metrics = json.loads(run.metrics_json) if run.metrics_json else {}
    raw_table = pq.read_table(raw_path)
    corr_path = raw_path.parent / "correlated_events.parquet"
    now_iso = _utc_now_iso()

    if raw_table.num_rows == 0:
        empty_extra = {
            "incident_id": pa.array([], type=pa.string()),
            "correlation_status": pa.array([], type=pa.string()),
            "correlated_at": pa.array([], type=pa.string()),
            "correlation_summary_json": pa.array([], type=pa.string()),
            "overpass_matches_json": pa.array([], type=pa.string()),
            "caveat_flags_json": pa.array([], type=pa.string()),
            "source_license_tiers_json": pa.array([], type=pa.string()),
        }
        out_tbl = raw_table
        for col_name, col_arr in empty_extra.items():
            if col_name in out_tbl.column_names:
                out_tbl = out_tbl.set_column(out_tbl.schema.get_field_index(col_name), col_name, col_arr)
            else:
                out_tbl = out_tbl.append_column(col_name, col_arr)
        written = write_geoparquet_1_1(out_tbl, corr_path)
        repo.update_detector_run(run_id, run.status, correlated_events_uri=str(written))
        return written

    to_metric = Transformer.from_crs("OGC:CRS84", aoi.metric_crs, always_xy=True)
    sensor_tag = _sensor_tag(run)

    with closing(open_duckdb(settings, load_h3=True)) as con:
        geo_by_id = correlate_geology_pattern1(con, raw_path, aoi, settings)
        traffic_by_id = correlate_traffic_pattern2(
            con, raw_path, aoi, settings, license_profile=effective_profile
        )

        incident_ids_col: list[str] = []
        corr_status_col: list[str] = []
        correlated_at_col: list[str] = []
        summary_json_col: list[str] = []
        overpass_json_col: list[str | None] = []
        caveats_json_col: list[str] = []
        tiers_json_col: list[str] = []
        touched_incidents: set[str] = set()

        for row in raw_table.to_pylist():
            event_id = str(row["event_id"])
            geom_bytes = bytes(row["geometry"])
            geom_wgs = wkb.loads(geom_bytes)
            centroid = geom_wgs.centroid
            centroid_lon = float(centroid.x)
            centroid_lat = float(centroid.y)
            t0_iso = _to_iso_utc(row["t0_utc"])
            t1_iso = _to_iso_utc(row["t1_utc"])
            event_elev_m = float(row["event_elev_m"])
            area_m2 = float(row["area_m2"])
            h3_r8 = int(row["h3_r8"])
            confidence = float(row["confidence"])
            change_type_pred = str(row["change_type_pred"])
            detector_name = str(row.get("detector_name") or run.detector_name)

            geo_row = geo_by_id.get(
                event_id,
                {
                    "dominant_bedrock_en": None,
                    "dominant_quaternary_en": None,
                    "dominant_seabed_en": None,
                    "overlapping_geohazards": [],
                    "nearest_fault_m": None,
                    "nearby_line_types_250m": [],
                    "source_license_tiers": [],
                },
            )
            traffic_row = traffic_by_id.get(
                event_id,
                {
                    "unique_vessels": 0,
                    "nearest_vessel_m": None,
                    "workboat_or_dredger_present": False,
                    "loitering_vessels": 0,
                    "unique_low_alt_aircraft": 0,
                    "helicopter_present": False,
                    "landed_aircraft_present": False,
                    "low_nic_jamming_pings": 0,
                    "any_privacy_filtered_source": False,
                    "any_gnss_anomaly": False,
                    "correlation_window_capped": (
                        (_parse_iso_utc(t1_iso) - _parse_iso_utc(t0_iso)).total_seconds() > 14 * 86400
                    ),
                    "source_license_tiers": [],
                },
            )

            overpass_matches: dict[str, list[dict[str, Any]]] | None = None
            overpass_tiers: set[str] = set()
            if mode == "final":
                overpass_matches = interpolate_overpass_pattern3(
                    con,
                    aoi,
                    settings,
                    t_sat_utc=t1_iso,
                    event_lon=centroid_lon,
                    event_lat=centroid_lat,
                    license_profile=effective_profile,
                )
                for m in overpass_matches["ais"]:
                    overpass_tiers.add(str(m["license_tier"]))
                for m in overpass_matches["adsb"]:
                    overpass_tiers.add(str(m["license_tier"]))

            caveats = build_caveat_flags(
                aoi=aoi,
                traffic_row=traffic_row,
                run_metrics=run_metrics,
                correlation_window_capped=bool(traffic_row["correlation_window_capped"]),
            )

            summary = {
                "dominant_bedrock_en": geo_row["dominant_bedrock_en"],
                "dominant_quaternary_en": geo_row["dominant_quaternary_en"],
                "dominant_seabed_en": geo_row["dominant_seabed_en"],
                "overlapping_geohazards": geo_row["overlapping_geohazards"],
                "nearest_fault_m": geo_row["nearest_fault_m"],
                "nearby_line_types_250m": geo_row["nearby_line_types_250m"],
                "unique_vessels": traffic_row["unique_vessels"],
                "nearest_vessel_m": traffic_row["nearest_vessel_m"],
                "workboat_or_dredger_present": traffic_row["workboat_or_dredger_present"],
                "loitering_vessels": traffic_row["loitering_vessels"],
                "unique_low_alt_aircraft": traffic_row["unique_low_alt_aircraft"],
                "helicopter_present": traffic_row["helicopter_present"],
                "landed_aircraft_present": traffic_row["landed_aircraft_present"],
                "low_nic_jamming_pings": traffic_row["low_nic_jamming_pings"],
                "any_privacy_filtered_source": traffic_row["any_privacy_filtered_source"],
                "any_gnss_anomaly": traffic_row["any_gnss_anomaly"],
                "correlation_window_capped": traffic_row["correlation_window_capped"],
            }

            tiers = sorted(
                {str(LicenseTier.PERMISSIVE)}
                | set(geo_row.get("source_license_tiers", []))
                | set(traffic_row.get("source_license_tiers", []))
                | overpass_tiers
            )
            summary_json = json.dumps(summary, sort_keys=True)
            overpass_json = json.dumps(overpass_matches, sort_keys=True) if overpass_matches is not None else None
            caveats_json = json.dumps(caveats, sort_keys=True)
            tiers_json = json.dumps(tiers)

            existing_ev = repo.get_review_event(event_id)
            if existing_ev is not None:
                incident_id = existing_ev.incident_id
                updated_ev = existing_ev.model_copy(
                    update={
                        "correlation_status": mode,
                        "correlated_at": now_iso,
                        "correlation_summary_json": summary_json,
                        "overpass_matches_json": overpass_json,
                        "caveat_flags_json": caveats_json,
                        "source_license_tiers_json": tiers_json,
                    }
                )
                repo.upsert_review_event(updated_ev)
                touched_incidents.add(incident_id)
            else:
                h3_r8_disk = [h3.str_to_int(c) for c in h3.grid_disk(h3.int_to_str(h3_r8), 1)]
                since_iso = (_parse_iso_utc(t1_iso) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
                candidates = repo.find_open_incidents_in_cells(aoi.aoi_id, h3_r8_disk, since_iso)
                ev_geom_m = _to_metric(geom_wgs, to_metric)

                matched_inc: IncidentRecord | None = None
                best_dist = float("inf")
                for cand in candidates:
                    cand_geom_wgs = wkb.loads(cand.geom_wkb)
                    cand_geom_m = _to_metric(cand_geom_wgs, to_metric)
                    if ev_geom_m.intersects(cand_geom_m):
                        dist_m = 0.0
                    else:
                        dist_m = float(ev_geom_m.distance(cand_geom_m))
                    if dist_m <= 100.0 and dist_m < best_dist:
                        best_dist = dist_m
                        matched_inc = cand

                if matched_inc is not None:
                    incident_id = matched_inc.incident_id
                    prev_sensors = list(json.loads(matched_inc.corroborating_sensors_json))
                    new_sensor = sensor_tag not in prev_sensors
                    merged_sensors = sorted(set(prev_sensors) | {sensor_tag})
                    merged_tiers = sorted(set(json.loads(matched_inc.source_license_tiers_json)) | set(tiers))
                    merged_geom = unary_union([wkb.loads(matched_inc.geom_wkb), geom_wgs])
                    last_seen = max(matched_inc.last_seen_utc, t1_iso)

                    repo.update_incident(
                        incident_id,
                        last_seen_utc=last_seen,
                        corroborating_run_count=matched_inc.corroborating_run_count + 1,
                        corroborating_sensors_json=json.dumps(merged_sensors),
                        source_license_tiers_json=json.dumps(merged_tiers),
                        geom_wkb=wkb.dumps(merged_geom),
                    )
                    repo.upsert_review_event(
                        ReviewEventRecord(
                            event_id=event_id,
                            run_id=run_id,
                            incident_id=incident_id,
                            aoi_id=aoi.aoi_id,
                            detector_name=detector_name,
                            t0_utc=t0_iso,
                            t1_utc=t1_iso,
                            centroid_lon=centroid_lon,
                            centroid_lat=centroid_lat,
                            event_elev_m=event_elev_m,
                            area_m2=area_m2,
                            h3_r8=h3_r8,
                            confidence=confidence,
                            change_type_pred=change_type_pred,
                            caveat_flags_json=caveats_json,
                            correlation_status=mode,
                            correlated_at=now_iso,
                            correlation_summary_json=summary_json,
                            overpass_matches_json=overpass_json,
                            source_license_tiers_json=tiers_json,
                        )
                    )
                    if new_sensor:
                        severity: Literal["info", "warning", "critical"] = (
                            "critical" if confidence >= 0.85 else "warning"
                        )
                        repo.create_alert(
                            "change_detection",
                            severity,
                            f"Cross-sensor/orbit corroboration on incident {incident_id} ({sensor_tag})",
                            aoi_id=aoi.aoi_id,
                            incident_id=incident_id,
                            event_id=event_id,
                            details={"sensors": merged_sensors, "confidence": confidence},
                        )
                else:
                    incident_id = new_uuid7()
                    repo.create_incident(
                        IncidentRecord(
                            incident_id=incident_id,
                            aoi_id=aoi.aoi_id,
                            h3_r8=h3_r8,
                            geom_wkb=geom_bytes,
                            first_seen_utc=t1_iso,
                            last_seen_utc=t1_iso,
                            status="open",
                            corroborating_run_count=1,
                            corroborating_sensors_json=json.dumps([sensor_tag]),
                            source_license_tiers_json=tiers_json,
                            updated_at=now_iso,
                        )
                    )
                    repo.upsert_review_event(
                        ReviewEventRecord(
                            event_id=event_id,
                            run_id=run_id,
                            incident_id=incident_id,
                            aoi_id=aoi.aoi_id,
                            detector_name=detector_name,
                            t0_utc=t0_iso,
                            t1_utc=t1_iso,
                            centroid_lon=centroid_lon,
                            centroid_lat=centroid_lat,
                            event_elev_m=event_elev_m,
                            area_m2=area_m2,
                            h3_r8=h3_r8,
                            confidence=confidence,
                            change_type_pred=change_type_pred,
                            caveat_flags_json=caveats_json,
                            correlation_status=mode,
                            correlated_at=now_iso,
                            correlation_summary_json=summary_json,
                            overpass_matches_json=overpass_json,
                            source_license_tiers_json=tiers_json,
                        )
                    )
                    init_severity: Literal["info", "warning", "critical"] = (
                        "warning" if confidence >= 0.75 else "info"
                    )
                    repo.create_alert(
                        "change_detection",
                        init_severity,
                        f"New {change_type_pred} candidate detected in {aoi.slug} ({detector_name})",
                        aoi_id=aoi.aoi_id,
                        incident_id=incident_id,
                        event_id=event_id,
                        details={"sensor": sensor_tag, "confidence": confidence},
                    )

            incident_ids_col.append(incident_id)
            corr_status_col.append(mode)
            correlated_at_col.append(now_iso)
            summary_json_col.append(summary_json)
            overpass_json_col.append(overpass_json)
            caveats_json_col.append(caveats_json)
            tiers_json_col.append(tiers_json)

    for inc_id in touched_incidents:
        _refresh_incident_license_tiers(repo, aoi.aoi_id, inc_id)

    extra_cols = {
        "incident_id": pa.array(incident_ids_col, type=pa.string()),
        "correlation_status": pa.array(corr_status_col, type=pa.string()),
        "correlated_at": pa.array(correlated_at_col, type=pa.string()),
        "correlation_summary_json": pa.array(summary_json_col, type=pa.string()),
        "overpass_matches_json": pa.array(overpass_json_col, type=pa.string()),
        "caveat_flags_json": pa.array(caveats_json_col, type=pa.string()),
        "source_license_tiers_json": pa.array(tiers_json_col, type=pa.string()),
    }
    out_table = raw_table
    for col_name, col_arr in extra_cols.items():
        if col_name in out_table.column_names:
            out_table = out_table.set_column(out_table.schema.get_field_index(col_name), col_name, col_arr)
        else:
            out_table = out_table.append_column(col_name, col_arr)

    written_path = write_geoparquet_1_1(out_table, corr_path)
    repo.update_detector_run(run_id, run.status, correlated_events_uri=str(written_path))
    return written_path


def run_deferred_recorrelation(
    settings: Settings,
    repo: TerranRepository,
    *,
    now_utc: datetime | None = None,
) -> int:
    """Promote provisional events with t1_utc <= now - 24h to final correlation with overpass cache."""
    now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    cutoff_t1_utc = (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ready_events = repo.find_provisional_events_ready_for_final(cutoff_t1_utc)
    if not ready_events:
        return 0

    seen_runs: list[str] = []
    seen_set: set[str] = set()
    for ev in ready_events:
        if ev.run_id not in seen_set:
            seen_set.add(ev.run_id)
            seen_runs.append(ev.run_id)

    for run_id in seen_runs:
        correlate_detector_run(run_id, settings, repo, mode="final")
    return len(seen_runs)


def recorrelate_for_license_profile(
    settings: Settings,
    repo: TerranRepository,
    target_profile: LicenseProfile,
    *,
    aoi_slug: str | None = None,
) -> int:
    """Re-correlate runs whose outputs include license tiers disallowed by target_profile (Spec §6.5)."""
    aoi_id: str | None = None
    if aoi_slug is not None:
        aoi = repo.get_aoi_by_slug(aoi_slug)
        if aoi is None:
            raise KeyError(f"AOI not found: {aoi_slug}")
        aoi_id = aoi.aoi_id

    allowed = {str(t) for t in allowed_license_tiers(target_profile)}
    runs = repo.list_detector_runs(aoi_id=aoi_id)
    events_all = repo.list_review_events(aoi_id=aoi_id)
    events_by_run: dict[str, list[ReviewEventRecord]] = {}
    for ev in events_all:
        events_by_run.setdefault(ev.run_id, []).append(ev)

    incidents_by_id = {inc.incident_id: inc for inc in repo.list_incidents(aoi_id=aoi_id)}

    recorrelated = 0
    for run in runs:
        if not run.raw_events_uri or not Path(run.raw_events_uri).exists():
            continue
        run_events = events_by_run.get(run.run_id, [])
        tainted = False
        for ev in run_events:
            ev_tiers = set(json.loads(ev.source_license_tiers_json))
            if not ev_tiers.issubset(allowed):
                tainted = True
                break
            inc = incidents_by_id.get(ev.incident_id)
            if inc is not None and not set(json.loads(inc.source_license_tiers_json)).issubset(allowed):
                tainted = True
                break

        if not tainted and run.correlated_events_uri is not None:
            continue

        existing_mode: Literal["provisional", "final"] = (
            "final"
            if run_events and all(ev.correlation_status == "final" for ev in run_events)
            else "provisional"
        )
        correlate_detector_run(
            run.run_id,
            settings,
            repo,
            mode=existing_mode,
            license_profile=target_profile,
        )
        recorrelated += 1

    return recorrelated
