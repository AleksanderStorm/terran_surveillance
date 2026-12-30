"""GeoArrow IPC stream serialization for AIS and ADS-B tracks (mode=points | mode=trips)."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Literal

import pyarrow as pa
import pyarrow.ipc as ipc
from shapely import wkb
from shapely.geometry import LineString, Point

from terran.geo_utils import compute_alt_msl_m

_AIS_MAX_GAP_S = 900.0  # >15 min splits AIS TripsLayer segment
_ADSB_MAX_GAP_S = 120.0  # >2 min splits ADS-B TripsLayer segment
_MAX_SPATIAL_JUMP_M = 50_000.0  # >50 km splits any trajectory segment

_GEOARROW_WKB_FIELD = pa.field(
    "geometry",
    pa.binary(),
    nullable=False,
    metadata={b"ARROW:extension:name": b"geoarrow.wkb"},
)


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    earth_r_m = 6_371_000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * earth_r_m * math.asin(min(1.0, math.sqrt(a)))


def _ts_to_epoch_s(val: Any) -> float:
    if isinstance(val, datetime):
        dt = val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
        return dt.timestamp()
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    dt = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _serialize_arrow_stream(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def _points_schema(domain: Literal["ais", "adsb"]) -> pa.Schema:
    if domain == "ais":
        return pa.schema(
            [
                pa.field("entity_id", pa.string(), nullable=False),
                pa.field("mmsi", pa.int64(), nullable=False),
                pa.field("vessel_name", pa.string(), nullable=True),
                pa.field("ship_type_code", pa.int16(), nullable=True),
                pa.field("ais_class", pa.string(), nullable=False),
                pa.field("lon", pa.float64(), nullable=False),
                pa.field("lat", pa.float64(), nullable=False),
                pa.field("sog_mps", pa.float32(), nullable=True),
                pa.field("cog_deg", pa.float32(), nullable=True),
                pa.field("heading_deg", pa.float32(), nullable=True),
                pa.field("length_m", pa.float32(), nullable=True),
                pa.field("source_adapter", pa.string(), nullable=False),
                pa.field("license_tier", pa.string(), nullable=False),
                pa.field("gnss_anomaly_flag", pa.bool_(), nullable=False),
                pa.field("t_rel_s", pa.float32(), nullable=False),
                pa.field("alt_msl_m", pa.float32(), nullable=False),
                _GEOARROW_WKB_FIELD,
            ]
        )
    return pa.schema(
        [
            pa.field("entity_id", pa.string(), nullable=False),
            pa.field("icao24", pa.string(), nullable=False),
            pa.field("callsign", pa.string(), nullable=True),
            pa.field("registration", pa.string(), nullable=True),
            pa.field("aircraft_type", pa.string(), nullable=True),
            pa.field("category", pa.string(), nullable=True),
            pa.field("lon", pa.float64(), nullable=False),
            pa.field("lat", pa.float64(), nullable=False),
            pa.field("on_ground", pa.bool_(), nullable=False),
            pa.field("gs_mps", pa.float32(), nullable=True),
            pa.field("track_deg", pa.float32(), nullable=True),
            pa.field("nic", pa.int16(), nullable=True),
            pa.field("is_military_hint", pa.bool_(), nullable=False),
            pa.field("source_adapter", pa.string(), nullable=False),
            pa.field("license_tier", pa.string(), nullable=False),
            pa.field("gnss_anomaly_flag", pa.bool_(), nullable=False),
            pa.field("t_rel_s", pa.float32(), nullable=False),
            pa.field("alt_msl_m", pa.float32(), nullable=False),
            _GEOARROW_WKB_FIELD,
        ]
    )


def _trips_schema(domain: Literal["ais", "adsb"]) -> pa.Schema:
    if domain == "ais":
        return pa.schema(
            [
                pa.field("entity_id", pa.string(), nullable=False),
                pa.field("segment_index", pa.int32(), nullable=False),
                pa.field("mmsi", pa.int64(), nullable=False),
                pa.field("vessel_name", pa.string(), nullable=True),
                pa.field("ship_type_code", pa.int16(), nullable=True),
                pa.field("source_adapter", pa.string(), nullable=False),
                pa.field("license_tier", pa.string(), nullable=False),
                pa.field("t_rel_s", pa.list_(pa.float32()), nullable=False),
                _GEOARROW_WKB_FIELD,
            ]
        )
    return pa.schema(
        [
            pa.field("entity_id", pa.string(), nullable=False),
            pa.field("segment_index", pa.int32(), nullable=False),
            pa.field("icao24", pa.string(), nullable=False),
            pa.field("callsign", pa.string(), nullable=True),
            pa.field("aircraft_type", pa.string(), nullable=True),
            pa.field("category", pa.string(), nullable=True),
            pa.field("is_military_hint", pa.bool_(), nullable=False),
            pa.field("source_adapter", pa.string(), nullable=False),
            pa.field("license_tier", pa.string(), nullable=False),
            pa.field("t_rel_s", pa.list_(pa.float32()), nullable=False),
            _GEOARROW_WKB_FIELD,
        ]
    )


def _build_points_table(
    rows: list[dict[str, Any]],
    domain: Literal["ais", "adsb"],
    window_start_s: float,
    geoid_undulation_m: float,
) -> pa.Table:
    schema = _points_schema(domain)
    cols: dict[str, list[Any]] = {f.name: [] for f in schema}
    key_col = "mmsi" if domain == "ais" else "icao24"
    ordered_rows = sorted(rows, key=lambda r: (_ts_to_epoch_s(r["ts_utc"]), str(r[key_col])))

    for row in ordered_rows:
        lon = float(row["lon"])
        lat = float(row["lat"])
        ts_s = _ts_to_epoch_s(row["ts_utc"])
        t_rel = float(ts_s - window_start_s)
        alt_msl = (
            0.0
            if domain == "ais"
            else compute_alt_msl_m(row.get("alt_geom_m"), row.get("alt_baro_m"), geoid_undulation_m)
        )

        if domain == "ais":
            mmsi = int(row["mmsi"])
            cols["entity_id"].append(str(mmsi))
            cols["mmsi"].append(mmsi)
            cols["vessel_name"].append(row.get("vessel_name"))
            cols["ship_type_code"].append(row.get("ship_type_code"))
            cols["ais_class"].append(str(row.get("ais_class") or "UNKNOWN"))
            cols["sog_mps"].append(row.get("sog_mps"))
            cols["cog_deg"].append(row.get("cog_deg"))
            cols["heading_deg"].append(row.get("heading_deg"))
            cols["length_m"].append(row.get("length_m"))
        else:
            icao24 = str(row["icao24"])
            cols["entity_id"].append(icao24)
            cols["icao24"].append(icao24)
            cols["callsign"].append(row.get("callsign"))
            cols["registration"].append(row.get("registration"))
            cols["aircraft_type"].append(row.get("aircraft_type"))
            cols["category"].append(row.get("category"))
            cols["on_ground"].append(bool(row.get("on_ground", False)))
            cols["gs_mps"].append(row.get("gs_mps"))
            cols["track_deg"].append(row.get("track_deg"))
            cols["nic"].append(row.get("nic"))
            cols["is_military_hint"].append(bool(row.get("is_military_hint", False)))

        cols["lon"].append(lon)
        cols["lat"].append(lat)
        cols["source_adapter"].append(str(row["source_adapter"]))
        cols["license_tier"].append(str(row["license_tier"]))
        cols["gnss_anomaly_flag"].append(bool(row.get("gnss_anomaly_flag", False)))
        cols["t_rel_s"].append(t_rel)
        cols["alt_msl_m"].append(alt_msl)
        cols["geometry"].append(wkb.dumps(Point(lon, lat)))

    return pa.table(
        {f.name: pa.array(cols[f.name], type=f.type) for f in schema},
        schema=schema,
    )


def _build_trips_table(
    rows: list[dict[str, Any]],
    domain: Literal["ais", "adsb"],
    window_start_s: float,
    geoid_undulation_m: float,
) -> pa.Table:
    schema = _trips_schema(domain)
    cols: dict[str, list[Any]] = {f.name: [] for f in schema}
    max_gap_s = _AIS_MAX_GAP_S if domain == "ais" else _ADSB_MAX_GAP_S
    key_col = "mmsi" if domain == "ais" else "icao24"

    grouped: dict[Any, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    for row in rows:
        grouped[row[key_col]].append((_ts_to_epoch_s(row["ts_utc"]), row))

    for entity_key in sorted(grouped.keys(), key=str):
        pts = sorted(grouped[entity_key], key=lambda item: item[0])
        segments: list[list[tuple[float, dict[str, Any]]]] = []
        current: list[tuple[float, dict[str, Any]]] = []

        for ts_s, row in pts:
            if not current:
                current = [(ts_s, row)]
                continue
            prev_ts_s, prev_row = current[-1]
            dt_s = ts_s - prev_ts_s
            jump_m = _haversine_m(
                float(prev_row["lon"]),
                float(prev_row["lat"]),
                float(row["lon"]),
                float(row["lat"]),
            )
            if dt_s > max_gap_s or jump_m > _MAX_SPATIAL_JUMP_M:
                segments.append(current)
                current = [(ts_s, row)]
            else:
                current.append((ts_s, row))
        if current:
            segments.append(current)

        for seg_idx, seg in enumerate(segments):
            coords_3d: list[tuple[float, float, float]] = []
            t_rels: list[float] = []
            for ts_s, row in seg:
                lon = float(row["lon"])
                lat = float(row["lat"])
                alt_msl = (
                    0.0
                    if domain == "ais"
                    else compute_alt_msl_m(row.get("alt_geom_m"), row.get("alt_baro_m"), geoid_undulation_m)
                )
                coords_3d.append((lon, lat, float(alt_msl)))
                t_rels.append(float(ts_s - window_start_s))

            # LineStringZ requires >= 2 coordinates; duplicate singleton segments so Deck.gl TripsLayer renders cleanly.
            if len(coords_3d) == 1:
                coords_3d.append(coords_3d[0])
                t_rels.append(t_rels[0])

            rep = seg[-1][1]
            if domain == "ais":
                mmsi = int(entity_key)
                cols["entity_id"].append(str(mmsi))
                cols["mmsi"].append(mmsi)
                cols["vessel_name"].append(rep.get("vessel_name"))
                cols["ship_type_code"].append(rep.get("ship_type_code"))
            else:
                icao24 = str(entity_key)
                cols["entity_id"].append(icao24)
                cols["icao24"].append(icao24)
                cols["callsign"].append(rep.get("callsign"))
                cols["aircraft_type"].append(rep.get("aircraft_type"))
                cols["category"].append(rep.get("category"))
                cols["is_military_hint"].append(bool(rep.get("is_military_hint", False)))

            cols["segment_index"].append(seg_idx)
            cols["source_adapter"].append(str(rep["source_adapter"]))
            cols["license_tier"].append(str(rep["license_tier"]))
            cols["t_rel_s"].append(t_rels)
            cols["geometry"].append(wkb.dumps(LineString(coords_3d)))

    return pa.table(
        {f.name: pa.array(cols[f.name], type=f.type) for f in schema},
        schema=schema,
    )


def build_tracks_arrow_ipc(
    table: pa.Table,
    domain: Literal["ais", "adsb"],
    mode: Literal["points", "trips"],
    *,
    window_start_s: float,
    geoid_undulation_m: float,
) -> bytes:
    """Serialize normalized track rows into an Arrow IPC stream for Deck.gl points or TripsLayer."""
    if domain not in ("ais", "adsb"):
        raise ValueError(f"Unsupported track domain: {domain!r}")
    if mode not in ("points", "trips"):
        raise ValueError(f"Unsupported Arrow tracks mode: {mode!r}")

    rows = table.to_pylist()
    if mode == "points":
        out_table = _build_points_table(rows, domain, window_start_s, geoid_undulation_m)
    else:
        out_table = _build_trips_table(rows, domain, window_start_s, geoid_undulation_m)
    return _serialize_arrow_stream(out_table)
