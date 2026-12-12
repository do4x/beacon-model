"""English WebSocket events and compatibility with the team plan's payloads."""

from datetime import datetime
import json

from websockets.asyncio.server import ServerConnection, broadcast
from websockets.exceptions import ConnectionClosed

from beacon.alerts import AlertEvent
from beacon.geometry import CellDensity


def build_heatmap(
    cells: tuple[CellDensity, ...],
    sequence: str,
    frame_id: int,
    video_seconds: float,
    timestamp: datetime,
    geometry_simulated: bool,
) -> dict:
    return {
        "type": "heatmap",
        "timestamp": timestamp.isoformat(),
        "estimated_total": sum(cell.count for cell in cells),
        "check_in_total_today": None,
        "layers": {
            "current": [[cell.latitude, cell.longitude, cell.density_per_m2] for cell in cells],
            "in_10_minutes": [],
            "in_20_minutes": [],
            "in_30_minutes": [],
        },
        "forecast_available": False,
        "low_confidence": [],
        "hotspots": [],
        "offline_cameras": [],
        "geometry_simulated": geometry_simulated,
        "density_unit": "people_per_square_meter",
        "source": {
            "dataset": "CroHD",
            "sequence": sequence,
            "camera_id": "demo_camera",
            "mode": "public_video_replay",
            "frame_id": frame_id,
            "video_seconds": video_seconds,
        },
        "cells": [
            {
                "cell_id": cell.cell_id,
                "estimated_count": cell.count,
                "covered_area_m2": cell.area_m2,
                "density_per_m2": cell.density_per_m2,
            }
            for cell in cells
        ],
    }


def build_alert(event: AlertEvent) -> dict:
    observation = event.observation
    reason = (
        f"Density fell to {observation.density_per_m2:.2f} people/m², at or below "
        f"the {event.threshold_per_m2:.2f} people/m² clearing threshold"
    )
    if event.state == "active":
        duration = observation.sampled_at - event.crossing.sampled_at
        reason = (
            f"Density stayed at or above {event.threshold_per_m2:.2f} people/m² "
            f"for {duration:.2f} s"
        )
    if observation.simulated:
        reason = f"[SIMULATED] {reason}"
    return {
        "type": "crowd_alert",
        "event_id": event.event_id,
        "state": event.state,
        "zone_id": observation.zone_id,
        "latitude": observation.latitude,
        "longitude": observation.longitude,
        "timestamp": observation.timestamp.isoformat(),
        "crossing_timestamp": event.crossing.timestamp.isoformat(),
        "density_per_m2": observation.density_per_m2,
        "threshold_per_m2": event.threshold_per_m2,
        "density_unit": "people_per_square_meter",
        "simulated": observation.simulated,
        "reason": reason,
    }


def team_plan_payload(payload: dict) -> dict:
    """Keep the plan's existing keys on /plan. Metadata is additive."""
    if payload["type"] == "heatmap":
        layers = payload["layers"]
        return {
            "ts": payload["timestamp"],
            "total_estimat": payload["estimated_total"],
            "checkin_total_zi": payload["check_in_total_today"],
            "straturi": {
                "acum": layers["current"],
                "peste_10": layers["in_10_minutes"],
                "peste_20": layers["in_20_minutes"],
                "peste_30": layers["in_30_minutes"],
            },
            "incredere_scazuta": payload["low_confidence"],
            "hotspots": payload["hotspots"],
            "camere_offline": payload["offline_cameras"],
            "forecast_available": payload["forecast_available"],
            "geometry_simulated": payload["geometry_simulated"],
            "density_unit": payload["density_unit"],
            "source": payload["source"],
            "cells": payload["cells"],
        }
    return {
        **payload,
        "tip": "crowd_alert",
        "ts": payload["timestamp"],
        "hotspot_id": payload["event_id"],
        "lat": payload["latitude"],
        "lon": payload["longitude"],
        "reper": payload["zone_id"],
        "densitate_max": payload["density_per_m2"],
        "cand": "acum",
        "alerta": "risc_aglomerare",
        "motiv": payload["reason"],
    }


class WebSocketPublisher:
    def __init__(self) -> None:
        self.connections: dict[str, set[ServerConnection]] = {"/": set(), "/plan": set()}
        self.latest_heatmap: dict | None = None

    async def accept(self, connection: ServerConnection) -> None:
        assert connection.request is not None
        route = connection.request.path
        if route not in self.connections:
            await connection.close(1008, "Use / or /plan")
            return
        clients = self.connections[route]
        clients.add(connection)
        try:
            if self.latest_heatmap is not None:
                await connection.send(self.encode(route, self.latest_heatmap))
            await connection.wait_closed()
        except ConnectionClosed:
            pass
        finally:
            clients.remove(connection)

    @staticmethod
    def encode(route: str, payload: dict) -> str:
        if route == "/plan":
            payload = team_plan_payload(payload)
        return json.dumps(payload, allow_nan=False, separators=(",", ":"))

    def publish(self, payload: dict) -> None:
        if payload["type"] == "heatmap":
            self.latest_heatmap = payload
        for route, clients in self.connections.items():
            if clients:
                broadcast(clients, self.encode(route, payload))
