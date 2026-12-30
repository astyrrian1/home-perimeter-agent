# home-perimeter-agent

Standalone, loosely-coupled exterior perimeter triage, audio-anomaly, and optional VLM
license-plate sidecar.

Works **either** completely standalone (generic HTTP webhooks + static/push state + direct RTSP/snapshot URLs) **or** paired with Home Assistant, Frigate MQTT, `go2rtc`, and `home-voice-agent` through pluggable backends.

- Every automation action fails closed on missing, `off`, `unknown`, or `unavailable` states and opt-in toggles.
- Empty `private_zones` fails closed by default (`allow_whole_frame: false`) so wide or street-facing cameras never trigger accidental alerts or announcements.
- HTTP push endpoints (`/v1/events/*`, `/v1/state`) require `Authorization: Bearer <EVENT_API_TOKEN>` and fail closed with `401` if unset.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Pluggable Event Sources"]
        EV_WH["HTTP Webhook Push\nPOST /v1/events/*"]
        EV_MQ["MQTT (e.g. Frigate)\n<prefix>/reviews & /events"]
    end
    subgraph State["Pluggable State Backends"]
        ST_STATIC["Static / Push State\nPOST /v1/state"]
        ST_HA["Home Assistant WS Mirror"]
    end
    subgraph Audio["Audio Sentinel (Optional)"]
        RTSP["Any RTSP Audio Stream"] --> DSP["250 Hz Butterworth HPF\n-> Silero VAD v5 ONNX"]
        DSP --> STT["OpenAI-compatible STT\n(>= 2 words)"]
    end
    subgraph Sinks["Pluggable Action Sinks"]
        SK_WH["HTTP Webhooks / Log"]
        SK_HA["Home Assistant REST"]
        SK_VA["Voice Agent / Webhook / None"]
    end

    Ingest --> POLICY["Fail-Closed Policy Engine\n(Zones x Dwell x Arming x Toggles)"]
    State --> POLICY
    STT --> POLICY
    POLICY --> Sinks
```

## Pluggable Backends

Configure each concern independently in `perimeter.yaml`:

| Subsystem | Options | Notes |
| --- | --- | --- |
| `state.backend` | `auto` \| `home_assistant` \| `static` | `static` defaults all toggles to `"off"` and accepts live updates via `POST /v1/state`. |
| `event_source.backend` | `auto` \| `frigate_mqtt` \| `webhook` | `frigate_mqtt` supports any `mqtt_topic_prefix`; `webhook` disables MQTT completely. |
| `notifications.backend` | `auto` \| `home_assistant` \| `webhook` \| `log` | `webhook` POSTs deduplicated JSON payloads with optional `NOTIFICATION_WEBHOOK_TOKEN`. |
| `lighting.backend` | `auto` \| `home_assistant` \| `webhook` \| `log` | `webhook` POSTs JSON payloads with optional `LIGHTING_WEBHOOK_TOKEN`. |
| `voice_agent.backend` | `voice_agent` \| `webhook` \| `none` | `none` cleanly disables speech gating so audio/LPR never block without a voice server. |
| `lpr_vlm.snapshot_source` | `direct_url` \| `ha_frigate_proxy` \| `go2rtc` | `direct_url` uses `snapshot_url_template` or per-camera `lpr_vlm_snapshot_url` with optional `SNAPSHOT_AUTH_TOKEN`. |

## Fail-Closed Zone & Dwell Controls

Per camera in `cameras:`:

- `triage_enabled: false` — disable person/review alerts and speaker announcements while keeping optional LPR and/or audio sentinel active (ideal for street-facing PTZ cameras).
- `private_zones: [...]` — require event zones to intersect private property polygons.
- `allow_whole_frame: true` — explicit opt-in required when `private_zones: []` (e.g., enclosed backyard). Default is `false` (fail closed).
- `min_deterrence_dwell_seconds` — require sustained presence before firing night/armed speaker announcements (notifications and lights remain immediate).
- `announce_toggle` — map any custom `voice_zone` to `garage_voice_enabled` or `front_yard_announce_enabled`.

## Configuration & External Private Overlay

Keep site-specific configs outside this repository using `PERIMETER_OVERLAY_DIR`:

```bash
export PERIMETER_OVERLAY_DIR=/path/to/private-overlay/perimeter-agent
# Auto-discovers $PERIMETER_OVERLAY_DIR/perimeter.yaml and optional templates.toml
home-perimeter-agent config-check
```

Two starter configs are provided:
- [`config/perimeter.standalone.example.yaml`](config/perimeter.standalone.example.yaml) — zero Home Assistant, zero Frigate, zero `go2rtc`, zero `home-voice-agent`.
- [`config/perimeter.example.yaml`](config/perimeter.example.yaml) — Home Assistant + Frigate MQTT + optional `home-voice-agent` (RFC 5737 documentation IPs).
- [`config/templates.example.toml`](config/templates.example.toml) — optional announcement/directive template overrides.

Copy `.env.example` to `.env` (or `perimeter.env` for Quadlet) to supply secrets via environment variables. `home-perimeter-agent config-check` validates config and prints a redacted summary.

## Standalone HTTP Push API

All `/v1/*` endpoints require `Authorization: Bearer <EVENT_API_TOKEN>`:

- `POST /v1/events/detection` — generic object detection event (`event_id`, `camera`, `event_type`, `label`, `zones`, `dwell_seconds`, optional `license_plate`, `box`).
- `POST /v1/events/review` — threat review event (`review_id`, `camera`, `event_type`, `threat_level`, `title`, `short_summary`, `zones`, `objects`).
- `POST /v1/state` — update state when `state.backend: static` (`{"states": {"alarm_state": "armed_night", "quiet_hours": "on", "notifications_enabled": "on"}}`).

## Local Development & Hygiene Gate

```bash
uv sync --extra dev
uv run ruff format --check
uv run ruff check
uv run mypy src
uv run pytest
python3 scripts/check_public_hygiene.py
```

Pass `--denylist-file ~/.config/git-privacy-denylist.regex` to `check_public_hygiene.py` before committing to verify no personal names, hostnames, LAN IPs, or secrets are tracked or staged.

## Silero VAD v5 Asset

`assets/silero_vad_v5.onnx` is the official Silero VAD v5 ONNX model
(`https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx`).

- Expected SHA-256: `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f`
- If absent at runtime, the audio sentinel logs a clear warning and falls back cleanly without crashing the triage engine.

## Podman Quadlet (Rootless)

```bash
podman build -t localhost/home-perimeter-agent:0.1.0 .
cp quadlet/home-perimeter-agent.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user enable --now home-perimeter-agent.service
```

Health & metrics bind to loopback only:
- `GET http://127.0.0.1:8191/healthz`
- `GET http://127.0.0.1:8191/readyz`
- `GET http://127.0.0.1:8191/metrics`
