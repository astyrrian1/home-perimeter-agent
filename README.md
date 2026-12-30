# home-perimeter-agent

Standalone exterior perimeter triage and audio-anomaly sidecar, strictly decoupled from
`home-voice-agent`.

- Talks only over documented boundaries:
  - `home-voice-agent` OpenAPI (`http://127.0.0.1:8189`, `Authorization: Bearer <EVENT_API_TOKEN>`)
  - Granite Speech STT (`http://127.0.0.1:13320/v1/audio/transcriptions`, loopback)
  - MQTT broker (`frigate/reviews`, `frigate/events`, `perimeter/audio/<cam>`, HA Discovery)
  - `go2rtc` RTSP camera audio streams
  - Home Assistant WebSocket state mirror + REST notification/light/PTZ services
- Every automation action fails closed on missing, `off`, `unknown`, or `unavailable` Home
  Assistant states and opt-in toggles.

## Architecture

```mermaid
flowchart LR
    FR["Frigate NVR\n(frigate/reviews & events)"] --> M1["Triage & Policy Engine\n(L0/L1/L2 x Arming x Toggles)"]
    GO2["go2rtc RTSP Audio"] --> DSP["250 Hz Butterworth HPF\n-> Silero VAD v5 ONNX"]
    DSP --> GATE["Quiet/Armed Gate\n-> Granite STT (>= 2 words)"]
    GATE --> M1
    GATE --> MQTT["MQTT perimeter/audio/<cam>\n+ HA Discovery"]
    HA["Home Assistant\n(WS Mirror / REST Actions)"] <--> M1
    M1 --> VA["home-voice-agent\n(:8189 OpenAPI)"]
```

## Configuration

1. Copy `config/perimeter.example.yaml` to `config/perimeter.yaml` (gitignored; the default
   `PERIMETER_CONFIG_PATH`) and fill in your hosts, entity IDs, and camera RTSP URLs. RFC 5737
   placeholder addresses are used in the example config:
   - Home Assistant example: `http://192.0.2.10:8123`
   - MQTT broker example: `192.0.2.20:1883`
   - `go2rtc` example: `rtsp://198.51.100.10:8554/<stream>`
2. Copy `.env.example` to `.env` (local dev) or `perimeter.env` (Quadlet, gitignored) and provide
   secrets via environment variables:
   - `HA_URL` (e.g. `http://192.0.2.10:8123`)
   - `HA_TOKEN`
   - `MQTT_HOST` (e.g. `192.0.2.20`)
   - `MQTT_PORT` (`1883`)
   - `MQTT_USERNAME` / `MQTT_PASSWORD` (optional)
   - `EVENT_API_TOKEN` (Bearer token for `home-voice-agent`)
   - `PERIMETER_CONFIG_PATH` (default: `config/perimeter.yaml`; startup fails clearly if missing)
   - `LISTEN_HOST` (`127.0.0.1`), `LISTEN_PORT` (`8191`)

## Local Development

```bash
uv sync --extra dev
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

## Silero VAD v5 Asset

`assets/silero_vad_v5.onnx` is the official Silero VAD v5 ONNX model
(`https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx`).

- Expected SHA-256: `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f`
- If absent at runtime, the audio sentinel logs a clear warning/error and falls back cleanly
  without crashing the triage engine.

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
