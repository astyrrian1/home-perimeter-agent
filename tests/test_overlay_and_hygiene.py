from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from home_perimeter_agent.main import PerimeterSupervisor, cli, create_app, run_config_check
from home_perimeter_agent.settings import (
    PerimeterConfig,
    PerimeterTemplatesConfig,
    Settings,
    load_perimeter_config,
    load_templates_config,
)
from home_perimeter_agent.triage.policy import (
    AnnounceAction,
    AudioAnomalyEvent,
    HouseSnapshot,
    NotifyAction,
    PersonEvent,
    PolicyToggles,
    ReviewEvent,
    evaluate_audio_anomaly,
    evaluate_person_event,
    evaluate_review,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "config" / "perimeter.example.yaml"
HYGIENE_SCRIPT = REPO_ROOT / "scripts" / "check_public_hygiene.py"


def _all_on_snapshot(*, alarm_state: str = "disarmed", quiet_hours: str = "off") -> HouseSnapshot:
    return HouseSnapshot(
        alarm_state=alarm_state,
        occupied="on",
        guest_mode="off",
        party_mode="off",
        quiet_hours=quiet_hours,
        housekeeper_timer="idle",
        garage_door="closed",
        toggles=PolicyToggles(
            notifications_enabled="on",
            garage_voice_enabled="on",
            front_yard_announce_enabled="on",
            delivery_announce_enabled="on",
            lighting_enabled="on",
            audio_sentinel_enabled="on",
        ),
    )


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)


def _run_hygiene(repo_dir: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HYGIENE_SCRIPT), *extra_args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )


def test_overlay_dir_auto_discovers_perimeter_and_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    overlay_yaml = overlay / "perimeter.yaml"
    shutil.copy(EXAMPLE_CONFIG, overlay_yaml)
    overlay_templates = overlay / "templates.toml"
    overlay_templates.write_text(
        'delivery_greeting = "Custom greeting for {carrier}."\n'
        'audio_alert_title_prefix = "Perimeter Mic"\n',
        encoding="utf-8",
    )

    monkeypatch.delenv("PERIMETER_CONFIG_PATH", raising=False)
    monkeypatch.setenv("PERIMETER_OVERLAY_DIR", str(overlay))

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.overlay_dir == overlay
    assert settings.perimeter_config_path == overlay_yaml
    assert settings.resolved_templates_path() == overlay_templates

    templates = load_templates_config(settings.resolved_templates_path())
    assert templates.delivery_greeting == "Custom greeting for {carrier}."
    assert templates.audio_alert_title_prefix == "Perimeter Mic"
    # Unset fields fall back to safe generic defaults.
    defaults = PerimeterTemplatesConfig()
    assert templates.night_deterrence_directive == defaults.night_deterrence_directive
    assert templates.critical_deterrence_directive == defaults.critical_deterrence_directive

    # Explicit PERIMETER_CONFIG_PATH takes precedence over overlay discovery.
    explicit_cfg = tmp_path / "explicit.yaml"
    shutil.copy(EXAMPLE_CONFIG, explicit_cfg)
    monkeypatch.setenv("PERIMETER_CONFIG_PATH", str(explicit_cfg))
    overridden = Settings(_env_file=None)  # type: ignore[call-arg]
    assert overridden.perimeter_config_path == explicit_cfg

    # Empty PERIMETER_OVERLAY_DIR is treated as unset.
    monkeypatch.setenv("PERIMETER_OVERLAY_DIR", "   ")
    empty_overlay = Settings(_env_file=None)  # type: ignore[call-arg]
    assert empty_overlay.overlay_dir is None
    assert empty_overlay.resolved_templates_path() is None


def test_templates_override_policy_and_supervisor(tmp_path: Path) -> None:
    cfg: PerimeterConfig = load_perimeter_config(EXAMPLE_CONFIG)
    templates_path = tmp_path / "templates.toml"
    templates_path.write_text(
        'delivery_greeting = "Please set the {carrier} parcel behind the planter."\n'
        'night_deterrence_directive = "Calm custom night warning for {display}."\n'
        'critical_deterrence_directive = "Firm custom critical warning for {display}."\n'
        'audio_alert_title_prefix = "Sound Alert"\n',
        encoding="utf-8",
    )
    tpl = load_templates_config(templates_path)

    day_snap = _all_on_snapshot(alarm_state="disarmed", quiet_hours="off")
    night_snap = _all_on_snapshot(alarm_state="armed_night", quiet_hours="on")

    # Delivery greeting override
    delivery = PersonEvent(
        event_id="ev-deliv",
        camera="front_yard",
        event_type="new",
        label="ups",
        zones=("front_yard",),
    )
    deliv_dec = evaluate_person_event(delivery, day_snap, cfg, templates=tpl)
    deliv_ann = [a for a in deliv_dec.actions if isinstance(a, AnnounceAction)]
    assert len(deliv_ann) == 1
    assert deliv_ann[0].text == "Please set the UPS parcel behind the planter."

    # Night deterrence directive override (person + L1 review)
    night_person = PersonEvent(
        event_id="ev-night",
        camera="garage",
        event_type="new",
        label="person",
        zones=("driveway",),
        dwell_seconds=2.0,
    )
    night_dec = evaluate_person_event(night_person, night_snap, cfg, templates=tpl)
    night_ann = [a for a in night_dec.actions if isinstance(a, AnnounceAction)]
    assert len(night_ann) == 1
    assert night_ann[0].directive == "Calm custom night warning for Driveway."

    l1_review = ReviewEvent(
        review_id="r1",
        camera="garage",
        event_type="new",
        threat_level=1,
        zones=("driveway",),
        event_id="e1",
    )
    l1_dec = evaluate_review(l1_review, night_snap, cfg, templates=tpl)
    l1_ann = [a for a in l1_dec.actions if isinstance(a, AnnounceAction)]
    assert len(l1_ann) == 1
    assert l1_ann[0].directive == "Calm custom night warning for Driveway."

    # Critical deterrence directive override (L2 review)
    l2_review = ReviewEvent(
        review_id="r2",
        camera="garage",
        event_type="new",
        threat_level=2,
        zones=("driveway",),
        event_id="e2",
    )
    l2_dec = evaluate_review(l2_review, day_snap, cfg, templates=tpl)
    l2_ann = [a for a in l2_dec.actions if isinstance(a, AnnounceAction)]
    assert len(l2_ann) == 1
    assert l2_ann[0].directive == "Firm custom critical warning for Driveway."

    # Audio alert title prefix override
    audio_event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check the side gate",
        duration_ms=1200,
        vad_peak=0.9,
        timestamp_iso="2026-12-30T03:00:00+00:00",
    )
    audio_dec = evaluate_audio_anomaly(audio_event, night_snap, cfg, templates=tpl)
    audio_notifs = [a for a in audio_dec.actions if isinstance(a, NotifyAction)]
    assert len(audio_notifs) == 1
    assert audio_notifs[0].title == "[Backyard Sound Alert]"

    # create_app auto-loads templates.toml from overlay_dir into supervisor
    overlay = tmp_path / "overlay_app"
    overlay.mkdir()
    shutil.copy(EXAMPLE_CONFIG, overlay / "perimeter.yaml")
    shutil.copy(templates_path, overlay / "templates.toml")
    app = create_app(settings=Settings(_env_file=None, overlay_dir=overlay))  # type: ignore[call-arg]
    supervisor: PerimeterSupervisor = app.state.supervisor
    assert supervisor.templates == tpl


def test_config_check_cli_valid_redacts_secrets_and_invalid_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    shutil.copy(EXAMPLE_CONFIG, overlay / "perimeter.yaml")
    (overlay / "templates.toml").write_text(
        'audio_alert_title_prefix = "Sidecar Alert"\n',
        encoding="utf-8",
    )

    secret_ha = "super-secret-ha-token-value-12345"
    secret_mqtt = "super-secret-mqtt-password-67890"
    secret_event = "super-secret-event-api-token-abcde"

    monkeypatch.delenv("PERIMETER_CONFIG_PATH", raising=False)
    monkeypatch.setenv("PERIMETER_OVERLAY_DIR", str(overlay))
    monkeypatch.setenv("HA_URL", "http://192.0.2.10:8123")
    monkeypatch.setenv("HA_TOKEN", secret_ha)
    monkeypatch.setenv("MQTT_HOST", "192.0.2.20")
    monkeypatch.setenv("MQTT_PASSWORD", secret_mqtt)
    monkeypatch.setenv("EVENT_API_TOKEN", secret_event)

    with pytest.raises(SystemExit) as exc_info:
        cli(["config-check"])
    assert exc_info.value.code == 0

    captured = capsys.readouterr()
    assert secret_ha not in captured.out
    assert secret_mqtt not in captured.out
    assert secret_event not in captured.out
    assert secret_ha not in captured.err
    assert secret_mqtt not in captured.err
    assert secret_event not in captured.err

    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["ha_token"] == "***REDACTED***"
    assert payload["mqtt_password"] == "***REDACTED***"
    assert payload["event_api_token"] == "***REDACTED***"
    assert payload["templates_loaded"] is True
    assert payload["audio_alert_title_prefix"] == "Sidecar Alert"
    assert payload["perimeter_config_path"] == str(overlay / "perimeter.yaml")

    # Missing config exits 1 and never leaks secrets
    bad_settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        perimeter_config_path=tmp_path / "missing.yaml",
        ha_token=secret_ha,
        mqtt_password=secret_mqtt,
        event_api_token=secret_event,
    )
    assert run_config_check(bad_settings) == 1
    bad_captured = capsys.readouterr()
    err_payload = json.loads(bad_captured.err)
    assert err_payload["ok"] is False
    assert secret_ha not in bad_captured.err
    assert secret_mqtt not in bad_captured.err
    assert secret_event not in bad_captured.err


def test_public_hygiene_checker_catches_violations_and_passes_clean(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    # Clean files (including RFC 5737 doc IP and .env.example) should pass.
    (repo / ".env.example").write_text("HA_URL=http://192.0.2.10:8123\n", encoding="utf-8")
    (repo / "README.md").write_text("Doc IP 192.0.2.55 is allowed.\n", encoding="utf-8")
    subprocess.run(["git", "add", ".env.example", "README.md"], cwd=repo, check=True)
    clean_res = _run_hygiene(repo)
    assert clean_res.returncode == 0, clean_res.stderr
    assert _run_hygiene(repo, "--staged").returncode == 0

    # Construct sensitive strings dynamically so this test file stays hygiene-clean.
    private_192 = ".".join(["192", "168", "10", "5"])
    private_10 = ".".join(["10", "0", "4", "2"])
    private_172 = ".".join(["172", "20", "1", "9"])
    local_host = ".".join(["mybox", "local"])
    gh_pat = "ghp_" + ("A" * 24)
    sk_tok = "sk-" + ("B" * 24)
    bearer_tok = "Bearer " + ("C" * 24)

    (repo / "notes.txt").write_text(
        "\n".join(
            [
                f"a={private_192}",
                f"b={private_10}",
                f"c={private_172}",
                f"d={local_host}",
                f"e={gh_pat}",
                f"f={sk_tok}",
                f"g={bearer_tok}",
                "h=custom-secret-word",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (repo / "prod.env").write_text("LOG_LEVEL=INFO\n", encoding="utf-8")
    (repo / "perimeter.yaml").write_text("cameras: {}\n", encoding="utf-8")
    (repo / "templates.toml").write_text('audio_alert_title_prefix = "Test"\n', encoding="utf-8")
    subprocess.run(
        ["git", "add", "notes.txt", "prod.env", "perimeter.yaml", "templates.toml"],
        cwd=repo,
        check=True,
    )

    denylist = tmp_path / "denylist.txt"
    denylist.write_text("# comment line\n\ncustom-secret-word\n", encoding="utf-8")

    for mode_args in (
        ("--denylist-file", str(denylist)),
        ("--staged", "--denylist-file", str(denylist)),
    ):
        bad_res = _run_hygiene(repo, *mode_args)
        assert bad_res.returncode == 1
        stderr = bad_res.stderr
        assert "rfc1918_192_168" in stderr
        assert "rfc1918_10" in stderr
        assert "rfc1918_172" in stderr
        assert "dot_local_hostname" in stderr
        assert "github_pat" in stderr
        assert "api_sk_token" in stderr
        assert "bearer_token" in stderr
        assert "denylist_line_3" in stderr
        assert "prod.env: forbidden_env_file" in stderr
        assert "perimeter.yaml: forbidden_file:perimeter.yaml" in stderr
        assert "templates.toml: forbidden_file:templates.toml" in stderr
        # Secret values themselves must not be echoed in failure output.
        assert gh_pat not in stderr
        assert sk_tok not in stderr
        assert bearer_tok not in stderr
