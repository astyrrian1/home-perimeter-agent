from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..ha_client import (
    EntityStateStore,
    is_strictly_armed_secure,
    is_strictly_closed,
    is_strictly_disarmed,
    is_strictly_off,
    is_strictly_on,
    is_strictly_open,
    normalize_state,
)
from ..settings import CameraConfig, PerimeterConfig, PerimeterTemplatesConfig
from ..voice_agent_client import AnnounceMode, AnnounceTone, IfBusyMode

Priority = Literal["normal", "high", "critical"]

_DEFAULT_TEMPLATES = PerimeterTemplatesConfig()


class _SafeFormatDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _render_template(template: str, **values: str) -> str:
    return template.format_map(_SafeFormatDict(values))


@dataclass(frozen=True)
class PolicyToggles:
    """Raw HA toggle states — every toggle fails closed unless strictly 'on'."""

    notifications_enabled: str | None = None
    garage_voice_enabled: str | None = None
    front_yard_announce_enabled: str | None = None
    delivery_announce_enabled: str | None = None
    lighting_enabled: str | None = None
    audio_sentinel_enabled: str | None = None

    @classmethod
    def from_store(cls, store: EntityStateStore, cfg: PerimeterConfig) -> PolicyToggles:
        t = cfg.house.toggles
        return cls(
            notifications_enabled=store.raw(t.notifications_enabled),
            garage_voice_enabled=store.raw(t.garage_voice_enabled),
            front_yard_announce_enabled=store.raw(t.front_yard_announce_enabled),
            delivery_announce_enabled=store.raw(t.delivery_announce_enabled),
            lighting_enabled=store.raw(t.lighting_enabled),
            audio_sentinel_enabled=store.raw(t.audio_sentinel_enabled),
        )

    def can_notify(self) -> bool:
        return is_strictly_on(self.notifications_enabled)

    def can_garage_voice(self) -> bool:
        return is_strictly_on(self.garage_voice_enabled)

    def can_front_yard_announce(self) -> bool:
        return is_strictly_on(self.front_yard_announce_enabled)

    def can_delivery_announce(self) -> bool:
        return is_strictly_on(self.delivery_announce_enabled)

    def can_control_lights(self) -> bool:
        return is_strictly_on(self.lighting_enabled)

    def can_audio_sentinel(self) -> bool:
        return is_strictly_on(self.audio_sentinel_enabled)

    def can_announce_zone(self, zone_id: str, cfg: PerimeterConfig) -> bool:
        key = cfg.zone_toggle_key(zone_id)
        if key == "garage_voice_enabled":
            return self.can_garage_voice()
        return self.can_front_yard_announce()

    def is_toggle_enabled(self, toggle_name: str) -> bool:
        mapping = {
            "notifications_enabled": self.can_notify(),
            "garage_voice_enabled": self.can_garage_voice(),
            "front_yard_announce_enabled": self.can_front_yard_announce(),
            "delivery_announce_enabled": self.can_delivery_announce(),
            "lighting_enabled": self.can_control_lights(),
            "audio_sentinel_enabled": self.can_audio_sentinel(),
        }
        return mapping.get(toggle_name, False)


@dataclass(frozen=True)
class HouseSnapshot:
    """Raw Home Assistant state snapshot evaluated fail-closed by policy."""

    alarm_state: str | None = None
    occupied: str | None = None
    guest_mode: str | None = None
    party_mode: str | None = None
    quiet_hours: str | None = None
    housekeeper_timer: str | None = None
    garage_door: str | None = None
    secondary_garage_door: str | None = None
    front_gate: str | None = None
    toggles: PolicyToggles = field(default_factory=PolicyToggles)

    @classmethod
    def from_store(cls, store: EntityStateStore, cfg: PerimeterConfig) -> HouseSnapshot:
        h = cfg.house
        return cls(
            alarm_state=store.raw(h.alarm_entity),
            occupied=store.raw(h.occupied_entity),
            guest_mode=store.raw(h.guest_mode_entity),
            party_mode=store.raw(h.party_mode_entity),
            quiet_hours=store.raw(h.quiet_hours_entity),
            housekeeper_timer=store.raw(h.housekeeper_timer_entity),
            garage_door=store.raw(h.garage_door_entity),
            secondary_garage_door=store.raw(h.secondary_garage_door_entity),
            front_gate=store.raw(h.front_gate_entity),
            toggles=PolicyToggles.from_store(store, cfg),
        )

    @property
    def is_armed_secure(self) -> bool:
        return is_strictly_armed_secure(self.alarm_state)

    @property
    def is_disarmed(self) -> bool:
        return is_strictly_disarmed(self.alarm_state)

    @property
    def is_quiet_hours(self) -> bool:
        return is_strictly_on(self.quiet_hours)

    @property
    def is_daytime_known(self) -> bool:
        return is_strictly_off(self.quiet_hours)

    @property
    def is_guest_mode_off(self) -> bool:
        return is_strictly_off(self.guest_mode)

    @property
    def is_party_mode_off(self) -> bool:
        return is_strictly_off(self.party_mode)

    @property
    def is_housekeeper_idle(self) -> bool:
        return normalize_state(self.housekeeper_timer) == "idle"

    @property
    def is_garage_door_closed(self) -> bool:
        if not is_strictly_closed(self.garage_door):
            return False
        if self.secondary_garage_door is not None:
            return is_strictly_closed(self.secondary_garage_door)
        return True

    @property
    def is_garage_door_open(self) -> bool:
        primary_open = (
            is_strictly_open(self.garage_door) or normalize_state(self.garage_door) == "opening"
        )
        if primary_open:
            return True
        if self.secondary_garage_door is not None:
            return (
                is_strictly_open(self.secondary_garage_door)
                or normalize_state(self.secondary_garage_door) == "opening"
            )
        return False

    @property
    def is_secure_or_quiet(self) -> bool:
        return self.is_armed_secure or self.is_quiet_hours

    def can_start_daytime_duplex(self) -> bool:
        """Strictly fail-closed gate for initiating an unprompted daytime duplex session."""
        return (
            self.is_disarmed
            and self.is_daytime_known
            and self.is_guest_mode_off
            and self.is_party_mode_off
            and self.is_housekeeper_idle
            and self.is_garage_door_closed
        )

    def format_context_note(self) -> str:
        alarm = normalize_state(self.alarm_state) or "unknown"
        occ = normalize_state(self.occupied) or "unknown"
        quiet = "on" if self.is_quiet_hours else ("off" if self.is_daytime_known else "unknown")
        guest = normalize_state(self.guest_mode) or "unknown"
        party = normalize_state(self.party_mode) or "unknown"
        garage = normalize_state(self.garage_door) or "unknown"
        parts = [
            f"alarm={alarm}",
            f"occupied={occ}",
            f"quiet_hours={quiet}",
            f"guest_mode={guest}",
            f"party_mode={party}",
            f"garage_door={garage}",
        ]
        if self.secondary_garage_door is not None:
            parts.append(
                f"secondary_garage_door={normalize_state(self.secondary_garage_door) or 'unknown'}"
            )
        if self.front_gate is not None:
            parts.append(f"front_gate={normalize_state(self.front_gate) or 'unknown'}")
        return "; ".join(parts)


@dataclass(frozen=True)
class ReviewEvent:
    review_id: str
    camera: str
    event_type: Literal["new", "update", "end"]
    threat_level: int
    title: str = ""
    short_summary: str = ""
    scene: str = ""
    confidence: float | None = None
    zones: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    event_id: str = ""
    severity: str = "alert"


@dataclass(frozen=True)
class PersonEvent:
    event_id: str
    camera: str
    event_type: Literal["new", "update", "end"]
    label: str = "person"
    zones: tuple[str, ...] = ()
    dwell_seconds: float = 0.0
    recognized_face: str | None = None
    license_plate: str | None = None
    license_plate_score: float | None = None
    license_plate_box: tuple[float, float, float, float] | None = None
    license_plate_box_score: float | None = None
    license_plate_box_from_snapshot: bool = False
    snapshot_frame_time: float | None = None
    box: tuple[float, float, float, float] | None = None
    stationary: bool = False


@dataclass(frozen=True)
class AudioAnomalyEvent:
    camera: str
    transcript: str
    duration_ms: int
    vad_peak: float
    timestamp_iso: str
    snapshot_url: str | None = None
    speech_ms: int | None = None


@dataclass(frozen=True)
class StartVoiceSessionAction:
    zone_id: str
    event_id: str
    trigger_reason: str
    context: str = ""


@dataclass(frozen=True)
class StopVoiceSessionAction:
    session_id: str
    reason: str


@dataclass(frozen=True)
class AnnounceAction:
    zone_id: str
    mode: AnnounceMode
    text: str = ""
    directive: str = ""
    tone: AnnounceTone = "neutral"
    include_snapshot: bool = False
    context: str = ""
    if_busy: IfBusyMode = "skip"
    event_id: str | None = None
    required_toggle: (
        Literal[
            "garage_voice_enabled",
            "front_yard_announce_enabled",
            "delivery_announce_enabled",
        ]
        | None
    ) = None


@dataclass(frozen=True)
class NotifyAction:
    tag: str
    title: str
    message: str
    priority: Priority
    channels: tuple[Literal["mobile", "signal"], ...]
    camera: str
    event_id: str = ""
    snapshot_url: str | None = None
    clip_url: str | None = None
    required_toggle: Literal["audio_sentinel_enabled"] | None = None


@dataclass(frozen=True)
class LightAction:
    entity_ids: tuple[str, ...] = ()
    area_id: str | None = None
    warm_leds_switch: str | None = None
    brightness_pct: int | None = 100
    required_toggle: Literal["audio_sentinel_enabled"] | None = None


@dataclass(frozen=True)
class SetContextAction:
    key: str
    note: str
    ttl_seconds: float | None = None


PolicyAction = (
    StartVoiceSessionAction
    | StopVoiceSessionAction
    | AnnounceAction
    | NotifyAction
    | LightAction
    | SetContextAction
)


@dataclass(frozen=True)
class PolicyDecision:
    actions: tuple[PolicyAction, ...] = ()
    reason: str = ""
    suppressed: bool = False


def _zone_matches_camera(event_zones: tuple[str, ...], cam: CameraConfig) -> bool:
    if not cam.private_zones:
        return cam.allow_whole_frame
    if not event_zones:
        return False
    allowed = {z.lower() for z in cam.private_zones}
    return any(z.lower() in allowed for z in event_zones)


def _resolve_announce_zone(
    cam: CameraConfig,
    *,
    allow_spillover: bool,
) -> str | None:
    if cam.has_speaker and cam.voice_zone:
        return cam.voice_zone
    if allow_spillover and cam.spillover_zone:
        return cam.spillover_zone
    return None


def _is_delivery_label(label: str, cfg: PerimeterConfig) -> bool:
    return label.strip().lower() in {item.strip().lower() for item in cfg.delivery_labels}


def evaluate_review(
    event: ReviewEvent,
    snapshot: HouseSnapshot,
    cfg: PerimeterConfig,
    *,
    templates: PerimeterTemplatesConfig | None = None,
) -> PolicyDecision:
    """Route Frigate 0.18 review.genai L0/L1/L2 events deterministically."""
    tpl = templates or _DEFAULT_TEMPLATES
    cam = cfg.cameras.get(event.camera)
    if cam is None:
        return PolicyDecision(reason="unknown_camera", suppressed=True)
    if not cam.triage_enabled:
        return PolicyDecision(reason="triage_disabled", suppressed=True)

    # Fail closed when private_zones are configured and event.zones is empty or disjoint.
    if not _zone_matches_camera(event.zones, cam):
        return PolicyDecision(reason="outside_private_zones", suppressed=True)

    proxy_base = cfg.notifications.frigate_proxy_base.strip().rstrip("/")
    snap_url = (
        f"{proxy_base}/{event.event_id}/snapshot.jpg" if (proxy_base and event.event_id) else None
    )
    clip_url = (
        f"{proxy_base}/{event.event_id}/clip.mp4" if (proxy_base and event.event_id) else None
    )
    display = cam.display_name
    tag = (
        f"perimeter-person-{event.event_id}"
        if (event.threat_level == 1 and event.event_id)
        else (
            f"perimeter-critical-{event.event_id or event.review_id}"
            if event.threat_level >= 2
            else f"perimeter-rev-{event.review_id}"
        )
    )
    actions: list[PolicyAction] = []

    if event.threat_level <= 0:
        if (
            event.camera in cfg.notifications.include_package_l0_cameras
            and "package" in {o.lower() for o in event.objects}
            and snapshot.toggles.can_notify()
        ):
            actions.append(
                NotifyAction(
                    tag=tag,
                    title=f"[{display}] Package detected",
                    message=event.short_summary or event.title or "Package detected.",
                    priority="normal",
                    channels=("mobile",),
                    camera=event.camera,
                    event_id=event.event_id,
                    snapshot_url=snap_url,
                    clip_url=clip_url,
                )
            )
            return PolicyDecision(actions=tuple(actions), reason="l0_package_notice")
        return PolicyDecision(reason="l0_suppressed", suppressed=True)

    # Ignore review end updates for L1/L2 deterrence so departing visitors are not re-announced.
    if event.event_type == "end":
        return PolicyDecision(reason="l1_l2_end_ignored", suppressed=True)

    if event.threat_level == 1:
        title = event.title or f"Suspicious activity ({display})"
        message = event.short_summary or event.scene or title
        if snapshot.toggles.can_notify():
            actions.append(
                NotifyAction(
                    tag=tag,
                    title=f"[{display}] {title}",
                    message=message,
                    priority="high",
                    channels=("mobile", "signal"),
                    camera=event.camera,
                    event_id=event.event_id,
                    snapshot_url=snap_url,
                    clip_url=clip_url,
                )
            )
        allow_spillover = cam.spillover_on_night_or_armed and snapshot.is_secure_or_quiet
        target_zone = _resolve_announce_zone(cam, allow_spillover=allow_spillover)
        if (
            target_zone
            and snapshot.is_secure_or_quiet
            and snapshot.toggles.can_announce_zone(target_zone, cfg)
        ):
            actions.append(
                AnnounceAction(
                    zone_id=target_zone,
                    mode="styled",
                    directive=_render_template(tpl.night_deterrence_directive, display=display),
                    tone="firm",
                    include_snapshot=True,
                    context=message[:300],
                    if_busy="skip",
                    event_id=event.review_id,
                )
            )
        if (
            snapshot.toggles.can_control_lights()
            and snapshot.is_secure_or_quiet
            and cam.exterior_light_entity
        ):
            actions.append(LightAction(entity_ids=(cam.exterior_light_entity,)))
        if not actions:
            return PolicyDecision(reason="l1_all_toggles_off", suppressed=True)
        return PolicyDecision(actions=tuple(actions), reason="l1_suspicious")

    # Threat level >= 2: critical threat
    title = event.title or f"CRITICAL threat ({display})"
    message = event.short_summary or event.scene or title
    if snapshot.toggles.can_notify():
        actions.append(
            NotifyAction(
                tag=tag,
                title=f"[CRITICAL - {display}] {title}",
                message=message,
                priority="critical",
                channels=("mobile", "signal"),
                camera=event.camera,
                event_id=event.event_id,
                snapshot_url=snap_url,
                clip_url=clip_url,
            )
        )
    target_zone = _resolve_announce_zone(cam, allow_spillover=True)
    if target_zone and snapshot.toggles.can_announce_zone(target_zone, cfg):
        actions.append(
            AnnounceAction(
                zone_id=target_zone,
                mode="styled",
                directive=_render_template(tpl.critical_deterrence_directive, display=display),
                tone="firm",
                include_snapshot=True,
                context=message[:300],
                if_busy="skip",
                event_id=event.review_id,
            )
        )
    if snapshot.toggles.can_control_lights():
        actions.append(
            LightAction(
                area_id=cfg.house.exterior_lights_area_id,
                warm_leds_switch=cfg.house.warm_leds_switch_entity,
                brightness_pct=100,
            )
        )
    if not actions:
        return PolicyDecision(reason="l2_all_toggles_off", suppressed=True)
    return PolicyDecision(actions=tuple(actions), reason="l2_critical")


def evaluate_person_event(
    event: PersonEvent,
    snapshot: HouseSnapshot,
    cfg: PerimeterConfig,
    *,
    active_session_id: str | None = None,
    active_voice_zone: str | None = None,
    arrival_context: str = "",
    templates: PerimeterTemplatesConfig | None = None,
) -> PolicyDecision:
    """Route low-latency Frigate person/delivery/vehicle events."""
    tpl = templates or _DEFAULT_TEMPLATES
    cam = cfg.cameras.get(event.camera)
    if cam is None:
        return PolicyDecision(reason="unknown_camera", suppressed=True)

    # Departure cleanly stops an active voice session for this camera's zone.
    if event.event_type == "end":
        if (
            active_session_id
            and cam.voice_zone
            and active_voice_zone == cam.voice_zone
            and event.label.lower() == "person"
        ):
            return PolicyDecision(
                actions=(
                    StopVoiceSessionAction(session_id=active_session_id, reason="person_departed"),
                ),
                reason="person_departed_stop_session",
            )
        return PolicyDecision(reason="event_end_noop", suppressed=True)

    if not cam.triage_enabled:
        return PolicyDecision(reason="triage_disabled", suppressed=True)

    # Vehicle / arrival cross-camera context note (e.g., driveway_side LPR or carrier).
    label_lower = event.label.strip().lower()
    if cam.arrival_context_source and label_lower in {
        "car",
        "amazon",
        "ups",
        "fedex",
        "usps",
    }:
        if not snapshot.toggles.can_garage_voice():
            return PolicyDecision(reason="arrival_context_toggle_off", suppressed=True)
        if not _zone_matches_camera(event.zones, cam):
            return PolicyDecision(reason="outside_private_zones", suppressed=True)
        detail = f"{label_lower} entered driveway ({cam.display_name})"
        if event.license_plate:
            detail += f" plate={event.license_plate}"
        return PolicyDecision(
            actions=(
                SetContextAction(
                    key="driveway_arrival",
                    note=detail,
                    ttl_seconds=cfg.voice_agent.context_arrival_ttl_seconds,
                ),
            ),
            reason="arrival_context_updated",
        )

    if not _zone_matches_camera(event.zones, cam):
        return PolicyDecision(reason="outside_private_zones", suppressed=True)

    actions: list[PolicyAction] = []

    # Daytime recognized delivery courtesy announcement (strictly opt-in).
    if _is_delivery_label(label_lower, cfg):
        if (
            cam.has_speaker
            and cam.voice_zone
            and snapshot.toggles.can_delivery_announce()
            and snapshot.is_disarmed
            and snapshot.is_daytime_known
            and snapshot.is_guest_mode_off
            and snapshot.is_party_mode_off
        ):
            carrier = event.label.upper()
            actions.append(
                AnnounceAction(
                    zone_id=cam.voice_zone,
                    mode="verbatim",
                    text=_render_template(tpl.delivery_greeting, carrier=carrier),
                    tone="friendly",
                    if_busy="skip",
                    event_id=event.event_id,
                    required_toggle="delivery_announce_enabled",
                )
            )
            return PolicyDecision(actions=tuple(actions), reason="daytime_delivery_announce")
        return PolicyDecision(reason="delivery_announce_gated", suppressed=True)

    if label_lower != "person":
        return PolicyDecision(reason="non_person_ignored", suppressed=True)

    if cfg.is_recognized_resident(event.recognized_face):
        return PolicyDecision(reason="recognized_resident", suppressed=True)

    # Night / quiet_hours / armed_away / armed_night unidentified person.
    if snapshot.is_secure_or_quiet:
        target_zone = _resolve_announce_zone(
            cam,
            allow_spillover=cam.spillover_on_night_or_armed,
        )
        if (
            target_zone
            and snapshot.toggles.can_announce_zone(target_zone, cfg)
            and event.dwell_seconds >= cam.min_deterrence_dwell_seconds
        ):
            actions.append(
                AnnounceAction(
                    zone_id=target_zone,
                    mode="styled",
                    directive=_render_template(
                        tpl.night_deterrence_directive, display=cam.display_name
                    ),
                    tone="firm",
                    include_snapshot=True,
                    context=f"Unidentified person at {cam.display_name} during quiet/armed window",
                    if_busy="skip",
                    event_id=event.event_id,
                )
            )
        if snapshot.toggles.can_control_lights() and cam.exterior_light_entity:
            actions.append(LightAction(entity_ids=(cam.exterior_light_entity,)))
        if snapshot.toggles.can_notify():
            proxy_base = cfg.notifications.frigate_proxy_base.strip().rstrip("/")
            snap_url = (
                f"{proxy_base}/{event.event_id}/snapshot.jpg"
                if (proxy_base and event.event_id)
                else None
            )
            clip_url = (
                f"{proxy_base}/{event.event_id}/clip.mp4"
                if (proxy_base and event.event_id)
                else None
            )
            actions.append(
                NotifyAction(
                    tag=f"perimeter-person-{event.event_id}",
                    title=f"[{cam.display_name}] Unidentified person",
                    message=(
                        f"Unidentified person detected in {cam.display_name} "
                        "during quiet/armed hours."
                    ),
                    priority="high",
                    channels=("mobile", "signal"),
                    camera=event.camera,
                    event_id=event.event_id,
                    snapshot_url=snap_url,
                    clip_url=clip_url,
                )
            )
        if not actions:
            return PolicyDecision(reason="night_person_toggles_off", suppressed=True)
        return PolicyDecision(actions=tuple(actions), reason="night_or_armed_person")

    # Daytime unidentified person dwelling in a duplex-enabled camera (e.g., garage).
    if cam.duplex_allowed and cam.voice_zone:
        if not snapshot.toggles.can_garage_voice():
            return PolicyDecision(reason="garage_voice_toggle_off", suppressed=True)
        if not snapshot.can_start_daytime_duplex():
            return PolicyDecision(reason="daytime_duplex_blocked_by_state", suppressed=True)
        if event.dwell_seconds < cam.min_dwell_seconds:
            return PolicyDecision(reason="below_min_dwell", suppressed=True)
        if active_session_id is not None:
            return PolicyDecision(reason="session_already_active", suppressed=True)
        return PolicyDecision(
            actions=(
                StartVoiceSessionAction(
                    zone_id=cam.voice_zone,
                    event_id=event.event_id,
                    trigger_reason="driveway_person_dwell",
                    context=arrival_context[:300],
                ),
            ),
            reason="garage_daytime_duplex_started",
        )

    return PolicyDecision(reason="daytime_person_no_action", suppressed=True)


def evaluate_garage_door_change(
    new_state: str | None,
    *,
    active_session_id: str | None,
    active_voice_zone: str | None,
    garage_zone: str = "garage",
    garage_zones: frozenset[str] | tuple[str, ...] | None = None,
) -> PolicyDecision:
    """Stop an active driveway/garage duplex session immediately when the garage door opens."""
    allowed_zones = garage_zones if garage_zones is not None else frozenset({garage_zone})
    if not active_session_id or active_voice_zone not in allowed_zones:
        return PolicyDecision(reason="no_active_garage_session", suppressed=True)
    if is_strictly_open(new_state) or normalize_state(new_state) == "opening":
        return PolicyDecision(
            actions=(
                StopVoiceSessionAction(
                    session_id=active_session_id,
                    reason="garage_door_opened",
                ),
            ),
            reason="garage_door_opened_stop_session",
        )
    return PolicyDecision(reason="garage_door_not_open", suppressed=True)


def evaluate_audio_anomaly(
    event: AudioAnomalyEvent,
    snapshot: HouseSnapshot,
    cfg: PerimeterConfig,
    *,
    templates: PerimeterTemplatesConfig | None = None,
) -> PolicyDecision:
    """Route verified (>= 2 real lexical words) audio anomalies."""
    tpl = templates or _DEFAULT_TEMPLATES
    if not snapshot.toggles.can_audio_sentinel():
        return PolicyDecision(reason="audio_sentinel_toggle_off", suppressed=True)
    cam = cfg.cameras.get(event.camera)
    if cam is None:
        return PolicyDecision(reason="unknown_camera", suppressed=True)
    if not (snapshot.is_secure_or_quiet or cam.audio.always_on):
        return PolicyDecision(reason="outside_audio_active_window", suppressed=True)

    actions: list[PolicyAction] = []
    if snapshot.toggles.can_notify() and snapshot.is_secure_or_quiet:
        actions.append(
            NotifyAction(
                tag=f"perimeter-audio-{event.camera}",
                title=f"{cam.display_name} {tpl.audio_alert_title_prefix}",
                message=f'Heard: "{event.transcript}"',
                priority="high",
                channels=("mobile", "signal"),
                camera=event.camera,
                snapshot_url=event.snapshot_url,
                required_toggle="audio_sentinel_enabled",
            )
        )
    if (
        snapshot.toggles.can_control_lights()
        and snapshot.is_quiet_hours
        and cam.exterior_light_entity
    ):
        actions.append(
            LightAction(
                entity_ids=(cam.exterior_light_entity,),
                required_toggle="audio_sentinel_enabled",
            )
        )
    if not actions:
        reason = (
            "audio_notify_outside_secure_or_quiet"
            if not snapshot.is_secure_or_quiet
            else "audio_downstream_toggles_off"
        )
        return PolicyDecision(reason=reason, suppressed=True)
    return PolicyDecision(actions=tuple(actions), reason="audio_anomaly_alert")
