import io
import logging
from dataclasses import asdict
from datetime import timedelta
from html import escape

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .models import Camera, DetectionSettings, TrackState, Event, Delivery
from . import mailer
from ai.runtime import validate

log = logging.getLogger(__name__)


def notify(event, snapshot=None, bbox=None, base_url=None):
    """
    Record the dashboard notification and, if e-mail alerts are on, queue the fall e-mail.
    snapshot: JPEG bytes or a PIL image of the alert frame (memory only); bbox: normalised x1,y1,x2,y2.
    """
    Delivery.objects.create(
        event=event,
        channel="dashboard",
        status="recorded",
        detail="Available to signed-in users",
    )
    cfg = DetectionSettings.current()
    if not cfg.email_enabled or event.is_demo or not cfg.email_recipient:
        return None
    try:
        image = render_snapshot(snapshot, bbox, event) if (cfg.email_snapshot and snapshot is not None) else None
        return queue_fall_email(event, cfg, image=image, base_url=base_url)
    except Exception:
        log.exception("Could not queue the alert e-mail for event %s", event.pk)
        Delivery.objects.create(
            event=event,
            channel="email",
            status="failed",
            detail="Email failed; check server configuration. Incident is retained.",
        )
        return None


def render_snapshot(snapshot, bbox, event, max_width=960):
    """Alert frame as JPEG bytes with the fallen person boxed in red. Kept in memory only."""
    from PIL import Image, ImageDraw

    if isinstance(snapshot, (bytes, bytearray)):
        img = Image.open(io.BytesIO(snapshot)).convert("RGB")
    else:
        img = snapshot.convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)))
    if bbox:
        draw = ImageDraw.Draw(img)
        x1, y1, x2, y2 = (bbox[0] * img.width, bbox[1] * img.height, bbox[2] * img.width, bbox[3] * img.height)
        width = max(3, img.width // 200)
        draw.rectangle([x1, y1, x2, y2], outline=(230, 30, 70), width=width)
        tag = f" {event.track_id} FALL {event.confidence:.0%} "
        ty = y1 - 18 if y1 >= 18 else y1
        draw.rectangle([x1, ty, x1 + 7 * len(tag), ty + 18], fill=(230, 30, 70))
        draw.text((x1 + 2, ty + 3), tag, fill=(255, 255, 255))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=82)
    return out.getvalue()


def fall_email_content(event, cfg, *, image=None, base_url=None, test=False):
    """(subject, text, html) for a fall alert. `test` marks a sample sent from Settings."""
    camera = event.camera
    local = timezone.localtime(event.created_at)
    when = local.strftime("%a %d %b %Y, %H:%M:%S") + f" ({local.tzname()})"
    link = f"{(base_url or settings.GUARDIAN_SITE_URL).rstrip('/')}/events/{event.pk}/" if event.pk else ""
    rule = f"score at least {cfg.confidence:.0%} on {cfg.consecutive_frames} consecutive frames"
    prefix = "[TEST] " if test else ""
    subject = f"{prefix}GuardianAI FALL ALERT: {camera.name} ({camera.location}) at {local:%H:%M:%S}"
    rows = [
        ("Time", when),
        ("Camera", f"{camera.name} (CAM-{camera.pk:02d}, {camera.get_kind_display()})"),
        ("Location", camera.location),
        ("Person", f"{event.track_id} (tracker ID on this camera)"),
        ("Model score", f"{event.confidence:.1%} (alert rule: {rule})"),
        ("Incident", f"#{event.pk}" if event.pk else "sample (not saved)"),
        ("Model", event.model_version),
    ]
    note = ("This is an automated alert from GuardianAI, a research prototype (FYP-2026-G6). "
            "It is not a certified medical device. A person must check every alert.")
    text_lines = ["TEST E-MAIL: sample alert, no fall happened.", ""] if test else []
    text_lines += ["GuardianAI detected a possible fall. Please check on the person now.", ""]
    text_lines += [f"{k + ':':<13}{v}" for k, v in rows]
    if link:
        text_lines += ["", f"Review and acknowledge: {link}"]
    text_lines += ["", "Snapshot: attached (alert frame, person boxed in red)." if image else
                   "Snapshot: not attached.", "", note]
    table = "".join(
        f'<tr><td style="padding:6px 12px 6px 0;color:#6b7080;white-space:nowrap;vertical-align:top">{escape(k)}</td>'
        f'<td style="padding:6px 0;color:#111318;font-weight:600">{escape(v)}</td></tr>' for k, v in rows)
    snapshot = (
        '<!--snapshot--><p style="margin:18px 0 6px;font-size:13px;color:#6b7080">Snapshot at the alert (person boxed in red):</p>'
        '<img src="cid:snapshot" alt="Alert snapshot" style="max-width:100%;border-radius:10px;border:1px solid #e3e5ee"><!--/snapshot-->'
        if image else '<p style="margin:18px 0 0;font-size:13px;color:#6b7080">No snapshot attached.</p>')
    button = (f'<p style="margin:20px 0 0"><a href="{escape(link)}" style="background:#6255df;color:#fff;padding:11px 18px;'
              f'border-radius:10px;text-decoration:none;font-weight:700">Review incident #{event.pk} &rarr;</a></p>' if link else "")
    banner = ('<div style="background:#fff4d6;color:#7a5a00;padding:10px 14px;border-radius:8px;margin-bottom:14px;font-weight:700">'
              'TEST E-MAIL: sample alert, no fall happened.</div>' if test else "")
    html = f"""<!doctype html><html><body style="margin:0;background:#f4f5fa;font-family:Segoe UI,Arial,sans-serif">
<div style="max-width:640px;margin:0 auto;padding:24px">
<div style="background:#e61e46;color:#fff;padding:18px 22px;border-radius:14px 14px 0 0">
<div style="font-size:12px;letter-spacing:2px;font-weight:700">GUARDIANAI &middot; FALL ALERT</div>
<div style="font-size:22px;font-weight:800;margin-top:4px">Possible fall: {escape(camera.name)}</div>
<div style="font-size:14px;margin-top:2px">{escape(camera.location)} &middot; {escape(when)}</div></div>
<div style="background:#fff;padding:22px;border-radius:0 0 14px 14px;border:1px solid #e3e5ee;border-top:0">
{banner}<p style="margin:0 0 14px;font-size:15px;color:#111318"><strong>Please check on the person now.</strong></p>
<table style="border-collapse:collapse;font-size:14px">{table}</table>{snapshot}{button}
<p style="margin:22px 0 0;font-size:11px;color:#8a8fa0">{escape(note)}</p></div></div></body></html>"""
    return subject, "\n".join(text_lines), html


def queue_fall_email(event, cfg, *, image=None, base_url=None, test=False, wait=False):
    """Save the alert e-mail in the log, then send it (background unless wait=True). Returns the EmailLog row."""
    subject, text, html = fall_email_content(event, cfg, image=image, base_url=base_url, test=test)
    attachments = [{"cid": "snapshot", "filename": f"guardianai-incident-{event.pk or 'test'}.jpg", "content": image}] if image else []
    row, msg = mailer.queue(
        kind="test" if test else "fall_alert", subject=subject, text=text, html=html,
        to=cfg.email_recipient, cc=cfg.email_cc, bcc=cfg.email_bcc,
        event=event if event.pk else None, attachments=attachments,
    )
    return mailer.send(row, msg, wait_first=wait)


def ingest(camera, result, snapshot=None, base_url=None):
    """
    Store one detector result and raise alerts. snapshot (JPEG bytes or PIL image of this frame) is only
    used, in memory, for the optional alert e-mail.
    """
    validate(result)
    now = timezone.now()
    cfg = DetectionSettings.current()
    created = []
    with transaction.atomic():
        camera = Camera.objects.select_for_update().get(pk=camera.pk)
        if not camera.enabled:
            raise ValueError("Camera is disabled")
        camera.last_seen = now
        camera.last_result = asdict(result)
        labels = {p.label for p in result.predictions}
        camera.last_status = (
            "preview"
            if not result.ready
            else next(
                (x for x in ["fall", "warning", "normal", "unknown"] if x in labels),
                "no_subject",
            )
        )
        camera.save(update_fields=["last_seen", "last_result", "last_status"])
        present = [p.track_id for p in result.predictions] if result.ready else []
        TrackState.objects.filter(camera=camera).exclude(track_id__in=present).update(
            streak=0
        )
        TrackState.objects.filter(
            camera=camera, last_seen__lt=now - timedelta(hours=1)
        ).delete()
        if result.ready:
            for p in result.predictions:
                track, _ = TrackState.objects.get_or_create(
                    camera=camera, track_id=p.track_id, defaults={"last_seen": now}
                )
                if (now - track.last_seen).total_seconds() > 3:
                    track.streak = 0
                track.streak = (
                    track.streak + 1
                    if p.label == "fall" and p.confidence >= cfg.confidence
                    else 0
                )
                track.last_seen = now
                if track.streak >= cfg.consecutive_frames and (
                    not track.last_alert
                    or (now - track.last_alert).total_seconds() >= cfg.cooldown_seconds
                ):
                    event = Event.objects.create(
                        camera=camera,
                        track_id=p.track_id,
                        label="fall",
                        confidence=p.confidence,
                        model_version=result.model_version,
                        evidence=p.evidence,
                    )
                    created.append((event, p.bbox))
                    track.last_alert = now
                track.save()
    for event, bbox in created:
        notify(event, snapshot=snapshot, bbox=bbox, base_url=base_url)
    return [event for event, _ in created]
