"""
Outgoing e-mail with a database log and retries.

    queue()  saves an EmailLog row first (status "queued", scheduled_at = now)
    send()   tries to send it. A failure sets status "retrying" and next_retry_at; it is retried after
             settings.GUARDIAN_EMAIL_RETRY_DELAYS up to max_retries (3) times. When the last retry fails the
             row becomes "failed" with error_code, error_reason and error_message.

Sending runs in a background thread (settings.GUARDIAN_EMAIL_ASYNC) so a slow mail server never
stalls the camera pipeline. Attachments (fall snapshots) live in memory only and are never saved.
`manage.py send_pending_emails` picks up rows whose retry was due when the server stopped.
"""

import logging
import re
import smtplib
import socket
import ssl
import threading
import time
from datetime import timedelta
from email.mime.image import MIMEImage

from django.conf import settings
from django.core.mail import EmailMultiAlternatives
from django.db import connections
from django.db.models import F
from django.utils import timezone

from .models import EmailLog

log = logging.getLogger(__name__)
SNAPSHOT_BLOCK = re.compile(r"<!--snapshot-->.*?<!--/snapshot-->", re.S)


def is_console():
    """True when mail is only printed in the server window (nothing leaves the computer)."""
    return settings.EMAIL_BACKEND.endswith(("console.EmailBackend", "filebased.EmailBackend", "dummy.EmailBackend"))


def backend_name():
    return settings.EMAIL_BACKEND.rsplit(".", 2)[-2]


def transport_summary():
    """Non-secret description of the e-mail set-up for the Settings and Notifications pages."""
    if is_console():
        return {"real": False, "label": "Console mode: e-mails are printed in the server window, not sent."}
    if backend_name() == "smtp":
        mode = "SSL" if settings.EMAIL_USE_SSL else ("STARTTLS" if settings.EMAIL_USE_TLS else "no encryption")
        return {"real": True, "label": f"SMTP {settings.EMAIL_HOST}:{settings.EMAIL_PORT} ({mode}), sender {settings.DEFAULT_FROM_EMAIL}"}
    return {"real": True, "label": f"Backend {settings.EMAIL_BACKEND}"}


def split_addresses(value):
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [a.strip() for a in value if a and a.strip()]
    return [a.strip() for a in re.split(r"[,;\s]+", value) if a.strip()]


def describe_error(exc):
    """(error_code, plain-language reason) for an exception raised while sending."""
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return str(exc.smtp_code), ("The mail server rejected the sign-in. Check EMAIL_HOST_USER and EMAIL_HOST_PASSWORD "
                                    "(Gmail and Outlook need an app password, not the normal password).")
    if isinstance(exc, smtplib.SMTPSenderRefused):
        return str(exc.smtp_code), "The mail server refused the sender. DEFAULT_FROM_EMAIL must be the signed-in mailbox."
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        codes = sorted({str(v[0]) for v in exc.recipients.values()}) or ["recipients"]
        return ",".join(codes)[:40], "The recipient address was refused: " + ", ".join(exc.recipients)[:150]
    if isinstance(exc, smtplib.SMTPServerDisconnected):
        return "disconnected", ("The mail server closed the connection. Use port 587 with EMAIL_USE_TLS=1, "
                                "or port 465 with EMAIL_USE_SSL=1.")
    if isinstance(exc, smtplib.SMTPResponseException):
        return str(exc.smtp_code), "The mail server rejected the message."
    if isinstance(exc, smtplib.SMTPException):
        return type(exc).__name__[:40], "SMTP error while sending."
    if isinstance(exc, ssl.SSLError):
        return "ssl", "TLS/SSL handshake failed. Use port 587 with EMAIL_USE_TLS=1, or port 465 with EMAIL_USE_SSL=1."
    if isinstance(exc, socket.gaierror):
        return "dns", "The mail server name could not be found. Check EMAIL_HOST and the internet connection."
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout", "The mail server did not answer in time (network or firewall)."
    if isinstance(exc, ConnectionRefusedError):
        return "refused", "The mail server refused the connection. Check EMAIL_HOST and EMAIL_PORT."
    if isinstance(exc, OSError):
        return "network", "Network error while contacting the mail server."
    return type(exc).__name__[:40], "Unexpected error while sending."


def queue(*, kind, subject, text, to, html="", cc=(), bcc=(), event=None, user=None,
          attachments=(), stored_text=None, stored_html=None):
    """
    Save the e-mail as an EmailLog row and return (row, message). Nothing is sent yet.
    attachments: [{"cid": "snapshot", "filename": "x.jpg", "content": bytes}] inline JPEG images.
    stored_text / stored_html: what to keep in the database when it must differ (masked reset codes).
    """
    to, cc, bcc = split_addresses(to), split_addresses(cc), split_addresses(bcc)
    row = EmailLog.objects.create(
        kind=kind, subject=subject[:255], body_text=text if stored_text is None else stored_text,
        body_html=html if stored_html is None else stored_html,
        from_email=settings.DEFAULT_FROM_EMAIL[:254], to=", ".join(to), cc=", ".join(cc), bcc=", ".join(bcc),
        attachments=", ".join(f"{a['filename']} ({len(a['content']) // 1024} KB)" for a in attachments)[:255],
        backend=backend_name()[:80], event=event, user=user, scheduled_at=timezone.now(),
        max_retries=getattr(settings, "GUARDIAN_EMAIL_MAX_RETRIES", EmailLog.MAX_RETRIES),
    )
    return row, build_message(row, text, html, attachments)


def build_message(row, text, html="", attachments=()):
    msg = EmailMultiAlternatives(row.subject, text, row.from_email, split_addresses(row.to),
                                 cc=split_addresses(row.cc), bcc=split_addresses(row.bcc))
    if html:
        msg.attach_alternative(html, "text/html")
    if attachments:
        msg.mixed_subtype = "related"  # inline images shown inside the HTML body
        for a in attachments:
            image = MIMEImage(a["content"], _subtype="jpeg")
            image.add_header("Content-ID", f"<{a['cid']}>")
            image.add_header("Content-Disposition", "inline", filename=a["filename"])
            msg.attach(image)
    return msg


def _retry_delay(retry_number):
    delays = getattr(settings, "GUARDIAN_EMAIL_RETRY_DELAYS", [15, 30, 60]) or [0]
    return delays[min(retry_number, len(delays)) - 1]


def attempt(row_id, msg):
    """
    One send attempt. Claims the row (queued/retrying -> sending) so two workers never send it twice.
    Returns the updated row, or None if another worker owns it.
    """
    now = timezone.now()
    claimed = EmailLog.objects.filter(pk=row_id, status__in=("queued", "retrying")).update(
        status="sending", attempts=F("attempts") + 1, last_attempt_at=now)
    if not claimed:
        return None
    row = EmailLog.objects.get(pk=row_id)
    try:
        if not msg.send():
            raise smtplib.SMTPException("The mail backend accepted no recipients")
    except Exception as exc:
        code, reason = describe_error(exc)
        row.error_code, row.error_reason = code, reason[:255]
        row.error_message = f"{type(exc).__name__}: {exc}"[:2000]
        if row.retry_count < row.max_retries:
            row.retry_count += 1
            row.status = "retrying"
            row.next_retry_at = timezone.now() + timedelta(seconds=_retry_delay(row.retry_count))
        else:
            row.status, row.failed_at, row.next_retry_at = "failed", timezone.now(), None
        log.warning("E-mail #%s (%s) attempt %s failed [%s]: %s", row.pk, row.kind, row.attempts, code, row.error_message)
    else:
        row.status = "console" if is_console() else "sent"
        row.sent_at, row.next_retry_at = timezone.now(), None
    row.save()
    if row.status in ("sent", "console", "failed"):
        _record_delivery(row)
    return row


def _record_delivery(row):
    """Fall alerts also get a Delivery row (Notifications page) once the outcome is final."""
    if row.kind != "fall_alert" or row.event_id is None:
        return
    from .models import Delivery

    if row.status == "console":
        status, detail = "console_only", f"E-mail #{row.pk} printed on server; no email sent"
    elif row.status == "sent":
        status, detail = "submitted", f"E-mail #{row.pk} accepted by SMTP after {row.attempts} attempt(s); not proof of delivery"
    else:
        status, detail = "failed", f"E-mail #{row.pk} failed after {row.attempts} attempts: {row.error_reason}"
    Delivery.objects.create(event_id=row.event_id, channel="email", status=status, detail=detail[:250])


def _retry_loop(row_id, msg):
    while True:
        row = EmailLog.objects.filter(pk=row_id).first()
        if row is None or row.status != "retrying":
            return
        wait = (row.next_retry_at - timezone.now()).total_seconds() if row.next_retry_at else 0
        if wait > 0:
            time.sleep(wait)
        if attempt(row_id, msg) is None:
            return


def _deliver(row_id, msg):
    if attempt(row_id, msg) is not None:
        _retry_loop(row_id, msg)


def _in_background(fn, *args):
    if not getattr(settings, "GUARDIAN_EMAIL_ASYNC", True):
        fn(*args)
        return

    def run():
        try:
            fn(*args)
        except Exception:
            log.exception("E-mail worker failed")
        finally:
            connections.close_all()  # this thread's own DB connections

    threading.Thread(target=run, daemon=True, name="guardian-mail").start()


def send(row, msg, *, wait_first=False):
    """
    Send a queued row. wait_first=True makes the first attempt now (so a page can show the result) and
    leaves retries to the background. Returns the row as it stands afterwards.
    """
    if wait_first:
        result = attempt(row.pk, msg)
        if result is not None and result.status == "retrying":
            _in_background(_retry_loop, row.pk, msg)
    else:
        _in_background(_deliver, row.pk, msg)
    row.refresh_from_db()
    return row


def resend_due(now=None):
    """
    Retry rows whose retry time passed while no worker was running (e.g. after a server restart).
    The snapshot image is gone by then, so the e-mail is sent without it. Masked reset codes are not resent.
    """
    now = now or timezone.now()
    stale = now - timedelta(minutes=5)
    EmailLog.objects.filter(status="sending", last_attempt_at__lt=stale).update(status="retrying", next_retry_at=now)
    EmailLog.objects.filter(status="queued", scheduled_at__lt=now - timedelta(minutes=2)).update(status="retrying", next_retry_at=now)
    done = []
    for row in EmailLog.objects.filter(status="retrying", next_retry_at__lte=now).order_by("scheduled_at"):
        if row.kind == "password_reset":
            EmailLog.objects.filter(pk=row.pk).update(
                status="failed", failed_at=now, next_retry_at=None,
                error_reason="Server restarted before the code was sent; the user must request a new code.")
            continue
        html = SNAPSHOT_BLOCK.sub("<p><em>Snapshot not available for this resend.</em></p>", row.body_html)
        result = attempt(row.pk, build_message(row, row.body_text, html))
        if result is not None:
            done.append(result)
    return done
