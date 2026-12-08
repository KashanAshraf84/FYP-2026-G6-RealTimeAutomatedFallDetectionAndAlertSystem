from django.core.management.base import BaseCommand

from monitor.mailer import resend_due
from monitor.models import EmailLog


class Command(BaseCommand):
    help = ("Retry logged e-mails whose retry time passed while the server was not running "
            "(sent without the snapshot image, which is never stored).")

    def handle(self, *args, **options):
        done = resend_due()
        for row in done:
            self.stdout.write(f"E-mail #{row.pk} ({row.kind}) -> {row.status}"
                              + (f": {row.error_reason}" if row.status != "sent" and row.error_reason else ""))
        waiting = EmailLog.objects.filter(status="retrying").count()
        self.stdout.write(f"{len(done)} e-mail(s) attempted; {waiting} still waiting to retry.")
