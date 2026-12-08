from django.contrib import admin
from .models import Camera, Event, Delivery, Audit, DetectionSettings, EmailLog

admin.site.register([Camera, Event, Delivery, Audit, DetectionSettings])


@admin.register(EmailLog)
class EmailLogAdmin(admin.ModelAdmin):
    list_display = ("id", "kind", "status", "to", "subject", "attempts", "retry_count", "error_code", "scheduled_at", "sent_at")
    list_filter = ("kind", "status")
    search_fields = ("to", "cc", "bcc", "subject", "error_reason")
    readonly_fields = [f.name for f in EmailLog._meta.fields]
