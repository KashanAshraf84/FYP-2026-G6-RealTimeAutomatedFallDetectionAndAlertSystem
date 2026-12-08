import re

from django import forms
from django.core.exceptions import ValidationError
from django.core.validators import validate_email
from .models import Camera, DetectionSettings, Event


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ["name", "location", "kind", "enabled"]


def _address_list(value):
    addresses = [a.strip() for a in re.split(r"[,;\s]+", value or "") if a.strip()]
    for a in addresses:
        try:
            validate_email(a)
        except ValidationError:
            raise forms.ValidationError(f"“{a}” is not a valid e-mail address.")
    return ", ".join(addresses)


class SettingsForm(forms.ModelForm):
    class Meta:
        model = DetectionSettings
        fields = [
            "confidence",
            "consecutive_frames",
            "cooldown_seconds",
            "email_enabled",
            "email_recipient",
            "email_cc",
            "email_bcc",
            "email_snapshot",
        ]
        labels = {
            "confidence": "Fall score threshold",
            "consecutive_frames": "Consecutive frames",
            "cooldown_seconds": "Cooldown per person (seconds)",
            "email_enabled": "Send fall alerts by e-mail",
            "email_recipient": "Alert recipient (To)",
            "email_cc": "Cc",
            "email_bcc": "Bcc",
            "email_snapshot": "Attach a snapshot of the alert frame",
        }
        help_texts = {
            "email_enabled": "Off by default. When on, every confirmed fall alert (not demo incidents) is e-mailed with "
                             "the time, camera, location, person ID, model score and a review link.",
            "email_cc": "Optional. Separate several addresses with commas.",
            "email_bcc": "Optional. Separate several addresses with commas.",
            "email_snapshot": "The frame is attached from memory and never stored on disk or in the database. "
                              "It shows the person; send it only to approved staff mailboxes.",
        }

    def clean_email_cc(self):
        return _address_list(self.cleaned_data.get("email_cc"))

    def clean_email_bcc(self):
        return _address_list(self.cleaned_data.get("email_bcc"))

    def clean(self):
        data = super().clean()
        if data.get("email_enabled") and not data.get("email_recipient"):
            self.add_error("email_recipient", "Enter a recipient to enable email.")
        return data


class ReviewForm(forms.ModelForm):
    class Meta:
        model = Event
        fields = ["status", "notes"]
        widgets = {"notes": forms.Textarea(attrs={"rows": 3, "maxlength": 4000})}

    def clean_notes(self):
        value = self.cleaned_data["notes"]
        if len(value) > 4000:
            raise forms.ValidationError("Use at most 4000 characters.")
        return value
