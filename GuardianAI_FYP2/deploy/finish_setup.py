"""
One-time helper: turn on real e-mail and publish the browser app to the Hugging Face Space.

    .venv\\Scripts\\python deploy\\finish_setup.py

Secrets are typed into hidden prompts on this PC only. They are never printed, and the
Hugging Face token is used for this one publish and not saved anywhere.
"""
import getpass
import os
import smtplib
import ssl
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT / ".env"


def read_clipboard():
    """Return the Windows clipboard text (never printed), then clear the clipboard."""
    ps = ["powershell", "-NoProfile", "-Command"]
    try:
        text = subprocess.run(ps + ["Get-Clipboard -Raw"], capture_output=True, text=True, timeout=15).stdout
        subprocess.run(ps + ["Set-Clipboard -Value ' '"], capture_output=True, timeout=15)
    except Exception:
        return ""
    return (text or "").strip()


def ask_secret(what):
    """Copy-then-Enter (pasting into hidden prompts often fails); typing hidden is the fallback."""
    print(f"Copy the {what} (select it, Ctrl+C), then come back here and just press Enter.")
    typed = getpass.getpass("Or type it here (hidden), then Enter: ").strip()
    return typed or read_clipboard()


def set_env_keys(values):
    """Replace or add KEY=value lines in .env, keeping every other line as it is."""
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    kept = [ln for ln in lines if ln.split("=", 1)[0].strip() not in values]
    kept += [f"{k}={v}" for k, v in values.items()]
    tmp = ENV_FILE.with_suffix(".tmp")
    tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
    tmp.replace(ENV_FILE)


def check_login(user, password):
    host = "smtp.office365.com" if user.lower().endswith(("@outlook.com", "@hotmail.com", "@live.com")) else "smtp.gmail.com"
    try:
        with smtplib.SMTP(host, 587, timeout=15) as s:
            s.starttls(context=ssl.create_default_context())
            s.login(user, password)
        return host, None
    except smtplib.SMTPAuthenticationError:
        return host, "the mail server rejected the address/app password"
    except Exception as exc:  # network, DNS, timeout
        return host, f"{type(exc).__name__}: could not reach {host}"


def email_step():
    print("\n=== Step 1: real e-mail ===")
    user = input("Gmail address that sends the alerts (Enter to skip): ").strip()
    if not user:
        print("Skipped.")
        return
    while True:
        password = ask_secret("16-letter Gmail app password").replace(" ", "")
        host, err = check_login(user, password)
        if not err:
            break
        print(f"Login test failed: {err}.")
        if input("Try the password again? [Y/n]: ").strip().lower() == "n":
            return
    values = {"EMAIL_HOST_USER": user, "EMAIL_HOST_PASSWORD": password}
    if host != "smtp.gmail.com":
        values["EMAIL_HOST"] = host
    set_env_keys(values)
    print(f"Login OK ({host}). Saved to .env. Restart the GuardianAI server to use it.")


def publish_step():
    print("\n=== Step 2: publish the live URL (Hugging Face) ===")
    if input("Publish the live URL now? [Y/n]: ").strip().lower() == "n":
        print("Skipped.")
        return
    from huggingface_hub import HfApi

    while True:
        token = ask_secret("Hugging Face WRITE token (starts with hf_)")
        if not token.startswith("hf_"):
            print("That is not a Hugging Face token (they start with hf_). Use the Copy button next to the token.")
        else:
            try:
                info = HfApi().whoami(token=token)
                role = info.get("auth", {}).get("accessToken", {}).get("role", "")
                if role == "read":
                    print("This token is READ-only. Create a new token with type 'Write'.")
                else:
                    print(f"Token OK for Hugging Face user '{info.get('name')}'. Publishing, please wait...")
                    break
            except Exception:
                print("Hugging Face rejected this token (wrong, deleted or incomplete).")
        if input("Try again? [Y/n]: ").strip().lower() == "n":
            return
    env = dict(os.environ, HF_TOKEN=token)
    code = subprocess.call([sys.executable, str(PROJECT / "deploy" / "publish_static.py")], env=env, cwd=PROJECT)
    print("Published." if code == 0 else f"Publish failed (exit code {code}).")


if __name__ == "__main__":
    email_step()
    publish_step()
    input("\nDone. Press Enter to close.")
