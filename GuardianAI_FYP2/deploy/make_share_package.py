"""
Build a ready-to-send ZIP of GuardianAI for another PC (a teammate or friend).

    .venv\\Scripts\\python deploy\\make_share_package.py        (or double-click MAKE_SHARE_PACKAGE.bat)

The receiver unzips it and double-clicks run.bat. Nothing else to set up:
- e-mail works at once: the package gets its own .env with ONLY the e-mail settings copied from this PC's .env
  (no database settings, so the app uses its built-in SQLite database, created on the first run);
- run.bat creates the Python environment, installs the libraries, creates the database and starts the server.

Left out: .venv, instance/ (database + secret key), this PC's database settings, demo_media/ (people on video),
caches, per-PC pose runtime files, logs. The ZIP contains the project Gmail app password: send it privately,
never upload it anywhere public. Secret values are never printed.
"""
import fnmatch
import sys
import zipfile
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TOP = "GuardianAI_FYP2"

SKIP_DIRS = {".venv", "__pycache__", "instance", ".vscode", "demo_media", "staticfiles", "logs", ".git", "node_modules", "ov_cache"}
SKIP_PATTERNS = [
    ".env", ".env.tmp", "*.pyc", "*.log", "*.sqlite3", "*.sqlite3-*", "kernel.errors.txt",
    "weights/pose_backend.json",
    "data/dataset/*.mp4", "data/dataset/*.avi", "training/logs/*", "training/results/quick/*", "deploy/build/*",
]
KEEP_WEIGHTS = {"README.md", "fallnet_v2.pt", "yolov8n-pose.pt"}  # plus weights/pose_onnx/ (old FYP1 checkpoints stay out)

# Keys copied into the receiver's .env. Database, secret-key and per-PC runtime keys are NOT copied.
SHARE_KEYS = ("EMAIL_", "DEFAULT_FROM_EMAIL", "GUARDIAN_EMAIL_", "GUARDIAN_TIME_ZONE", "GUARDIAN_DETECTOR")


def skipped(rel: Path) -> bool:
    parts = rel.parts
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return True
    posix = rel.as_posix()
    if parts[0] == "weights" and len(parts) == 2 and parts[1] not in KEEP_WEIGHTS:
        return True
    if parts[0] == "weights" and len(parts) > 2 and parts[1] != "pose_onnx":
        return True
    if parts[0] == "data" and len(parts) == 2 and rel.suffix in (".db", ".npz"):  # data/keypoints/*.npz is kept
        return True
    return any(fnmatch.fnmatch(posix, p) or fnmatch.fnmatch(rel.name, p) for p in SKIP_PATTERNS)


def share_env() -> tuple[str, list[str]]:
    src = PROJECT / ".env"
    lines, keys = [], []
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key = s.split("=", 1)[0].strip()
            if key.startswith(SHARE_KEYS):
                lines.append(s)
                keys.append(key)
    header = ("# Made by deploy/make_share_package.py. E-mail settings only; the database is the built-in SQLite.\n"
              "# Contains the project Gmail app password: keep this file private.\n")
    return header + "\n".join(lines) + "\n", keys


README_FIRST = """GuardianAI - how to start on this PC
=====================================

1. Install Python 3.12 from https://www.python.org/downloads/ (tick "Add python.exe to PATH" in the installer).
2. Double-click run.bat in this folder.
   The first start downloads the AI libraries (about 1-2 GB, needs internet) and takes several minutes.
   Later starts are quick.
3. Open http://127.0.0.1:8000 in Chrome or Edge and register. The FIRST account becomes Administrator.
4. Fall alert e-mails: Settings > tick "Send fall alerts by e-mail", put your e-mail in "Alert recipient",
   press "Save & send test e-mail". (Password-reset e-mails already work.)
5. Click the bell button once so the browser allows the alarm sound.

To stop the server, close the run.bat window. Your incidents and accounts stay on this PC only.
The .env file holds the project's e-mail password: do not share or upload this folder publicly.
"""


def main():
    out_dir = PROJECT.parent
    out = out_dir / f"GuardianAI_share_{date.today().isoformat()}.zip"
    env_text, keys = share_env()
    if not any(k == "EMAIL_HOST_PASSWORD" for k in keys):
        print("WARNING: no e-mail login found in .env; the package will run in console e-mail mode.")
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(PROJECT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT)
            if skipped(rel):
                continue
            z.write(path, f"{TOP}/{rel.as_posix()}")
            count += 1
        z.writestr(f"{TOP}/.env", env_text)
        z.writestr(f"{TOP}/README_FIRST.txt", README_FIRST)
    size = out.stat().st_size / 1024 / 1024
    print(f"Files: {count + 2}   Size: {size:.0f} MB")
    print(f"E-mail keys included: {', '.join(keys) or 'none'}   (database settings: not included)")
    print(f"Package: {out}")
    print("Send it privately (it contains the project Gmail app password). The receiver unzips and double-clicks run.bat.")
    return out


if __name__ == "__main__":
    main()
    if "--no-pause" not in sys.argv:
        input("\nPress Enter to close.")
