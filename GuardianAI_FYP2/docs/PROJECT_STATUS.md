# Project Status — GuardianAI (FYP-2026-G6)

*Session hand-off file. Read this first in a new session, then `CLAUDE.md`. Last updated: 2026-12-07.*

## Where things stand
- **Phase:** FYP-II, Fall 2026, Sohail University (SoCIS). Supervisor Sir Fida Hussain; co-supervisor Miss Madeeha Zaidi.
- **Team:** Kashan M. Ashraf (group lead; video processing + development), Umer Ahmed (AI model + testing), Imran Arain (UI design, SRS/SDS).
- **Next milestone:** FYP-II presentation on **2026-12-04**. The next supervisor meeting is 2026-12-11 (log 08).
- **Built:** Django web app (monitor wall, cameras, incident review, reports, settings, roles, audit) and the AI pipeline
  YOLOv8n-Pose → multi-person tracker → FallNet v2 CNN-LSTM; alert = fall score ≥ 0.80 on 3 frames, 30 s cooldown.
  A browser copy runs on the Hugging Face Space (ONNX Runtime Web).

## Numbers to quote (leave-one-subject-out, GMDCSA-24, 160 clips, 5 FPS)
| Measure | Result |
|---|---|
| Falls detected | 69 / 79 (87.3%) |
| ADL clips with a false alarm | 7 / 81 (8.6%) |
| Alert delay after fall start | median 1.71 s, 90th percentile 2.38 s (1.36 s at 15 FPS) |
| Pose speed | 21 ms/frame OpenVINO (Intel UHD), 52 ms PyTorch CPU; classifier 2.8 ms |
| Load | 4 webcams at ~4.2 analysed frames/s each |
| Tests | 37 Django + 10 tracker tests pass (33 before 2026-12-07); 15 manual cases pass |

Do not quote any other accuracy figure. See `docs/MODEL_CARD.md` and `training/results/`.

## Links
- Code: https://github.com/KashanAshraf84/FYP-2026-G6-RealTimeAutomatedFallDetectionAndAlertSystem (folder `GuardianAI_FYP2/`)
- Live browser app: https://kashan84-guardianai-fyp2.static.hf.space/index.html (demo accounts in `README.md`)
- Weekly logs 01–07 and the proposal are kept outside the repo (on the team lead's PC).

## Open work (from weekly log 07, due 2026-12-10)
1. Post-fall immobility check (cuts push-up and bed false alarms); retest on all 160 clips.
2. Stricter new-ID rule for objects (ghost box on hanging clothes, clip S2 ADL-05, browser build).
3. Threaded RTSP reader with auto-reconnect; test with an IP camera (none available yet).
4. ERD in the SDS (Imran).
5. Before any final/public demo: `DJANGO_DEBUG=0`, `GUARDIAN_REGISTRATION_APPROVAL=1`, new secret key, demo passwords not reused.

## Known failure groups
Falls onto or off a bed (6 misses), fall from the first frame (2), low light (1), clip ends too early (1);
false alarms from lying down quickly or push-ups (7 ADL clips).

## Salah / sleeping check (2026-12-03, informal)
These clips were AI-generated (Google Flow) and played through the local Django app. They are not real data.
- A slow lie-down on a bed showed NORMAL.
- Salah with rukooh and sujood showed FALL, a false alarm. The training data (GMDCSA-24) contains no prayer.
- In GMDCSA-24, 4 of 10 lie-down-to-sleep clips and 3 of 4 push-up clips raised false alarms; these are all 7 of the false alarms.
- Planned fix: record real local salah and sleep clips, label them normal, and retrain as a new model version (update MODEL_CARD).
  Add bed zones and a post-fall check.

## Changes on 2026-12-07 (after the 12-04 presentation; Django app only)
Backup of every file before the change: `FYP-2\backup_before_alert_changes_2026-12-07\` (outside the repo).
- **E-mail diagnosis:** on the office PC the app ran in *console* mode: `.env` has no `EMAIL_HOST_USER`/`EMAIL_HOST_PASSWORD`,
  so no real mail could leave. smtp.gmail.com:587/465 and smtp.office365.com:587 are reachable from the hospital network.
  Fix for the user: add the two lines from `.env.example` (Gmail app password) and restart. SMTP is now chosen automatically
  when both are set; sender defaults to the signed-in mailbox (Outlook rejects other senders); port 465 = SSL.
- **E-mail log (new table `monitor_emaillog`, migration `0003_email_log`):** every mail (fall alert, reset code, test) is saved
  first (queued, scheduled_at), then sent; failures retried 3 times (15/30/60 s), then `failed` with error_code / error_reason /
  error_message. Shown to staff on Notifications; also in Django admin. Reset codes are masked in the log; snapshots never stored.
  Code: `monitor/mailer.py`; leftover retries after a restart: `manage.py send_pending_emails`.
- **Fall alert e-mail:** Settings > "Send fall alerts by e-mail" (still **off by default**), To + Cc + Bcc, "Attach snapshot" (on).
  HTML + text: time (local), camera, CAM id, location, person ID, model score + alert rule, incident link, model version,
  snapshot with the person boxed in red (from memory). Demo incidents never e-mail. "Send test e-mail" button in Settings.
  Sending runs in a background thread, so SMTP no longer stalls the camera pipeline (KNOWN_ISSUES F4).
- **Camera page:** "Recent incidents" now refreshes live (`/cameras/<id>/events/`, every 3 s and at once on a new alert).
- **Alarm sound:** Web Audio buzzer (~6 s) + toast on every new alert, on any page, once per alert per tab. Bell button in the top bar
  turns it on/off per device; it pulses if the browser still needs one click before allowing sound. Click the toast to silence.
  (There was no buzzer in code before; the earlier "sound" was likely the Windows notification sound.)
- **Sidebar:** ☰ button in the top bar collapses it to an icon rail (remembered per device).
- **Time zone:** `TIME_ZONE` now `GUARDIAN_TIME_ZONE`, default `Asia/Karachi` (was UTC, so server-rendered times were 5 h off).
- Verified: `manage.py check`, 37 + 10 tests on SQLite, headless Chrome UI check on a throwaway SQLite DB (live list, alarm toast,
  sidebar, Settings, Notifications, no JS errors). Not verified: a real SMTP send (no credentials on this PC), audio heard by a person.
- **Browser app (`deploy/static_space/app.js`, local only):** same buzzer + bell + ☰ sidebar toggle added (user approved "add and publish");
  `app.css` re-synced from `static/app.css`. Checked in headless Chrome from a local server (no JS errors). Tracker/feature files untouched;
  `test_parity.mjs`/`test_browser.mjs` could not run here (`onnxruntime-node` not installed on this PC). The original `app.js` had no
  local backup, but the live Space still holds it (byte-identical as of 12-03).
  **NOT YET PUBLISHED:** no HF token on this PC. The user runs: `$env:HF_TOKEN='<new write token>'; .venv\Scripts\python deploy\publish_static.py`
  (the live URL keeps the old version until then; e-mail does not exist in the browser app by design).
- **2026-12-08 helper:** `FINISH_SETUP.bat` (root) → `deploy/finish_setup.py` asks in hidden prompts for the Gmail address +
  app password (tests the SMTP login, then writes only EMAIL_HOST_USER/EMAIL_HOST_PASSWORD into `.env`) and for an HF write
  token (used once for `publish_static.py`, not saved). Secrets can be copied then Enter (read from clipboard, then cleared),
  because pasting into hidden prompts failed. **E-mail DONE 2026-12-08** (dedicated project Gmail, SMTP login test passed).
- **2026-12-08 reset-code UI:** `static/otp-input.js` (loaded by `auth_base.html`, v=20261208a) turns the 6-digit code field
  into six boxes (auto-advance, backspace, paste/autofill of the whole code); the real `code` field stays hidden in the form,
  so the server is unchanged. CSS `.otp-boxes` at the end of `static/app.css`. 37 tests OK. The browser app has no reset-code screen.
- **2026-12-08 settings fix:** "Send test e-mail" was a separate form, so ticking "Send fall alerts by e-mail" and pressing it
  never saved the tick (fall e-mails stayed OFF). Now one form: the button is "Save & send test e-mail" and saves first; the
  panel shows Fall alerts by e-mail ON/OFF. Test added. `email_enabled` turned ON in Postgres at the user's request (Audit row).
  **HF publish DONE 2026-12-08** (Space Kashan84/guardianai-fyp2; live app.js verified identical to local, has bell + sidebar toggle).
- **Migration `0003_email_log` APPLIED to Postgres `guardianai` (5432) on 2026-12-07** with the user's approval, after a backup:
  `FYP-2\guardianai_postgres_backup_2026-12-07_before_0003.sql`. 4 incidents intact; e-mail alerts still off.
  NOT applied to: the portable 5433 snapshot (`FYP-2\GuardianAI_PostgreSQL`) or `instance/guardianai.db` (SQLite). Run `manage.py migrate`
  before using either with the new code.

## Database ports (confusion seen 2026-12-07)
- Django `.env` points at the **main** server `%USERPROFILE%\pg`, port **5432** (start with the `pg_ctl` line below).
- `FYP-2\GuardianAI_PostgreSQL\START_DATABASE.bat` starts the **portable snapshot** (made for a teammate) on port **5433**.
  Running that one does not make the local app work and its data is a 2026-12-03 copy.

## Gaps between the proposal and the build (be ready to explain)
The FYP-I proposal form lists MediaPipe, a rule engine, TensorFlow/Keras LSTM, a Tkinter/PyQt desktop dashboard, UR Fall + MCFD data,
a 70/15/15 split, ≥ 90% accuracy/recall and ≥ 15 FPS. The build uses YOLOv8-Pose, a PyTorch CNN-LSTM, a Django web dashboard and GMDCSA-24
with leave-one-subject-out testing. The reason: real labelled video, a CPU-only laptop and subject-disjoint evaluation (see logs 01–03).

## Documentation drift (not yet fixed)
- `docs/KNOWN_ISSUES.md` says 13 tracker tests; the code has 10. (`CLAUDE.md` fixed 2026-12-07: 37 Django tests.)
- `docs/ACCEPTANCE.md` is from September (18 tests).
- Fixed 2026-12-03: the GitHub root `README.md` now describes FYP-II, the results and why the approach changed (commit 649f5b8).

## Live URL check (2026-12-03, office PC: Core i5-6500, Intel HD 530, Chrome)
- The live Space files are byte-identical to `deploy/static_space/` (last publish 2026-11-13). No re-publish was needed.
- Test method: Chrome driven by Playwright, with GMDCSA-24 clips played as a fake webcam on camera 1.
- WebGPU: 480 px model, 120–150 ms per frame, 5.0–5.5 frames/s analysed, page smooth (median frame 16 ms), no console errors.
- GPU disabled: WebAssembly with 4 threads, about 170 ms per frame, 3–4.7 frames/s.
- The normal clip stayed NORMAL. Fall clips went NORMAL → WARNING → FALL, and incidents were recorded.
  A second fall by the same person within 30 s does not alert (per-person cooldown; adjustable in Settings).
- Backup demo clips (GMDCSA-24, MIT licence) are in `FYP-2\Demo_Clips\` on the office PC, outside the repo.

## Environment notes (team lead's office PC, updated 2026-12-03)
- Python 3.12.8, with `.venv` holding requirements-ai.txt (torch 2.15 CPU, ultralytics 8.4.226, openvino 2026.5, Django 5.2.20).
- New SQLite database `instance/guardianai.db` (migrated, seed_demo run). 33 + 10 tests pass on this PC.
- Pose backend chosen: OpenVINO on Intel HD 530, about 30 ms per frame (`weights/pose_backend.json`).
- PortableGit is in `%USERPROFILE%\PortableGit`; GitHub sign-in is cached by Git Credential Manager.
- **PostgreSQL 16.16 (portable)** is in `%USERPROFILE%\pg` (data in `pg\data`, localhost:5432 only).
  It holds database `guardianai` with login `guardian`; `.env` (git-ignored) points Django at it. 33 tests pass on it.
  It contains 4 real fall incidents from replaying Demo_Clips (2026-12-03). Backup: `FYP-2\guardianai_postgres_backup_2026-12-03.sql`.
  The server does not start by itself after a reboot:
  `& "$env:USERPROFILE\pg\pgsql\bin\pg_ctl.exe" -D "$env:USERPROFILE\pg\data" -l "$env:USERPROFILE\pg\postgres.log" start`
  To go back to SQLite, remove the `GUARDIAN_DB=postgres` line from `.env`. Local login on both databases: kashan / 123.
- Start: `$env:DJANGO_DEBUG='1'; .venv\Scripts\python manage.py runserver 127.0.0.1:8000 --noreload`.
  The first account registered becomes Administrator.
