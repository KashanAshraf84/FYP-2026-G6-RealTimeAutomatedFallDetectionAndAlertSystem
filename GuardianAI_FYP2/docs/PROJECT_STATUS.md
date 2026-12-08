# Project Status — GuardianAI (FYP-2026-G6)

*Session hand-off file. Read this first in a new session, then `CLAUDE.md`. Last updated: 2026-12-08.*

## Where things stand
- **Phase:** FYP-II, Fall 2026, Sohail University (SoCIS). Supervisor Sir Fida Hussain; co-supervisor Miss Madeeha Zaidi.
- **Team:** Kashan M. Ashraf (group lead; video processing + development), Umer Ahmed (AI model + testing), Imran Arain (UI design, SRS/SDS).
- **Done:** FYP-II mid presentation on 2026-12-04. **Next:** supervisor meeting 2026-12-11 (weekly log 08); log-07 tasks due 2026-12-10.
- **Built:** Django web app (monitor wall, cameras, incident review, reports, settings, roles, audit, e-mail log) and the AI pipeline
  YOLOv8n-Pose → multi-person tracker → FallNet v2 CNN-LSTM; alert = fall score ≥ 0.80 on 3 frames, 30 s cooldown.
  A browser copy runs on the Hugging Face Space (ONNX Runtime Web).
- **Alerts today:** dashboard record + on-screen toast + buzzer sound (any open page), optional browser notification,
  optional **e-mail with snapshot** (real Gmail sending works on the office PC since 2026-12-08).
- **Everything is pushed:** GitHub commits `272c70a` (code) and `cb83fd2` (docs) on 2026-12-08, and the live Space (2026-12-08).

## Numbers to quote (leave-one-subject-out, GMDCSA-24, 160 clips, 5 FPS)
| Measure | Result |
|---|---|
| Falls detected | 69 / 79 (87.3%) |
| ADL clips with a false alarm | 7 / 81 (8.6%) |
| Alert delay after fall start | median 1.71 s, 90th percentile 2.38 s (1.36 s at 15 FPS) |
| Pose speed | 21 ms/frame OpenVINO (Intel UHD), 52 ms PyTorch CPU; classifier 2.8 ms |
| Load | 4 webcams at ~4.2 analysed frames/s each |
| Tests | 37 Django + 10 tracker tests pass (2026-12-08, SQLite); 15 manual cases pass |

Do not quote any other accuracy figure. See `docs/MODEL_CARD.md` and `training/results/`. The model has **not** changed since
the presentation; all December work is in the app around it.

## Links
- Code: https://github.com/KashanAshraf84/FYP-2026-G6-RealTimeAutomatedFallDetectionAndAlertSystem (folder `GuardianAI_FYP2/`)
- Live browser app: https://kashan84-guardianai-fyp2.static.hf.space/index.html (demo accounts in `README.md`)
- Weekly logs 01–07 and the proposal are kept outside the repo (on the team lead's PC).

## Progress timeline (FYP-II)
| Date | Progress |
|---|---|
| Sep 2026 | Django app skeleton, roles, camera/incident workflow, detector contract, 18 tests (`docs/ACCEPTANCE.md`). |
| Oct–Nov 2026 | FallNet v2 trained on GMDCSA-24 (LOSO, 160 clips); multi-person tracker; OpenVINO/DirectML pose backends; browser app on HF Space (2026-11-13); PostgreSQL option; accounts (lockout, reset codes, user admin). |
| 2026-12-03 | Live URL checked on the office PC; PostgreSQL set up (port 5432) with 4 real incidents from replayed clips; GitHub root README updated for FYP-II. |
| 2026-12-04 | **FYP-II mid presentation** (live URL demo). |
| 2026-12-07 | E-mail log + retries, fall alert e-mail with snapshot, buzzer + bell, live incident list on the camera page, collapsible sidebar, local time zone. Migration 0003 applied. |
| 2026-12-08 | Real Gmail sending set up; six-box reset code; Settings save/test fix; browser app published; Git installed; pushed to GitHub. |

## What changed on 2026-12-07 / 12-08 (details)
- **E-mail log** (table `monitor_emaillog`, migration `0003_email_log`, code `monitor/mailer.py`): every mail (fall alert, reset code,
  test) is saved first (queued, scheduled_at), then sent; a failure is retried 3 times (15/30/60 s), then marked `failed` with
  error_code, error_reason (plain language) and error_message. Staff see it on **Notifications** (also in Django admin).
  Reset codes are masked (`******`) in the log; snapshots are never stored. Leftover retries after a restart: `manage.py send_pending_emails`.
- **SMTP setup:** the app switches to real SMTP automatically when `EMAIL_HOST_USER` + `EMAIL_HOST_PASSWORD` are in `.env`
  (Gmail default smtp.gmail.com:587 TLS; port 465 = SSL; sender = that mailbox). The office PC uses a **dedicated project Gmail**
  (not a personal account). Earlier "e-mail not sending" was simply console mode (no credentials). Settings shows REAL E-MAIL / CONSOLE ONLY.
- **Fall alert e-mail:** Settings > "Send fall alerts by e-mail" (off by default; **turned ON on the office Postgres 2026-12-08**),
  To + Cc + Bcc, "Attach snapshot". Content: local time, camera + CAM id, location, person ID, score + alert rule, incident number
  and review link, model version, snapshot with the person boxed in red (rendered in memory). Demo incidents never e-mail.
  Sent in a background thread, so SMTP does not stall frames.
- **Settings fix (12-08):** "Send test e-mail" used to be a separate form, so ticking the e-mail box and pressing it never saved the tick.
  Now the button is **"Save & send test e-mail"** (saves first) and the panel shows "Fall alerts by e-mail: ON/OFF".
- **Alarm:** Web Audio buzzer (~6 s) + toast on every new alert, on any page, once per alert per tab. 🔔 bell in the top bar turns it
  on/off per device (pulses until the browser allows sound; one click on the page is needed). Clicking the toast silences it.
  There was no buzzer in the code before this.
- **Camera page:** "Recent incidents" refreshes live (`/cameras/<id>/events/`, every 3 s and immediately on a new alert).
- **Sidebar:** ☰ button collapses it to an icon rail (remembered per device). Django app and browser app.
- **Password reset:** the 6-digit code is entered in six boxes (`static/otp-input.js`; auto-advance, backspace, paste of the whole code).
  The hidden real field keeps the server unchanged. The browser app has no reset-code screen (its accounts are local).
- **Time zone:** `GUARDIAN_TIME_ZONE`, default `Asia/Karachi` (was UTC, so server-rendered times were 5 h off).
- **Share package (12-08):** `MAKE_SHARE_PACKAGE.bat` → `deploy/make_share_package.py` builds `FYP-2\GuardianAI_share_<date>.zip`
  (project + README_FIRST.txt + a `.env` with only EMAIL_* / time zone / detector keys, no DB keys → SQLite). Receiver: install Python 3.12,
  unzip, double-click `run.bat`. Why it was needed: `.env` is git-ignored, so the Gmail login never travels with GitHub copies.
  Tested by unzipping to an empty folder: SQLite created inside it, REAL e-mail mode, Postgres untouched.
- **Helper:** `FINISH_SETUP.bat` → `deploy/finish_setup.py`: asks for the Gmail address + app password (tests the login, writes only
  those two keys to `.env`) and an HF write token (used once to publish, not saved). Secrets can be copied and then read from the
  clipboard (pasting into hidden prompts did not work).
- **Browser app:** same buzzer, bell and sidebar toggle; published 2026-12-08 (live `app.js` verified identical to local).
  `test_parity.mjs` / `test_browser.mjs` could not run on the office PC (`onnxruntime-node` missing); tracker/feature files were not touched.
- **Verified:** `manage.py check`; 37 + 10 tests on SQLite; headless Chrome checks of the live list, alarm, sidebar, Settings,
  Notifications and six-box code; real Gmail login + test e-mail + reset-code e-mails sent (EmailLog rows 1–3 `sent`).
  The user confirmed buzzer and notification work on a fall from an uploaded video. A fall e-mail with snapshot still needs one
  confirmed real run after the Settings fix.

## Open work
From weekly log 07 (due 2026-12-10):
1. Post-fall immobility check (cuts push-up and bed false alarms); retest on all 160 clips.
2. Stricter new-ID rule for objects (ghost box on hanging clothes, clip S2 ADL-05, browser build).
3. Threaded RTSP reader with auto-reconnect; test with an IP camera (none available yet).
4. ERD in the SDS (Imran) — now also include the `monitor_emaillog` table.
5. Before any final/public demo: `DJANGO_DEBUG=0`, `GUARDIAN_REGISTRATION_APPROVAL=1`, new secret key, demo passwords not reused.

Added 2026-12-08:
6. Confirm one real fall e-mail with snapshot arrives (upload video → fall → inbox/spam; check Notifications > e-mail log).
7. Hospital pilot: decide whether snapshots of patients may be e-mailed through Gmail at all (privacy approval); see KNOWN_ISSUES S10.
8. Bring `docs/ACCEPTANCE.md` (September, 18 tests) up to date if the panel needs it.

## Known failure groups (model)
Falls onto or off a bed (6 misses), fall from the first frame (2), low light (1), clip ends too early (1);
false alarms from lying down quickly or push-ups (7 ADL clips).

## Salah / sleeping check (2026-12-03, informal)
These clips were AI-generated (Google Flow) and played through the local Django app. They are not real data.
- A slow lie-down on a bed showed NORMAL.
- Salah with rukooh and sujood showed FALL, a false alarm. The training data (GMDCSA-24) contains no prayer.
- In GMDCSA-24, 4 of 10 lie-down-to-sleep clips and 3 of 4 push-up clips raised false alarms; these are all 7 of the false alarms.
- Planned fix: record real local salah and sleep clips, label them normal, and retrain as a new model version (update MODEL_CARD).
  Add bed zones and a post-fall check.

## Gaps between the proposal and the build (be ready to explain)
The FYP-I proposal form lists MediaPipe, a rule engine, TensorFlow/Keras LSTM, a Tkinter/PyQt desktop dashboard, UR Fall + MCFD data,
a 70/15/15 split, ≥ 90% accuracy/recall and ≥ 15 FPS. The build uses YOLOv8-Pose, a PyTorch CNN-LSTM, a Django web dashboard and GMDCSA-24
with leave-one-subject-out testing. The reason: real labelled video, a CPU-only laptop and subject-disjoint evaluation (see logs 01–03).

## Databases
- Django `.env` points at the **main** PostgreSQL in `%USERPROFILE%\pg`, port **5432**, database `guardianai` (protected, see CLAUDE.md).
  Migration 0003 applied 2026-12-07 after backup `FYP-2\guardianai_postgres_backup_2026-12-07_before_0003.sql`.
  It holds 6 real incidents (4 from 12-03, 2 from 12-08 video tests) and the e-mail log.
  It does not start after a reboot:
  `& "$env:USERPROFILE\pg\pgsql\bin\pg_ctl.exe" -D "$env:USERPROFILE\pg\data" -l "$env:USERPROFILE\pg\postgres.log" start`
- `FYP-2\GuardianAI_PostgreSQL\START_DATABASE.bat` starts a **portable snapshot** (made for a teammate) on port **5433**, a 2026-12-03 copy,
  **not** migrated to 0003. Starting it does not make the local app work (confusion seen 2026-12-07).
- `instance/guardianai.db` (SQLite) is also not migrated to 0003. Run `manage.py migrate` before using either copy with the new code.
- To go back to SQLite, remove the `GUARDIAN_DB=postgres` line from `.env`. Local login on both databases: kashan / 123 (local only).

## Publishing and pushing (how it was done 2026-12-08)
- **Live Space:** `deploy/publish_static.py` with a Hugging Face **write** token in `HF_TOKEN` (or run `FINISH_SETUP.bat`).
  The token used on 12-08 was pasted in chat; the user was advised to delete it on huggingface.co.
- **GitHub:** Git for Windows installed per user (`%LOCALAPPDATA%\Programs\Git\cmd\git.exe`; an older PortableGit is in `%USERPROFILE%\PortableGit`).
  The sign-in is cached in Windows Credential Manager. Push from the local clone `FYP-2\FYP-2026-G6-github`: robocopy the working
  folder into its `GuardianAI_FYP2\` (exclude `.venv __pycache__ instance .vscode demo_media logs .env kernel.errors.txt`), commit only
  `GuardianAI_FYP2`, push `main`. Not pushed on purpose: `demo_media/` (people on video) and `weights/pose_onnx/` (38 MB, can be re-exported).
  The clone's root `.gitattributes`, `.gitignore`, `CLAUDE.md` show line-ending-only changes; leave them uncommitted.

## Documentation drift (not yet fixed)
- `docs/ACCEPTANCE.md` is from September (18 tests); kept as a historical record.
- Fixed 2026-12-08: KNOWN_ISSUES test counts and time-zone item; README/TECHNICAL_OVERVIEW/ARCHITECTURE e-mail and alarm text.

## Live URL check (2026-12-03, office PC: Core i5-6500, Intel HD 530, Chrome)
- Test method: Chrome driven by Playwright, with GMDCSA-24 clips played as a fake webcam on camera 1.
- WebGPU: 480 px model, 120–150 ms per frame, 5.0–5.5 frames/s analysed, page smooth (median frame 16 ms), no console errors.
- GPU disabled: WebAssembly with 4 threads, about 170 ms per frame, 3–4.7 frames/s.
- The normal clip stayed NORMAL. Fall clips went NORMAL → WARNING → FALL, and incidents were recorded.
  A second fall by the same person within 30 s does not alert (per-person cooldown; adjustable in Settings).
- Backup demo clips (GMDCSA-24, MIT licence) are in `FYP-2\Demo_Clips\` on the office PC, outside the repo.

## Environment notes (team lead's office PC, updated 2026-12-08)
- Python 3.12.8, with `.venv` holding requirements-ai.txt (torch 2.15 CPU, ultralytics 8.4.226, openvino 2026.5, Django 5.2.20, huggingface_hub).
- Pose backend chosen: OpenVINO on Intel HD 530, about 30 ms per frame (`weights/pose_backend.json`).
- PostgreSQL 16.16 (portable) in `%USERPROFILE%\pg` (see Databases).
- `.env` (git-ignored, never read by Claude) holds the DB settings and the project Gmail login.
- Start: `$env:DJANGO_DEBUG='1'; .venv\Scripts\python manage.py runserver 127.0.0.1:8000 --noreload`
  (Claude starts it in its own window titled "GuardianAI server (close to stop)"). The first account registered becomes Administrator.
- Backups outside the repo: `FYP-2\backup_before_alert_changes_2026-12-07\` (Django files before the 12-07 changes) and the SQL dumps above.
