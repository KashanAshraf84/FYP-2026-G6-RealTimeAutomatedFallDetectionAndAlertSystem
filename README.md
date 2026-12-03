# GuardianAI - Real-Time Automated Fall Detection and Alert System

Final Year Project (BS Computer Science), Sohail University, School of Computing & Information Sciences
Group ID: FYP-2026-G6 · Supervisor: Sir Fida Hussain · Co-supervisor: Miss Madeeha Zaidi

**Live demo (runs in your browser, nothing uploaded): https://kashan84-guardianai-fyp2.static.hf.space/index.html**
Demo accounts: `kashan` / `123` (administrator) and `caregiver` / `123`. These are public demo passwords; never reuse them.

## What this project is about

In many homes and hospitals in Pakistan, elderly people and patients are not watched closely enough, so a fall can
go unnoticed for a long time. GuardianAI adds fall detection to an ordinary camera (webcam, CCTV/IP camera or a recorded
video). No wearable sensor is needed. When a fall is confirmed, it alerts caregivers and records the incident so staff can review it.

## Team

| Name | Roll No | Role |
|---|---|---|
| Kashan M. Ashraf (Group Leader) | BSCS-01007 | Video Processing + Development |
| Umer Ahmed | BSCS-01011 | AI Model + Testing |
| Imran Arain | BSCS-01014 | UI Design + Development |

## Status

- **FYP-II (current):** the GuardianAI web application with a trained fall-detection model is in [`GuardianAI_FYP2/`](GuardianAI_FYP2/).
  It has been tested end to end: automated tests, manual test cases, and a replay of all 160 dataset videos.
- **FYP-I (complete):** the first prototype (Flask dashboard, rule-based engine) is kept in `src/` for reference.
  It was demonstrated at Checkpoint-2.

## How it works (FYP-II)

```
camera / video frame
  -> YOLOv8n-Pose            finds every person and 17 body keypoints
  -> multi-person tracker    gives each person a stable ID (P1, P2, ...)
  -> 2-second motion window  62 features per step (body shape, motion, torso angle)
  -> FallNet v2 (CNN-LSTM)   normal / warning / fall, with a confidence score
  -> alert rule              fall score >= 0.80 on 3 frames in a row, 30 s cooldown per person
  -> incident                saved with its evidence; dashboard alert (+ optional e-mail); caregiver reviews it
```

Two ways to run it:

| | Django web application | Browser version (live demo) |
|---|---|---|
| Where the AI runs | On the server (PyTorch / OpenVINO) | In the visitor's browser (ONNX Runtime Web: WebGPU or WebAssembly) |
| Cameras | Browser webcam, video files, USB/RTSP camera worker | Webcam and video files |
| Data | SQLite or PostgreSQL, user roles, audit log | Stays in the visitor's browser |

Main features: sign-in with roles (Administrator / Operator / Caregiver), monitor wall for several cameras,
person boxes with live NORMAL / WARNING / FALL labels, incident review (Open -> Acknowledged -> Resolved / False alarm)
with notes, CSV export, reports, notifications, adjustable detection settings, and an audit log.
Raw video frames are never saved.

## Results

The model was trained and tested on the **GMDCSA-24** dataset (4 people, 79 fall videos and 81 daily-activity videos).
Testing was **leave-one-subject-out**: every video was judged by a model that had never seen that person.
Each video was replayed at 5 frames/s through the same alert rule the app uses.

| Measure | Result |
|---|---|
| Falls detected | **69 / 79 (87.3%)** |
| Daily-activity videos with a false alarm | **7 / 81 (8.6%)** |
| Time from start of fall to alert | median **1.71 s** (90% within 2.38 s) |
| Pose model speed | 21 ms per frame (OpenVINO, Intel UHD laptop GPU); 52 ms on the CPU |
| Several cameras | 4 webcams at about 4 analysed frames/s each |
| Automated tests | 33 web-app tests + 10 tracker tests pass; 15 manual test cases pass |

Known weak spots: falls onto or off a bed, people lying down quickly or doing push-ups (the main source of false alarms), and low light.
Next planned fix: a post-fall immobility check (alert only if the person stays down).
This is a student project, not a certified medical device.

## Why the approach changed from the proposal and FYP-I

The proposal planned MediaPipe pose, a rule-based engine, a TensorFlow/Keras LSTM and a Tkinter/PyQt desktop dashboard.
Each change was made for a measured or practical reason:

1. **The FYP-I rule did not measure posture.** It mostly reacted to how fast a person dropped (more than 20 px/frame).
   A quick hand or head movement could raise a "fall", and a slow fall could be missed. This was recorded as a known limitation (SDS section 12.2).
   FYP-I's neural network was trained on synthetic data only, so it had no real accuracy figure.
2. **Real, labelled videos were needed to measure accuracy honestly.** GMDCSA-24 has the exact time of every fall,
   so the model could learn the motion of a real fall and be tested on people it had never seen.
   It was also small enough to train on a laptop CPU (no GPU was available).
3. **YOLOv8-Pose instead of MediaPipe.** It finds every person in the frame in one pass, while the MediaPipe Pose solution in the proposal follows a single person.
   Wards and homes often have more than one person in view. FYP-I had already moved to YOLOv8-Pose.
4. **The model was chosen by experiment.** Three temporal models were trained and tested the same way on all 160 videos.
   CNN-LSTM was chosen because it scored highest on validation data, and it also raised the fewest false alarms:

   | Model | Validation macro-F1 | Falls detected | False alarms (81 normal videos) |
   |---|---|---|---|
   | Bi-LSTM | 0.858 | 69 / 79 | 11 |
   | Transformer | 0.859 | 70 / 79 | 9 |
   | **CNN-LSTM (chosen)** | **0.873** | **69 / 79** | **7** |

   The chosen model is small (about 224,000 parameters) and classifies a window in about 3 ms.
5. **PyTorch instead of TensorFlow/Keras.** YOLOv8 is built on PyTorch, so one framework covers the whole pipeline.
   Both models export to ONNX, which is how the live demo runs inside a browser.
6. **A Django web app instead of a desktop window.** Hospital use needs several staff accounts with different rights,
   incident review, an audit trail and a PostgreSQL database (planned in the proposal), and it must open on any computer or phone on the network.

## How to run

- **No installation:** open the live demo link above, sign in, open **Cameras**, pick a camera and press **Start camera**, or choose a video file.
- **FYP-II web application:** see [`GuardianAI_FYP2/README.md`](GuardianAI_FYP2/README.md) (Windows, Python, `manage.py runserver`).
  The PostgreSQL schema and setup guide are in [`GuardianAI_FYP2/database/`](GuardianAI_FYP2/database/).
- **FYP-I prototype:** `cd src`, `pip install -r requirements.txt`, `python api_server.py`, then open http://127.0.0.1:5000.

## Repository structure

```
GuardianAI_FYP2/  FYP-II application: Django app, AI pipeline, training code and results, browser version, docs
src/              FYP-I prototype (Flask dashboard, rule-based + CNN-LSTM engine)
docs/             SRS and SDS documents
architecture/     architecture diagrams
database/         FYP-I SQLite schema and seed script
deploy/           FYP-I Hugging Face demo versions
presentations/    checkpoint slides and demo Q&A
reports/          proposal
evidence/         screenshots
```

## Documents

| Document | Location |
|---|---|
| Software Requirements Specification v3 | `docs/SRS_document_V3.pdf` |
| Software Design Document v1.0 | `docs/SDS_GuardianAI_v1.0.pdf` |
| Architecture v1.0 | `architecture/Updated_Architecture_v1.0.pdf` |
| Model card (FYP-II model, data, results, limits) | `GuardianAI_FYP2/docs/MODEL_CARD.md` |
| Training pipeline and evaluation method | `GuardianAI_FYP2/training/README.md` |
