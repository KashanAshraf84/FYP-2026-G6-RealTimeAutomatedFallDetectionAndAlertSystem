@echo off
rem Double-click: build a ready-to-send ZIP for another PC (see deploy\make_share_package.py).
cd /d "%~dp0"
".venv\Scripts\python.exe" deploy\make_share_package.py
