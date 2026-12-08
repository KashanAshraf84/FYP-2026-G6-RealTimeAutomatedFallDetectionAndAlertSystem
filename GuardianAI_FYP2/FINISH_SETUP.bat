@echo off
rem Double-click: turn on real e-mail and publish the live URL (see deploy\finish_setup.py).
cd /d "%~dp0"
".venv\Scripts\python.exe" deploy\finish_setup.py
