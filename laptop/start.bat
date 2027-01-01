@echo off
rem Double-click to start the detector on Windows.
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% "%~dp0start.py" %*
pause
