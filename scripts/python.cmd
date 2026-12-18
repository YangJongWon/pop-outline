@echo off
setlocal
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
if defined POP_OUTLINE_PYTHON (
  "%POP_OUTLINE_PYTHON%" %*
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" %*
) else (
  "..\kigenocr\.venv\Scripts\python.exe" %*
)
exit /b %errorlevel%
