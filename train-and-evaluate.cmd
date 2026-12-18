@echo off
call "%~dp0scripts\python.cmd" -u scripts\pipeline.py %*
exit /b %errorlevel%
