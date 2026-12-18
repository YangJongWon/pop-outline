@echo off
call "%~dp0scripts\python.cmd" -u scripts\watch.py %*
exit /b %errorlevel%
