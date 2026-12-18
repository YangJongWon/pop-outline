@echo off
call "%~dp0scripts\python.cmd" -u scripts\collect.py %*
exit /b %errorlevel%
