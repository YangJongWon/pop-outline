@echo off
call "%~dp0scripts\python.cmd" -u scripts\serve.py %*
exit /b %errorlevel%
