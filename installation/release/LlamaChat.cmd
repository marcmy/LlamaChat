@echo off
title LlamaChat
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\installation\start.ps1" %*
if errorlevel 1 pause
