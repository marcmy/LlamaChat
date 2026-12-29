@echo off
rem Start Tor (SOCKS5 on 127.0.0.1:9050) and keep the window open.
rem Installed with: scoop install tor
tor -f "%USERPROFILE%\scoop\persist\tor\torrc"