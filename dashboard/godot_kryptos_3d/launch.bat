@echo off
if "%GODOT_EXE%"=="" set "GODOT_EXE=godot"
start "" "%GODOT_EXE%" --path "%~dp0"
