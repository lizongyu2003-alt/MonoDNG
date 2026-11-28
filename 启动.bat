@echo off
setlocal
rem ===========================================================
rem  MonoDNG launcher
rem  Priority: bundled runtime -> DSH runtime -> python on PATH
rem  Keep this file ASCII-only: cmd.exe reads .bat in the OEM
rem  codepage, so non-ASCII comments would break the script.
rem ===========================================================
set "APP=%~dp0app.py"
set "PY="

rem 1) runtime shipped inside this folder (portable)
if exist "%~dp0runtime\pythonw.exe" set "PY=%~dp0runtime\pythonw.exe"
if not defined PY if exist "%~dp0runtime\python.exe" set "PY=%~dp0runtime\python.exe"

rem 2) dev-machine runtime
if not defined PY if exist "%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\pythonw.exe" (
    set "PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\pythonw.exe"
)

rem 3) python on PATH
if not defined PY (
    for %%C in (pythonw.exe python.exe) do (
        if not defined PY (
            for /f "delims=" %%P in ('where %%C 2^>nul') do (
                if not defined PY (
                    "%%P" -c "import numpy, PIL, tkinter" >nul 2>&1 && set "PY=%%P"
                )
            )
        )
    )
)

if not defined PY (
    echo.
    echo   No usable Python found.
    echo   This folder should contain a "runtime" subfolder - do not split the folder.
    echo.
    pause
    exit /b 1
)

start "" "%PY%" "%APP%" %*
