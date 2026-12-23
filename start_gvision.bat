@echo off
setlocal
cd /d "%~dp0"

rem Optional machine-local override. This file is ignored by Git.
if exist "gvision_env.local.bat" call "gvision_env.local.bat"

rem The public launcher contains no absolute local path. Set GVISION_PYTHON,
rem use gvision_env.local.bat, or make an environment with the dependencies the default python.
if not defined GVISION_PYTHON (
    where py >nul 2>nul
    if not errorlevel 1 (
        set "GVISION_PYTHON=py"
    ) else (
        where python >nul 2>nul
        if not errorlevel 1 set "GVISION_PYTHON=python"
    )
)
if not defined GVISION_PYTHON (
    echo [GVision] Python interpreter not found.
    echo Set GVISION_PYTHON to your Python executable, or add the project environment to PATH.
    echo Optional: copy gvision_env.local.example.bat to gvision_env.local.bat and edit it.
    pause
    exit /b 1
)

if /I "%GVISION_PYTHON%"=="py" (
    py -3 "app.py" %*
) else (
    "%GVISION_PYTHON%" "app.py" %*
)
if errorlevel 1 (
    echo.
    echo [GVision] The desktop app exited with an error. See the message above.
    pause
)
endlocal
