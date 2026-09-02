@echo off
setlocal enabledelayedexpansion

set APP_DIR=C:\Users\asami AVATA\Desktop\Brain
cd /d "%APP_DIR%"

echo Installing minimal Python dependencies...
py -3 -m pip install --upgrade pip
py -3 -m pip install Flask pandas numpy opencv-python matplotlib pillow joblib scikit-learn

echo.
echo Running app loader test...
py -3 app_load_test_absolute.py

if exist "%APP_DIR%\app_load_test_absolute.log" (
    echo.
    echo ===== LOG OUTPUT =====
    type "%APP_DIR%\app_load_test_absolute.log"
) else (
    echo.
    echo Log file not found: %APP_DIR%\app_load_test_absolute.log
)

echo.
echo Done.
endlocal
