@echo off
setlocal enabledelayedexpansion

set APP_DIR=C:\Users\asami AVATA\Desktop\Brain
set LOG_FILE=%APP_DIR%\app_load_test_absolute.log
set SCRIPT=%APP_DIR%\app_load_test_absolute.py

cd /d "%APP_DIR%"

echo Running app loader script...
py -3 "%SCRIPT%"
if %ERRORLEVEL% neq 0 (
    echo.
    echo Python script failed with exit code %ERRORLEVEL%.
    echo Check that Python is installed and accessible via py.
    goto :EOF
)

echo.
echo Log output:
if exist "%LOG_FILE%" (
    type "%LOG_FILE%"
) else (
    echo Log file not found: %LOG_FILE%
)

echo.
echo Done.
endlocal
