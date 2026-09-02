@echo off
setlocal enabledelayedexpansion

REM Create a conda environment for the Brain project with Python 3.8 and TensorFlow 2.6.
REM Run this from the project root: create_tf26_env.bat

set ENV_NAME=brain-tf26
set ROOT_DIR=%~dp0
cd /d "%ROOT_DIR%"
echo Creating Conda environment %ENV_NAME% with Python 3.8...
conda create -n %ENV_NAME% python=3.8 -y
if errorlevel 1 (
    echo ERROR: conda create failed. Make sure Conda is installed and on PATH.
    goto end
)

echo Activating %ENV_NAME%...
call conda activate %ENV_NAME%
if errorlevel 1 (
    echo ERROR: conda activate failed. Use Anaconda Prompt or ensure conda is available.
    goto end
)

echo Installing TensorFlow 2.6 and h5py...
conda install -c conda-forge tensorflow=2.6.0 h5py -y
if errorlevel 1 (
    echo ERROR: Failed to install TensorFlow and h5py.
    goto end
)

echo Installing remaining runtime dependencies from requirements.txt...
python -m pip install --upgrade pip
python -m pip install -r "%ROOT_DIR%requirements.txt"
if errorlevel 1 (
    echo ERROR: Failed to install pip requirements.
    goto end
)

echo.
echo DONE. To use the environment:
echo     conda activate %ENV_NAME%
echo then run:
echo     python app_load_test.py
echo     python -c "import app; app.load_models(); print(list(app.MODELS.keys()))"

:end
endlocal
