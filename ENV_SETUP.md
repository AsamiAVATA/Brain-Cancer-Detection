**Objective**: Create a reproducible Conda environment with Python 3.8 and TensorFlow 2.6 so the original .h5 Keras models can be loaded.

Steps (Windows, recommended)

1. Open Anaconda Prompt (or PowerShell with conda available).
2. Run the PowerShell script (from project root):

```powershell
scripts\create_tf26_env.ps1
```

Manual commands (copy/paste alternative):

```powershell
conda create -n tf26 python=3.8 -y
conda activate tf26
conda install -c conda-forge tensorflow=2.6.0 h5py -y
python -m pip install -r requirements.txt
```

Validate model loading:

```powershell
cd "C:\Users\asami AVATA\Desktop\Brain"
python try_load_weights.py
# then (optional)
python -c "import app; app.load_models(); print(list(app.MODELS.keys()))"
```

Notes and troubleshooting
- If `conda` is not available, install Miniconda or use `mamba` (faster):
  - `mamba create -n tf26 python=3.8 -y`
- If network/PyPI access is restricted, install packages offline or on a machine with internet, then copy the environment (use `conda pack`).
- On Windows, run Anaconda Prompt as Administrator if permission errors occur.

Alternative (no Conda):
- I can extract model-builder code from `Brain_Tumor_Detection_Complete.ipynb` into `models/builders.py` and a runner that attempts `load_weights(..., by_name=True)`. This may work if weights are compatible by-name.

If you want, run the script now and paste the output here — I will interpret results and proceed.