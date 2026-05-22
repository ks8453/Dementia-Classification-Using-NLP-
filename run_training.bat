@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo Dementia Classification - Training
echo ========================================
echo.
echo Applying runtime safety environment variables...
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_MAX_THREADS=1
set TOKENIZERS_PARALLELISM=false
set CUDA_VISIBLE_DEVICES=
set USE_TF=0
set TRANSFORMERS_NO_TF=1
set TF_ENABLE_ONEDNN_OPTS=0
echo Done.
echo.
echo Installing dependencies...
venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Starting model training...
venv\Scripts\python.exe train_models.py
echo.
echo Training completed!
pause
