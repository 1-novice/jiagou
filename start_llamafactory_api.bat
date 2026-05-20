@echo off
echo ========================================
echo LLaMA-Factory API Server Launcher
echo ========================================
echo.

set MODEL_PATH=D:\qwenmodel
set PYTHONPATH=D:\LLaMA-Factory

echo Starting LLaMA-Factory API server...
echo Model: %MODEL_PATH%
echo URL: http://localhost:8001
echo.

cd /d D:\LLaMA-Factory
python -m llamafactory.api.app ^
    --model_name_or_path "%MODEL_PATH%" ^
    --template qwen2 ^
    --quantization_bit 4 ^
    --port 8001 ^
    --server_name 0.0.0.0

pause
