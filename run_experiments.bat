@echo off
echo ========================================
echo FULL PIPELINE: CNN Width Scaling Research
echo ========================================
echo.

REM 1. Проверка окружения
echo [1/5] Checking environment...
py --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    pause
    exit /b 1
)
echo OK: Python found
echo.

REM 2. Установка зависимостей
echo [2/5] Installing dependencies...
py -m pip install -r requirements.txt
echo OK: Dependencies installed
echo.

REM 3. Создание структуры папок
echo [3/5] Creating directory structure...
if not exist "logs" mkdir logs
if not exist "results" mkdir results
if not exist "results\figures" mkdir results\figures
if not exist "results\tables" mkdir results\tables
if not exist "data" mkdir data
echo OK: Directories created
echo.

REM 4. Запуск экспериментов
echo [4/5] Running experiments...
echo This will take significant time (50 epochs per model)
echo.
py experiments/run_experiments.py
if errorlevel 1 (
    echo ERROR: Experiments failed
    pause
    exit /b 1
)
echo OK: Experiments completed
echo.

echo ========================================
echo ALL TASKS COMPLETED SUCCESSFULLY!
echo ========================================
pause