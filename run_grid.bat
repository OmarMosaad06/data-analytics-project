@echo off
rem Windows version of run_grid.sh. First run: creates a private Python environment in .venv. Then runs the Grid Search.
rem Double-click it, or from a terminal: run_grid.bat KNN SVM
cd /d "%~dp0"
if exist .venv\ready goto run
echo First run: installing the Python packages ...
py -3 -m venv .venv || python -m venv .venv || goto failed
.venv\Scripts\python.exe -m pip install -q scikit-learn==1.7.2 pandas openpyxl matplotlib seaborn || goto failed
echo ok> .venv\ready
:run
if "%CORES%"=="" set /p CORES=How many processor cores to use? (press Enter for 4): 
if "%CORES%"=="" set CORES=4
set PYTHONWARNINGS=ignore
.venv\Scripts\python.exe run_grid_search.py %*
pause
exit /b
:failed
echo Setup failed. Is Python installed? Get it from https://www.python.org/downloads/
pause
