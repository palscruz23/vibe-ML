@echo off
echo ========================================
echo  No-Code ML Pipeline Setup Script
echo ========================================
echo.

echo Step 1: Upgrading pip, setuptools, and wheel...
python -m pip install --upgrade pip setuptools wheel
if %errorlevel% neq 0 (
    echo ERROR: Failed to upgrade pip
    pause
    exit /b 1
)
echo ✓ Done
echo.

echo Step 2: Installing Cython...
pip install Cython
if %errorlevel% neq 0 (
    echo ERROR: Failed to install Cython
    pause
    exit /b 1
)
echo ✓ Done
echo.

echo Step 3: Installing core dependencies...
pip install streamlit pandas "numpy<2.0" scikit-learn plotly
if %errorlevel% neq 0 (
    echo ERROR: Failed to install core dependencies
    pause
    exit /b 1
)
echo ✓ Done
echo.

echo Step 4: Installing YData Profiling...
pip install ydata-profiling streamlit-pandas-profiling
if %errorlevel% neq 0 (
    echo ERROR: Failed to install YData Profiling
    pause
    exit /b 1
)
echo ✓ Done
echo.

echo Step 5: Installing Barfi...
pip install barfi
if %errorlevel% neq 0 (
    echo ERROR: Failed to install Barfi
    pause
    exit /b 1
)
echo ✓ Done
echo.

echo Step 6: Installing PyCaret (this may take a few minutes)...
pip install pycaret
if %errorlevel% neq 0 (
    echo WARNING: PyCaret installation failed
    echo The app will work with limited functionality
    echo See INSTALL.md for troubleshooting
    echo.
) else (
    echo ✓ Done
    echo.
)

echo ========================================
echo  Installation Complete!
echo ========================================
echo.
echo To run the application:
echo   streamlit run app_with_barfi.py
echo.
echo For guided mode only:
echo   streamlit run app.py
echo.

pause
