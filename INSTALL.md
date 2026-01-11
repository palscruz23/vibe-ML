# Installation Guide for Windows

## Quick Installation (Recommended)

### Option 1: Step-by-Step Installation

This approach installs packages in order to avoid dependency conflicts:

```bash
# 1. Upgrade pip and install build tools
pip install --upgrade pip setuptools wheel

# 2. Install Cython first (required for some PyCaret dependencies)
pip install Cython

# 3. Install core dependencies
pip install streamlit pandas numpy scikit-learn plotly

# 4. Install YData Profiling
pip install ydata-profiling streamlit-pandas-profiling

# 5. Install Barfi
pip install barfi

# 6. Install PyCaret (this may take a few minutes)
pip install pycaret
```

### Option 2: Using requirements-minimal.txt

```bash
pip install --upgrade pip setuptools wheel
pip install Cython
pip install -r requirements-minimal.txt
```

### Option 3: Using Conda (Recommended for Windows)

If you're having issues with pip, try conda:

```bash
# Create a new conda environment
conda create -n ml-pipeline python=3.9 -y
conda activate ml-pipeline

# Install packages
conda install -c conda-forge streamlit pandas numpy scikit-learn plotly -y
pip install ydata-profiling streamlit-pandas-profiling barfi pycaret
```

## Troubleshooting Common Issues

### Issue 1: pmdarima build error

**Error**: `Failed to build pmdarima==2.0.4`

**Solutions**:

1. **Install Visual C++ Build Tools**:
   - Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Install "Desktop development with C++"
   - Restart your terminal

2. **Use pre-built wheel**:
   ```bash
   pip install --only-binary :all: pmdarima
   ```

3. **Skip pmdarima** (PyCaret will work without it for most tasks):
   ```bash
   pip install pycaret --no-deps
   pip install pandas numpy scikit-learn
   ```

### Issue 2: numpy version conflict

**Error**: `numpy 2.x is not compatible`

**Solution**:
```bash
pip install "numpy<2.0.0"
```

### Issue 3: Long installation time

PyCaret has many dependencies. This is normal and can take 5-10 minutes.

**Solution**: Be patient or install in background:
```bash
pip install pycaret > install_log.txt 2>&1 &
```

### Issue 4: Memory error during installation

**Solution**: Increase pip cache or install packages one by one:
```bash
pip install --no-cache-dir pycaret
```

## Verify Installation

Run this Python script to verify everything is installed:

```python
import streamlit
import pandas
import numpy
import ydata_profiling
import barfi
import pycaret

print("✅ All packages installed successfully!")
print(f"Streamlit: {streamlit.__version__}")
print(f"Pandas: {pandas.__version__}")
print(f"PyCaret: {pycaret.__version__}")
```

Save as `check_install.py` and run:
```bash
python check_install.py
```

## Running the Application

Once installed successfully:

```bash
# Full version with visual workflow
streamlit run app_with_barfi.py

# Simple version (if Barfi has issues)
streamlit run app.py
```

## Minimal Installation (Without PyCaret)

If PyCaret installation keeps failing, you can use a limited version:

```bash
pip install streamlit pandas numpy scikit-learn plotly ydata-profiling streamlit-pandas-profiling barfi
```

Then I can create a version that uses scikit-learn directly instead of PyCaret.

## Alternative: Use Docker

For the easiest setup, use Docker:

```bash
# Pull and run (coming soon)
docker pull vibeml/ml-pipeline
docker run -p 8501:8501 vibeml/ml-pipeline
```

## Alternative: Use Google Colab

If local installation fails, you can run this in Google Colab:

1. Go to https://colab.research.google.com/
2. Upload the notebook (coming soon)
3. Run all cells

## Still Having Issues?

1. Check Python version: `python --version` (Recommended: Python 3.8-3.10)
2. Check pip version: `pip --version` (Should be >= 22.0)
3. Try using a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   pip install -r requirements.txt
   ```

4. Open an issue on GitHub with:
   - Your Python version
   - Your OS version
   - Full error message
   - Output of `pip list`

## Recommended Setup for Best Experience

```bash
# 1. Use Python 3.9 (most compatible)
python --version  # Should show 3.9.x

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install build tools
pip install setuptools wheel Cython

# 5. Install in order
pip install streamlit pandas "numpy<2.0" scikit-learn plotly
pip install ydata-profiling streamlit-pandas-profiling
pip install barfi
pip install pycaret

# 6. Run the app
streamlit run app_with_barfi.py
```

Good luck! 🚀
