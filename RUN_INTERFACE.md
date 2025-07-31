# 🚀 Running the OptiTrace Web Interface

## Quick Start (Recommended)

### Option 1: Automated Setup & Run
```bash
python setup_and_run.py
```
This script will:
- Check for required dependencies
- Install missing packages if needed
- Launch the web interface automatically

### Option 2: Manual CLI Launch
```bash
cd src
python main.py web
```

### Option 3: Direct Streamlit Launch
```bash
python run_webapp.py
```

## 📋 Prerequisites

Make sure you have Python 3.8+ installed. The required packages are:
- `streamlit>=1.28.0,<1.30.0`
- `plotly>=5.15.0,<5.18.0`
- `pandas>=1.5.0`
- Plus all the core OptiTrace dependencies

## 🎯 What You'll See

Once running, the interface provides:

### 🎨 **Interactive Tracing Page**
- Upload images and see real-time vectorization
- Adjust engine parameters with instant preview
- Quality metrics with interactive charts
- Multiple export formats (SVG, CSV, JSON, ZIP)

### 🔍 **Engine Comparison Page**
- Side-by-side comparison of all engines
- Performance metrics and quality analysis
- Visual charts and recommendations
- Detailed engine reports

### 🔄 **Batch Processing Page**
- Process multiple images simultaneously
- Preset configurations for different artwork types
- Progress tracking and analytics
- Comprehensive result summaries

### ❓ **Help Page**
- Complete documentation and tips
- Parameter tuning guidance
- Troubleshooting information

## 🌐 Access Information

- **URL**: http://localhost:8501
- **Port**: 8501 (default)
- **Browser**: Opens automatically

## 🛠️ Troubleshooting

### If you get dependency errors:
```bash
pip install -r requirements.txt
```

### If Streamlit won't start:
```bash
# Try updating Streamlit
pip install --upgrade streamlit==1.29.0

# Or use the setup script
python setup_and_run.py
```

### If the interface doesn't load:
1. Check that port 8501 is available
2. Try a different browser
3. Clear browser cache
4. Check terminal for error messages

## 🎉 Features to Test

1. **Upload a test image** from `sample_images/`
2. **Try different engines** (Hybrid, Centerline, Contour)
3. **Adjust parameters** and see real-time updates
4. **Compare engines** on the same image
5. **Process multiple images** in batch mode
6. **Export in different formats** (SVG, CSV, JSON, ZIP)

## 💡 Tips for Best Results

- Use high-contrast images with clean lines
- Start with the Hybrid engine for automatic optimization
- Adjust smoothing and simplification for your artwork style
- Use the Engine Comparison page to find optimal settings
- Try different presets in Batch Processing mode

---

**Enjoy exploring OptiTrace's interactive interface!** 🎨