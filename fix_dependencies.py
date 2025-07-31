#!/usr/bin/env python3
"""Fix dependency compatibility issues for OptiTrace web interface."""

import subprocess
import sys

def fix_dependencies():
    """Fix the Streamlit/Plotly compatibility issue."""
    print("🔧 Fixing dependency compatibility issues...")
    
    packages_to_install = [
        "plotly>=5.0.0",
        "streamlit>=1.28.0,<=1.35.0",  # Use a stable range
        "pandas>=1.5.0"
    ]
    
    for package in packages_to_install:
        print(f"📦 Installing {package}...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--upgrade", package
            ])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False
    
    return True

def test_imports():
    """Test if the problematic imports work."""
    try:
        import streamlit as st
        import plotly.graph_objects as go
        import plotly.express as px
        import pandas as pd
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    print("🚀 OptiTrace Dependency Fix")
    print("=" * 30)
    
    if not fix_dependencies():
        print("❌ Failed to fix dependencies")
        sys.exit(1)
    
    print("\n🧪 Testing imports...")
    if test_imports():
        print("\n🎉 Dependencies fixed successfully!")
        print("You can now run: python run_webapp.py")
    else:
        print("\n❌ Still having issues. Try manual installation:")
        print("pip install --upgrade plotly>=5.0.0")
        print("pip install --upgrade streamlit>=1.28.0,<=1.35.0")

if __name__ == "__main__":
    main()