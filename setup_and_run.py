#!/usr/bin/env python3
"""Setup and run script for OptiTrace web interface."""

import subprocess
import sys
import os
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed."""
    try:
        import streamlit
        import plotly
        import pandas
        print("✅ Core web dependencies found")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        return False

def install_dependencies():
    """Install required dependencies."""
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False

def run_interface():
    """Run the OptiTrace web interface."""
    print("🎨 Starting OptiTrace Web Interface...")
    
    # Set PYTHONPATH to include src directory
    env = os.environ.copy()
    src_dir = Path(__file__).parent / "src"
    env['PYTHONPATH'] = str(src_dir)
    
    # Launch via CLI
    try:
        subprocess.run([
            sys.executable, str(src_dir / "main.py"), "web"
        ], env=env)
    except KeyboardInterrupt:
        print("\n👋 OptiTrace web interface stopped.")
    except Exception as e:
        print(f"❌ Error: {e}")
        
        # Fallback: try direct streamlit launch
        print("🔄 Trying alternative launch method...")
        webapp_path = src_dir / "web_app.py"
        try:
            subprocess.run([
                sys.executable, "-m", "streamlit", "run", 
                str(webapp_path),
                "--server.port", "8501",
                "--server.address", "localhost",
                "--browser.gatherUsageStats", "false"
            ], env=env)
        except Exception as e2:
            print(f"❌ Failed to launch: {e2}")

def main():
    """Main setup and run function."""
    print("🚀 OptiTrace Web Interface Setup")
    print("=" * 40)
    
    if not check_dependencies():
        if input("Install missing dependencies? (y/n): ").lower().startswith('y'):
            if not install_dependencies():
                sys.exit(1)
        else:
            print("❌ Cannot run without dependencies")
            sys.exit(1)
    
    print("\n🌟 OptiTrace Features Available:")
    print("  • Interactive tracing with real-time preview")
    print("  • Engine comparison and optimization")
    print("  • Batch processing with parallel execution")
    print("  • Advanced export options (SVG, CSV, JSON, ZIP)")
    print("  • Quality metrics and visualization")
    
    print("\n📱 The interface will open in your browser")
    print("🔧 Use Ctrl+C to stop the server")
    print("-" * 40)
    
    run_interface()

if __name__ == "__main__":
    main()