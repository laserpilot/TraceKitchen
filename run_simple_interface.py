#!/usr/bin/env python3
"""Launch script for OptiTrace simple web interface - compatible with older versions."""

import sys
import subprocess
import os
from pathlib import Path

def check_streamlit():
    """Check if Streamlit is installed."""
    try:
        import streamlit
        return True
    except ImportError:
        return False

def install_basic_requirements():
    """Install only the essential requirements for the simple interface."""
    print("📦 Installing basic requirements...")
    
    # Basic requirements that should work with most setups
    basic_packages = [
        "streamlit",
        "pandas",
        "pillow",
        "numpy",
        "scipy",
        "scikit-image",
        "opencv-python",
        "svgwrite",
        "click"
    ]
    
    for package in basic_packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", package
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            print(f"⚠️  Could not install {package}, continuing...")
    
    print("✅ Basic requirements installed")

def main():
    """Launch the simple OptiTrace interface."""
    print("🎨 OptiTrace Simple Interface Launcher")
    print("=" * 40)
    
    # Check and install Streamlit if needed
    if not check_streamlit():
        print("📦 Streamlit not found, installing basic requirements...")
        install_basic_requirements()
        
        # Check again
        if not check_streamlit():
            print("❌ Could not install Streamlit. Please install manually:")
            print("pip install streamlit")
            sys.exit(1)
    
    # Get path to simple web app
    src_dir = Path(__file__).parent / "src"
    webapp_path = src_dir / "simple_web_app.py"
    
    if not webapp_path.exists():
        print(f"❌ Simple web app not found at {webapp_path}")
        sys.exit(1)
    
    # Set PYTHONPATH to include src directory
    env = os.environ.copy()
    env['PYTHONPATH'] = str(src_dir)
    
    print("🚀 Starting OptiTrace Simple Interface...")
    print("📱 This will open in your browser at http://localhost:8501")
    print("🔧 Use Ctrl+C to stop the server")
    print("-" * 40)
    
    try:
        # Launch Streamlit with the simple interface
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(webapp_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], env=env)
    except KeyboardInterrupt:
        print("\n👋 OptiTrace interface stopped.")
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
        print("\n🔧 Manual launch command:")
        print(f"cd {src_dir}")
        print(f"PYTHONPATH={src_dir} streamlit run simple_web_app.py")

if __name__ == "__main__":
    main()