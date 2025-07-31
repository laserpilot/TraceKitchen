#!/usr/bin/env python3
"""Launch script for OptiTrace web application."""

import sys
import subprocess
from pathlib import Path

def main():
    """Launch the Streamlit web application."""
    # Get the path to the web app
    src_dir = Path(__file__).parent / "src"
    webapp_path = src_dir / "web_app.py"
    
    if not webapp_path.exists():
        print(f"Error: Web app not found at {webapp_path}")
        sys.exit(1)
    
    # Set PYTHONPATH to include src directory
    import os
    env = os.environ.copy()
    env['PYTHONPATH'] = str(src_dir)
    
    print("🎨 Starting OptiTrace Web Interface...")
    print("📱 Opening in your default browser...")
    print("🔧 Use Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(webapp_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], env=env)
    except KeyboardInterrupt:
        print("\n👋 OptiTrace web interface stopped.")
    except Exception as e:
        print(f"Error launching web app: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()