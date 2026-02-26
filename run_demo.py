#!/usr/bin/env python3
"""Launcher script for the Streamlit demo."""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """Launch the Streamlit demo."""
    project_root = Path(__file__).parent
    
    # Check if streamlit is installed
    try:
        import streamlit
        print(f"Streamlit {streamlit.__version__} found")
    except ImportError:
        print("Streamlit not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
    
    # Launch demo
    demo_path = project_root / "demo" / "streamlit_demo.py"
    
    if not demo_path.exists():
        print(f"Demo file not found: {demo_path}")
        sys.exit(1)
    
    print("Launching Streamlit demo...")
    print("Open your browser to http://localhost:8501")
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(demo_path)
    ])

if __name__ == "__main__":
    main()
