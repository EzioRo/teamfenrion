#!/usr/bin/env python3
"""
PulseNet Multi-Disaster Prediction System - Server Startup Script
Comprehensive disaster prediction for floods, heatwaves, cyclones, droughts, landslides, and wildfires
"""

import subprocess
import sys
import os
import time
from pathlib import Path

def print_banner():
    """Display startup banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                          🌪️  PulseNet v2.0  🌪️                          ║
    ║                   Multi-Disaster Prediction System                   ║
    ║                                                                      ║
    ║  🌊 Floods    🌡️ Heatwaves    🌀 Cyclones    🏜️ Droughts           ║
    ║  ⛰️ Landslides    🔥 Wildfires    🛡️ AI-Powered Safety              ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_files():
    """Check if all required files exist"""
    required_files = [
        'main.py',
        'index.html',
        'multi_disaster_model.pkl',
        'multi_disaster_dataset.csv',
        'scaler.pkl',
        'city_type_encoder.pkl',
        'season_encoder.pkl'
    ]

    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)

    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        print("   Please ensure all project files are in the same directory.")
        return False

    print("✅ All required files found!")
    return True

def check_dependencies():
    """Check if all Python dependencies are installed"""
    required_packages = [
        'fastapi', 'uvicorn', 'pandas', 'numpy', 
        'sklearn', 'joblib', 'pydantic', 'requests'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("   Please run: pip install -r requirements.txt")
        return False

    print("✅ All dependencies installed!")
    return True

def start_server():
    """Start the FastAPI server"""
    print("🚀 Starting PulseNet Multi-Disaster Prediction API...")
    print()
    print("🌐 Frontend: Open index.html in your web browser")
    print("📡 Backend API: http://127.0.0.1:8000")
    print("📚 API Documentation: http://127.0.0.1:8000/docs") 
    print("🩺 Health Check: http://127.0.0.1:8000/health")
    print()
    print("📋 Available Endpoints:")
    print("   • GET  /                    - API information")
    print("   • POST /predict            - Advanced disaster prediction")
    print("   • POST /predict-simple     - Simple prediction (3 params)")
    print("   • GET  /predict-live       - Live city predictions")
    print("   • GET  /cities             - Supported cities")
    print("   • GET  /disasters          - Disaster types info")
    print()
    print("⏹️  Press Ctrl+C to stop the server")
    print("═" * 70)

    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn", "main:app", 
            "--reload", "--host", "127.0.0.1", "--port", "8000"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 PulseNet server stopped!")
        print("   Thank you for using PulseNet Multi-Disaster Prediction System!")

def main():
    """Main startup function"""
    print_banner()

    print("🔍 Performing system checks...")

    if not check_files():
        print("\n❌ File check failed. Please ensure all files are present.")
        return

    if not check_dependencies():
        print("\n❌ Dependency check failed. Please install requirements.")
        return

    print("\n🎉 All checks passed! Starting server...")
    time.sleep(1)

    start_server()

if __name__ == "__main__":
    main()
