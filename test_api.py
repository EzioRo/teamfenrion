#!/usr/bin/env python3
"""
PulseNet API Testing Script
Test all endpoints and disaster predictions
"""

import requests
import json
import time
from datetime import datetime

BASE_URL = "http://127.0.0.1:8000"

def test_endpoint(method, endpoint, data=None, description=""):
    """Test a single API endpoint"""
    try:
        url = f"{BASE_URL}{endpoint}"

        if method.upper() == "POST":
            response = requests.post(url, json=data)
        else:
            response = requests.get(url)

        if response.status_code == 200:
            print(f"✅ {description}")
            return response.json()
        else:
            print(f"❌ {description} (Status: {response.status_code})")
            return None

    except requests.exceptions.ConnectionError:
        print(f"❌ {description} (Server not running)")
        return None
    except Exception as e:
        print(f"❌ {description} (Error: {str(e)})")
        return None

def main():
    """Run comprehensive API tests"""
    print("🧪 PulseNet API Testing Suite")
    print("=" * 50)

    # Test 1: Server health
    print("\n📊 Testing server health...")
    health = test_endpoint("GET", "/health", description="Health check")

    # Test 2: API info
    print("\n📋 Testing API information...")
    info = test_endpoint("GET", "/", description="API information")
    if info:
        print(f"   Version: {info.get('api_version', 'Unknown')}")
        print(f"   Disasters supported: {len(info.get('disasters_supported', []))}")

    # Test 3: Supported cities
    print("\n🏙️ Testing cities endpoint...")
    cities = test_endpoint("GET", "/cities", description="Cities information")
    if cities:
        print(f"   Total cities: {cities.get('total_cities', 0)}")

    # Test 4: Disaster types
    print("\n🌪️ Testing disaster types...")
    disasters = test_endpoint("GET", "/disasters", description="Disaster types")

    # Test 5: Simple prediction (high flood risk)
    print("\n🌊 Testing flood prediction...")
    flood_data = {
        "temperature": 28,
        "rainfall": 45,
        "humidity": 85
    }
    flood_result = test_endpoint("POST", "/predict-simple", flood_data, "Flood prediction")
    if flood_result:
        print(f"   Predicted: {flood_result.get('disaster_name', 'Unknown')}")
        print(f"   Confidence: {flood_result.get('confidence', 0):.1%}")

    # Test 6: Heatwave prediction
    print("\n🌡️ Testing heatwave prediction...")
    heatwave_data = {
        "temperature": 45,
        "rainfall": 0.5,
        "humidity": 25,
        "wind_speed": 15,
        "atmospheric_pressure": 1015,
        "elevation": 300,
        "vegetation_density": 0.2,
        "soil_moisture": 0.1,
        "month": 5,
        "city_type": "inland",
        "season": "summer"
    }
    heatwave_result = test_endpoint("POST", "/predict", heatwave_data, "Heatwave prediction")
    if heatwave_result:
        print(f"   Predicted: {heatwave_result.get('disaster_name', 'Unknown')}")
        print(f"   Severity: {heatwave_result.get('severity', 'Unknown')}")

    # Test 7: Cyclone prediction
    print("\n🌀 Testing cyclone prediction...")
    cyclone_data = {
        "temperature": 30,
        "rainfall": 15,
        "humidity": 90,
        "wind_speed": 80,
        "atmospheric_pressure": 975,
        "elevation": 5,
        "vegetation_density": 0.4,
        "soil_moisture": 0.7,
        "month": 10,
        "city_type": "coastal",
        "season": "post_monsoon"
    }
    cyclone_result = test_endpoint("POST", "/predict", cyclone_data, "Cyclone prediction")
    if cyclone_result:
        print(f"   Predicted: {cyclone_result.get('disaster_name', 'Unknown')}")
        print(f"   Icon: {cyclone_result.get('icon', '❓')}")

    # Test 8: Live city data
    print("\n🌍 Testing live city predictions...")
    cities_to_test = ["Mumbai", "Delhi", "Chennai", "Bengaluru"]

    for city in cities_to_test:
        result = test_endpoint("GET", f"/predict-live?city={city}", description=f"Live data for {city}")
        if result and 'disaster_prediction' in result:
            pred = result['disaster_prediction']
            print(f"   {city}: {pred.get('disaster_name', 'Unknown')} ({pred.get('confidence', 0):.1%})")

    print("\n🎉 Testing complete!")
    print("\nTo run tests manually:")
    print("  1. Start server: python run_server.py")
    print("  2. Run tests: python test_api.py")

if __name__ == "__main__":
    main()
