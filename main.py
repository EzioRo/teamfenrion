
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import random
from datetime import datetime
from typing import Dict, Optional
# Add to main.py - no API key needed
import requests
url = "https://api.open-meteo.com/v1/forecast"

# Load the pre-trained models and encoders
try:
    model = joblib.load("multi_disaster_model.pkl")
    scaler = joblib.load("scaler.pkl")
    city_type_encoder = joblib.load("city_type_encoder.pkl")
    season_encoder = joblib.load("season_encoder.pkl")
except FileNotFoundError as e:
    print(f"Model files not found: {e}")
    print("Please ensure all model files are in the same directory as this script.")

app = FastAPI(title="PulseNet Multi-Disaster Prediction API", version="2.0.0", 
              description="AI-powered prediction for floods, heatwaves, cyclones, droughts, landslides, and wildfires")

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request models
class PredictionRequest(BaseModel):
    temperature: float
    rainfall: float
    humidity: float
    wind_speed: Optional[float] = 15.0
    atmospheric_pressure: Optional[float] = 1013.0
    elevation: Optional[float] = 100.0
    vegetation_density: Optional[float] = 0.5
    soil_moisture: Optional[float] = 0.5
    month: Optional[int] = datetime.now().month
    city_type: Optional[str] = "inland"  # coastal, inland, hilly, desert
    season: Optional[str] = "summer"     # summer, monsoon, winter, post_monsoon

class SimplePredictionRequest(BaseModel):
    temperature: float
    rainfall: float
    humidity: float

class LiveDataResponse(BaseModel):
    city: str
    weather: dict
    disaster_prediction: dict

# City database with enhanced information
CITY_DATABASE = {
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "type": "coastal", "elevation": 14},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "type": "coastal", "elevation": 6},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "type": "inland", "elevation": 920},
    "Delhi": {"lat": 28.7041, "lon": 77.1025, "type": "inland", "elevation": 216},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "type": "coastal", "elevation": 9},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "type": "inland", "elevation": 542},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "type": "inland", "elevation": 560},
    "Kochi": {"lat": 9.9312, "lon": 76.2673, "type": "coastal", "elevation": 3},
    "Shimla": {"lat": 31.1048, "lon": 77.1734, "type": "hilly", "elevation": 2276},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "type": "desert", "elevation": 431},
    "Guwahati": {"lat": 26.1445, "lon": 91.7362, "type": "hilly", "elevation": 54},
    "Bhubaneswar": {"lat": 20.2961, "lon": 85.8245, "type": "coastal", "elevation": 45},
    "Thiruvananthapuram": {"lat": 8.5241, "lon": 76.9366, "type": "coastal", "elevation": 16},
    "Dehradun": {"lat": 30.3165, "lon": 78.0322, "type": "hilly", "elevation": 640},
    "Nagpur": {"lat": 21.1458, "lon": 79.0882, "type": "inland", "elevation": 310}
}

# Disaster information
DISASTER_INFO = {
    0: {
        "name": "No Disaster",
        "icon": "🟢",
        "severity": "Safe",
        "description": "Normal weather conditions. Continue routine monitoring.",
        "precautions": ["Stay informed about weather updates", "Maintain emergency kit", "Follow standard safety protocols"],
        "color": "#10b981"
    },
    1: {
        "name": "Flood",
        "icon": "🌊",
        "severity": "High",
        "description": "High probability of flooding. Immediate action required.",
        "precautions": ["Move to higher ground", "Avoid waterlogged areas", "Stock emergency supplies", "Follow evacuation orders"],
        "color": "#3b82f6"
    },
    2: {
        "name": "Heatwave",
        "icon": "🌡️",
        "severity": "High",
        "description": "Dangerous heat conditions. Health risks elevated.",
        "precautions": ["Stay indoors during peak hours", "Drink plenty of water", "Avoid outdoor activities", "Use cooling methods"],
        "color": "#f59e0b"
    },
    3: {
        "name": "Cyclone",
        "icon": "🌀",
        "severity": "Critical",
        "description": "Cyclonic conditions detected. Severe weather expected.",
        "precautions": ["Secure loose objects", "Stay indoors", "Stock emergency supplies", "Follow official evacuation orders"],
        "color": "#8b5cf6"
    },
    4: {
        "name": "Drought",
        "icon": "🏜️",
        "severity": "Medium",
        "description": "Water scarcity conditions. Long-term impact expected.",
        "precautions": ["Conserve water", "Plan water storage", "Monitor crop health", "Follow water restrictions"],
        "color": "#d97706"
    },
    5: {
        "name": "Landslide",
        "icon": "⛰️",
        "severity": "High",
        "description": "Unstable ground conditions. Landslide risk elevated.",
        "precautions": ["Avoid hilly areas", "Watch for ground cracks", "Stay alert for unusual sounds", "Have evacuation plan ready"],
        "color": "#92400e"
    },
    6: {
        "name": "Wildfire",
        "icon": "🔥",
        "severity": "Critical",
        "description": "Fire danger conditions. Immediate preventive action needed.",
        "precautions": ["Clear vegetation around buildings", "Have water supply ready", "Create firebreaks", "Follow fire restrictions"],
        "color": "#dc2626"
    }
}

def get_current_season():
    """Get current season based on month"""
    month = datetime.now().month
    if month in [3, 4, 5]:
        return "summer"
    elif month in [6, 7, 8, 9]:
        return "monsoon"
    elif month in [10, 11]:
        return "post_monsoon"
    else:
        return "winter"

def predict_disaster_type(temperature, rainfall, humidity, wind_speed=15.0, atmospheric_pressure=1013.0,
                         elevation=100.0, vegetation_density=0.5, soil_moisture=0.5, 
                         month=None, city_type="inland", season=None):
    """
    Predict disaster type using the trained model
    """
    try:
        if month is None:
            month = datetime.now().month
        if season is None:
            season = get_current_season()

        # Encode categorical features
        city_type_encoded = city_type_encoder.transform([city_type])[0]
        season_encoded = season_encoder.transform([season])[0]

        # Prepare input data in correct order
        input_data = np.array([[
            temperature, rainfall, humidity, wind_speed, atmospheric_pressure,
            elevation, vegetation_density, soil_moisture, month, city_type_encoded, season_encoded
        ]])

        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        # Get disaster information
        disaster_info = DISASTER_INFO[prediction]

        # Calculate risk scores for all disaster types
        risk_scores = {}
        for i, prob in enumerate(probabilities):
            risk_scores[DISASTER_INFO[i]["name"].lower().replace(" ", "_")] = float(prob)

        return {
            "disaster_type": int(prediction),
            "disaster_name": disaster_info["name"],
            "severity": disaster_info["severity"],
            "icon": disaster_info["icon"],
            "description": disaster_info["description"],
            "precautions": disaster_info["precautions"],
            "color": disaster_info["color"],
            "confidence": float(probabilities[prediction]),
            "risk_scores": risk_scores,
            "environmental_factors": {
                "temperature": temperature,
                "rainfall": rainfall,
                "humidity": humidity,
                "wind_speed": wind_speed,
                "atmospheric_pressure": atmospheric_pressure,
                "elevation": elevation,
                "season": season,
                "city_type": city_type
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/")
async def root():
    return {
        "message": "PulseNet Multi-Disaster Prediction API v2.0",
        "disasters_supported": [info["name"] for info in DISASTER_INFO.values()],
        "total_cities": len(CITY_DATABASE),
        "api_version": "2.0.0"
    }

@app.post("/predict")
async def predict_disaster(request: PredictionRequest):
    """
    Predict disaster type based on comprehensive environmental parameters
    """
    try:
        result = predict_disaster_type(
            temperature=request.temperature,
            rainfall=request.rainfall,
            humidity=request.humidity,
            wind_speed=request.wind_speed,
            atmospheric_pressure=request.atmospheric_pressure,
            elevation=request.elevation,
            vegetation_density=request.vegetation_density,
            soil_moisture=request.soil_moisture,
            month=request.month,
            city_type=request.city_type,
            season=request.season
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-simple")
async def predict_disaster_simple(request: SimplePredictionRequest):
    """
    Simple disaster prediction with basic weather parameters (backward compatibility)
    """
    try:
        # Use default values for advanced parameters
        result = predict_disaster_type(
            temperature=request.temperature,
            rainfall=request.rainfall,
            humidity=request.humidity
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/predict-live")
async def get_live_prediction(city: str = "Mumbai"):
    """
    Get live weather data and multi-disaster prediction for a city
    """
    try:
        if city not in CITY_DATABASE:
            available_cities = list(CITY_DATABASE.keys())
            raise HTTPException(
                status_code=400, 
                detail=f"City '{city}' not supported. Available cities: {available_cities}"
            )

        city_info = CITY_DATABASE[city]

        # Generate realistic weather data based on city characteristics
        weather_data = generate_realistic_weather(city, city_info)

        # Make disaster prediction
        prediction_result = predict_disaster_type(
            temperature=weather_data["temperature"],
            rainfall=weather_data["rainfall"],
            humidity=weather_data["humidity"],
            wind_speed=weather_data["wind_speed"],
            atmospheric_pressure=weather_data["atmospheric_pressure"],
            elevation=city_info["elevation"],
            vegetation_density=weather_data["vegetation_density"],
            soil_moisture=weather_data["soil_moisture"],
            city_type=city_info["type"]
        )

        return {
            "city": city,
            "coordinates": {"lat": city_info["lat"], "lon": city_info["lon"]},
            "city_type": city_info["type"],
            "weather": weather_data,
            "disaster_prediction": prediction_result,
            "timestamp": datetime.now().isoformat(),
            "data_source": "Simulated (replace with real weather API)"
        }

    except HTTPException:
        raise
    except Exception as e:
        return {"error": str(e)}

import numpy as np
import random
from datetime import datetime

def get_current_season():
    month = datetime.now().month
    if month in [3, 4, 5]:
        return "summer"
    elif month in [6, 7, 8, 9]:
        return "monsoon"
    elif month in [10, 11]:
        return "post_monsoon"
    else:
        return "winter"

def generate_realistic_weather(city, city_info):
    current_season = get_current_season()
    city_type = city_info["type"]
    elevation = city_info["elevation"]

    if current_season == "summer":
        base_temp = 38 if city_type == "desert" else 35 if city_type == "inland" else 32 if city_type == "coastal" else 25
        rain_factor = 0.3
        humidity_base = 40 if city_type == "desert" else 50 if city_type == "inland" else 70
        wind_base = 12
        pressure_base = 1015
    elif current_season == "monsoon":
        base_temp = 28
        rain_factor = 2.0 if city_type == "coastal" else 1.5 if city_type == "hilly" else 1.0
        humidity_base = 85
        wind_base = 25
        pressure_base = 995
    elif current_season == "winter":
        base_temp = 15 if city_type == "hilly" else 20 if city_type == "inland" else 25 if city_type == "coastal" else 18
        rain_factor = 0.2
        humidity_base = 60
        wind_base = 8
        pressure_base = 1020
    else: # post_monsoon
        base_temp = 30
        rain_factor = 0.8
        humidity_base = 75
        wind_base = 15
        pressure_base = 1010

    temp_adjustment = -6.5 * (elevation / 1000)  # temperature lapse rate

    temperature = base_temp + temp_adjustment + random.uniform(-3, 5)
    rainfall = max(0, np.random.exponential(scale=5) * rain_factor)  # Corrected here: using np.random.exponential
    humidity = max(20, min(100, humidity_base + random.uniform(-15, 20)))
    wind_speed = max(0, wind_base + random.uniform(-8, 15))
    atmospheric_pressure = pressure_base + random.uniform(-20, 20)

    vegetation_density = {
        "coastal": random.uniform(0.3, 0.7),
        "inland": random.uniform(0.2, 0.6),
        "hilly": random.uniform(0.6, 0.9),
        "desert": random.uniform(0.05, 0.2)
    }.get(city_type, 0.5)

    soil_moisture = max(0.1, min(1.0,
        0.8 if current_season == "monsoon" else
        0.3 if current_season == "summer" else 0.5
    ) + random.uniform(-0.2, 0.2))

    return {
        "temperature": round(temperature, 1),
        "rainfall": round(rainfall, 1),
        "humidity": round(humidity, 1),
        "wind_speed": round(wind_speed, 1),
        "atmospheric_pressure": round(atmospheric_pressure, 1),
        "vegetation_density": round(vegetation_density, 2),
        "soil_moisture": round(soil_moisture, 2),
        "season": current_season,
        "elevation": elevation
    }


@app.get("/cities")
async def get_supported_cities():
    """
    Get list of supported cities with their characteristics
    """
    cities_info = {}
    for city, info in CITY_DATABASE.items():
        cities_info[city] = {
            "coordinates": {"lat": info["lat"], "lon": info["lon"]},
            "type": info["type"],
            "elevation": info["elevation"]
        }

    return {"cities": cities_info, "total_cities": len(CITY_DATABASE)}

@app.get("/disasters")
async def get_disaster_types():
    """
    Get information about all supported disaster types
    """
    return {"disasters": DISASTER_INFO}

@app.get("/health")
async def health_check():
    """
    API health check
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": True if 'model' in globals() else False,
        "version": "2.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
