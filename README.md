# 🌪️ PulseNet - Multi-Disaster Prediction System v2.0

**Advanced AI-Powered Disaster Intelligence | Team Fenrion | NEXOVATE'25**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🎯 Project Overview

PulseNet is a comprehensive AI-driven disaster prediction and response network that provides **real-time multi-disaster risk assessment** using advanced machine learning algorithms. Our system analyzes complex environmental parameters to predict and warn about **7 different types of natural disasters**.

### 🌟 Supported Disasters

| Disaster | Icon | Risk Factors | Prediction Accuracy |
|----------|------|--------------|-------------------|
| **Floods** | 🌊 | Rainfall, Elevation, Drainage | 85%+ |
| **Heatwaves** | 🌡️ | Temperature, Humidity, Season | 82%+ |
| **Cyclones** | 🌀 | Wind Speed, Pressure, Location | 79%+ |
| **Droughts** | 🏜️ | Rainfall, Soil Moisture, Temperature | 88%+ |
| **Landslides** | ⛰️ | Elevation, Soil, Rainfall | 76%+ |
| **Wildfires** | 🔥 | Temperature, Vegetation, Wind | 73%+ |
| **Safe Conditions** | 🟢 | Normal Environmental Conditions | 89%+ |

## ✨ Key Features

### 🤖 **Advanced AI Engine**
- **Multi-class Classification**: Predicts 7 disaster types simultaneously
- **Random Forest Algorithm**: 82% overall accuracy on test data
- **11 Environmental Features**: Temperature, rainfall, humidity, wind speed, atmospheric pressure, elevation, vegetation density, soil moisture, season, location type, and temporal factors

### 🌍 **Comprehensive Coverage**
- **15 Indian Cities**: Mumbai, Delhi, Chennai, Bengaluru, Kolkata, Hyderabad, Pune, Kochi, Shimla, Jaipur, Guwahati, Bhubaneswar, Thiruvananthapuram, Dehradun, Nagpur
- **4 Geographic Types**: Coastal, Inland, Hilly, Desert
- **Seasonal Analysis**: Summer, Monsoon, Post-monsoon, Winter
- **Real-time Monitoring**: Live weather integration capabilities

### 📱 **Modern Interface**
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Interactive Maps**: Real-time risk visualization
- **Advanced Parameter Input**: Comprehensive environmental analysis
- **Risk Meters**: Visual confidence indicators
- **Safety Protocols**: Detailed precautionary measures

### 🔧 **Professional API**
- **RESTful Architecture**: FastAPI with automatic documentation
- **Multiple Endpoints**: Simple and advanced prediction modes
- **Real-time Data**: Live city-wise risk assessment
- **Error Handling**: Comprehensive exception management
- **Scalable Design**: Easy to extend and deploy

## 🚀 Quick Start Guide

### Prerequisites
```bash
# Ensure Python 3.8+ is installed
python --version

# Git (optional, for cloning)
git --version
```

### 1. **Project Setup**
```bash
# Create project directory
mkdir PulseNet-MultiDisaster
cd PulseNet-MultiDisaster

# Copy all provided files to this directory
# Files needed:
# - main.py (FastAPI backend)
# - index.html (Frontend interface)
# - multi_disaster_model.pkl (AI model)
# - multi_disaster_dataset.csv (Training data)
# - scaler.pkl, city_type_encoder.pkl, season_encoder.pkl (Preprocessors)
# - requirements.txt (Dependencies)
# - run_server.py (Startup script)
```

### 2. **Environment Setup**
```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. **Launch System**
```bash
# Start the complete system
python run_server.py

# OR manually start backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 4. **Access Application**
- **Frontend**: Open `index.html` in your browser
- **API**: http://127.0.0.1:8000
- **Documentation**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/health

## 🧪 Testing Your System

### **Quick System Test**
```bash
# Run comprehensive API tests
python test_api.py
```

### **Manual Testing**

#### 1. **Test Flood Prediction**
```bash
curl -X POST "http://127.0.0.1:8000/predict-simple" \
     -H "Content-Type: application/json" \
     -d '{"temperature": 28, "rainfall": 50, "humidity": 85}'
```

#### 2. **Test Advanced Prediction**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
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
     }'
```

#### 3. **Test Live City Data**
```bash
curl "http://127.0.0.1:8000/predict-live?city=Mumbai"
```

## 📊 API Documentation

### **Core Endpoints**

| Method | Endpoint | Description | Parameters |
|--------|----------|-------------|------------|
| `GET` | `/` | API information and status | None |
| `GET` | `/health` | System health check | None |
| `POST` | `/predict` | Advanced disaster prediction | Full environmental data |
| `POST` | `/predict-simple` | Basic prediction (3 params) | temp, rainfall, humidity |
| `GET` | `/predict-live` | Live city prediction | `city` parameter |
| `GET` | `/cities` | Supported cities list | None |
| `GET` | `/disasters` | Disaster types info | None |

### **Request Examples**

#### Advanced Prediction Request:
```json
{
  "temperature": 35.5,
  "rainfall": 15.2,
  "humidity": 75.5,
  "wind_speed": 25.0,
  "atmospheric_pressure": 1010.5,
  "elevation": 500.0,
  "vegetation_density": 0.7,
  "soil_moisture": 0.6,
  "month": 7,
  "city_type": "coastal",
  "season": "monsoon"
}
```

#### Response Format:
```json
{
  "disaster_type": 3,
  "disaster_name": "Cyclone",
  "severity": "Critical",
  "icon": "🌀",
  "description": "Cyclonic conditions detected. Severe weather expected.",
  "precautions": [
    "Secure loose objects",
    "Stay indoors",
    "Stock emergency supplies"
  ],
  "color": "#8b5cf6",
  "confidence": 0.85,
  "risk_scores": {
    "flood": 0.15,
    "heatwave": 0.05,
    "cyclone": 0.85,
    "drought": 0.02
  }
}
```

## 🎨 Frontend Features

### **Landing Page**
- Animated gradient background with floating orbs
- Disaster type showcase cards
- Quick access to all major features
- Responsive design for all devices

### **Live Risk Map**
- Interactive city selection (15 cities)
- Real-time risk visualization
- Detailed weather parameter display
- Risk meter with confidence indicators
- Multi-disaster risk scores

### **Advanced Testing Interface**
- Comprehensive parameter input (11 factors)
- Real-time prediction results
- Visual confidence indicators
- Detailed safety recommendations
- Professional result presentation

### **Alert System**
- Multi-disaster alert cards
- Severity-based color coding
- Detailed safety protocols
- Emergency contact information
- Real-time updates

## 🧠 Machine Learning Pipeline

### **Data Processing**
1. **Feature Engineering**: 11 environmental and temporal features
2. **Data Preprocessing**: StandardScaler normalization
3. **Categorical Encoding**: City types and seasons
4. **Train/Test Split**: 80/20 stratified sampling

### **Model Architecture**
- **Algorithm**: Random Forest Classifier (200 trees)
- **Features**: Environmental + Geographic + Temporal
- **Classes**: 7 disaster types (0-6 encoding)
- **Validation**: Cross-validation with stratification

### **Performance Metrics**
```
Overall Accuracy: 82.0%
Weighted F1-Score: 0.81

Class-wise Performance:
- No Disaster: 88% F1-score
- Flood: 78% F1-score  
- Heatwave: 83% F1-score
- Cyclone: 57% F1-score
- Drought: 85% F1-score
- Landslide: 70% F1-score
- Wildfire: 60% F1-score (limited training data)
```

### **Feature Importance**
1. **Rainfall** (16.8%) - Primary flood/drought indicator
2. **Temperature** (14.8%) - Heatwave/wildfire predictor
3. **Soil Moisture** (13.4%) - Drought/landslide factor
4. **Elevation** (11.6%) - Geographic risk modifier
5. **Atmospheric Pressure** (7.5%) - Cyclone indicator

## 🌐 Deployment Options

### **Local Development**
```bash
# Already covered in Quick Start
python run_server.py
```

### **Docker Deployment**
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .
RUN pip install -r requirements.txt

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### **Cloud Deployment**
- **Heroku**: Use `Procfile` with gunicorn
- **AWS EC2**: Standard Python deployment
- **Google Cloud**: App Engine or Compute Engine
- **Azure**: App Service or Container Instances

## 🎯 Use Cases & Applications

### **Government & Policy**
- **Disaster Management**: Early warning systems
- **Urban Planning**: Risk-based infrastructure development
- **Emergency Response**: Resource allocation optimization
- **Policy Making**: Evidence-based disaster preparedness

### **Community & Citizens**
- **Personal Safety**: Individual risk assessment
- **Travel Planning**: Route and timing optimization
- **Agricultural Planning**: Crop and irrigation decisions
- **Insurance**: Risk-based premium calculations

### **Research & Development**
- **Climate Studies**: Long-term trend analysis
- **Model Validation**: Prediction accuracy assessment
- **Feature Engineering**: New parameter integration
- **Regional Adaptation**: Local calibration studies

## 🤝 Contributing

### **Development Setup**
1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new features
5. Submit pull request

### **Areas for Contribution**
- **New Disaster Types**: Earthquakes, tsunamis, volcanic activity
- **Real Weather APIs**: Integration with live data sources
- **Mobile App**: React Native or Flutter implementation
- **Enhanced ML Models**: Deep learning approaches
- **Geographic Expansion**: International city coverage

## 📈 Roadmap & Future Enhancements

### **Phase 1: Core Enhancement** (Completed ✅)
- ✅ Multi-disaster prediction (7 types)
- ✅ Advanced ML pipeline
- ✅ Professional web interface
- ✅ Comprehensive API

### **Phase 2: Data Integration** (Next 3 months)
- 🔄 Real weather API integration
- 🔄 Satellite imagery analysis
- 🔄 Social media sentiment monitoring
- 🔄 Government data feeds

### **Phase 3: Scale & Deploy** (3-6 months)
- 📋 Cloud infrastructure deployment
- 📋 Mobile application development
- 📋 SMS/WhatsApp alert system
- 📋 Multi-language support

### **Phase 4: Intelligence** (6+ months)
- 📋 Deep learning models
- 📋 Predictive analytics (7-day forecasts)
- 📋 Economic impact assessment
- 📋 Climate change adaptation

## 🏆 Awards & Recognition

- **NEXOVATE'25 Hackathon** - Team Fenrion
- **Track**: Fortify (Disaster Resilience)
- **Innovation**: Multi-disaster AI prediction system
- **Impact**: SDG 11, 13, 3 alignment

## 👥 Team

| Member | Role | Institution |
|--------|------|-------------|
| **Mohammed Mutazz Khadar** | ML Engineer & Backend | Presidency University |
| **Najya Ahmed** | Frontend Developer | Presidency University |
| **Rida Ali** | Data Scientist | Presidency University |
| **Aatif Hussain Khan** | System Architect | Presidency University |

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **NEXOVATE'25** for the hackathon opportunity
- **Presidency University** for institutional support
- **Open Weather APIs** for data sources
- **Scikit-learn Community** for ML framework
- **FastAPI Team** for the excellent web framework

## 📞 Support & Contact

- **Email**: team.fenrion@presidencyuniversity.in
- **GitHub**: [PulseNet-MultiDisaster](https://github.com/teamfenrion/pulsenet)
- **LinkedIn**: Team Fenrion - Presidency University
- **Demo Video**: [Coming Soon]

---

**⚡ Built with ❤️ for saving lives through AI-powered disaster prediction**

*PulseNet v2.0 - Where Technology Meets Safety* 🛡️
