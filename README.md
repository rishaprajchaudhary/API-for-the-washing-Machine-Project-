# Intelligent Laundry System API

A two-stage AI-powered laundry optimization system that identifies clothing materials and recommends optimal washing parameters using Google Gemini API.

## Overview

This project consists of two microservices that work together:

| Service | Description | Port |
|---------|-------------|------|
| **API-1** (app/) | Clothing Material Identifier - Analyzes images to detect fabric type, fiber category, and dirt level | 8001 |
| **API-2** (2nd api/) | Washing Parameter Predictor - Calculates optimal washing settings based on material analysis | 8000 |

## Features

### API-1: Clothing Material Identifier
- Image-based fabric analysis using Gemini Vision
- Material type identification (e.g., Cotton Twill, Silk Charmeuse)
- Fiber category classification (Natural/Synthetic/Semi-synthetic)
- Dirt level assessment (1-5 scale)
- Confidence scoring
- Feedback system for improving predictions

### API-2: Washing Parameter Predictor
- Accepts output from API-1
- Calculates washing parameters:
  - Detergent amount (ml)
  - Soak time (minutes)
  - Spin time (minutes)
  - Water level (liters)
  - Wash cycles
  - Temperature setting (°C)
  - Mechanical action (Gentle/Normal/Heavy Duty)

## Prerequisites

- Python 3.8+
- Google Gemini API key

## Installation

1. **Clone the repository**

2. **Create and activate virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   # For API-1
   pip install -r app/requirements.txt
   
   # For API-2
   pip install -r "2nd api/requirements.txt"
   ```

4. **Configure environment variables**
   
   Create a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## Usage

### Start the Services

**API-1 (Material Identifier):**
```powershell
cd app
uvicorn main:app --reload --port 8001
```

**API-2 (Washing Predictor):**
```powershell
cd "2nd api"
uvicorn main:app --reload --port 8000
```

### API Endpoints

#### API-1 Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Welcome message |
| POST | `/predict` | Analyze clothing image |
| POST | `/feedback` | Submit correction for wrong prediction |
| GET | `/feedback` | List all feedback entries |

**Example - Predict Material:**
```powershell
curl -X POST "http://localhost:8001/predict" -F "file=@shirt.jpg"
```

**Example - Retry with Correction:**
```powershell
curl -X POST "http://localhost:8001/predict" -F "file=@shirt.jpg" -F "incorrect_prediction=Polyester"
```

#### API-2 Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Get washing parameters from material analysis |

**Example:**
```powershell
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d @test_input.json
```

### Sample Response

**API-1 Response:**
```json
{
  "filename": "silk_blouse.jpg",
  "material_type": "Silk Charmeuse",
  "fiber_category": "Natural",
  "description": "Delicate, lustrous natural fiber requiring careful handling",
  "dirt_level": 2,
  "confidence_score": 0.92,
  "is_retry": false
}
```

**API-2 Response:**
```json
{
  "washing_logic": {
    "detergent_amount": 15,
    "soak_time": 5,
    "spin_time": 3,
    "water_level": 8,
    "wash_cycles": 1,
    "temperature_setting": 30,
    "mechanical_action": "Gentle"
  }
}
```

## Testing

Run the end-to-end pipeline test:
```powershell
cd "2nd api"
python test_pipeline.py
```

Make sure both APIs are running before executing the test.

## Project Structure

```
├── app/                    # API-1: Material Identifier
│   ├── main.py            # FastAPI application
│   ├── gemini_service.py  # Gemini AI integration
│   └── requirements.txt
├── 2nd api/               # API-2: Washing Predictor
│   ├── main.py            # FastAPI application
│   ├── test_pipeline.py   # End-to-end test
│   └── requirements.txt
├── test_input.json        # Sample input for API-2
└── README.md
```

## Dependencies

- **FastAPI** - Web framework
- **Uvicorn** - ASGI server
- **google-generativeai** - Google Gemini API client
- **Pillow** - Image processing
- **python-dotenv** - Environment variable management
- **Pydantic** - Data validation

## License

This project is for educational and personal use.
