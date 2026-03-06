from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
from gemini_service import predict_material, save_feedback, get_all_feedback

app = FastAPI(title="Clothing Material Identifier API")


class ClothingAnalysisResponse(BaseModel):
    """Response model for clothing analysis"""
    filename: str
    material_type: str = Field(..., description="Specific fabric name")
    fiber_category: str = Field(..., description="Natural, Synthetic, or Semi-synthetic")
    description: str = Field(..., description="3-line property summary")
    dirt_level: int = Field(..., description="Soil level from 1-5")
    confidence_score: float = Field(..., description="Analysis confidence 0.0-1.0")
    is_retry: bool = Field(..., description="Whether this was a retry")
    previous_wrong_prediction: Optional[str] = Field(None, description="Previous wrong prediction if retry")
    error: Optional[str] = Field(None, description="Error message if any")


class FeedbackRequest(BaseModel):
    image_id: str
    predicted_material: str
    correct_material: str


@app.get("/")
async def root():
    return {"message": "Welcome to the Clothing Material Identifier API. Use /predict to analyze images."}

@app.post("/predict", response_model=ClothingAnalysisResponse)
async def predict_clothing_material(
    file: UploadFile = File(...),
    incorrect_prediction: str = Form(None, description="Provide this if the previous prediction was wrong and you are retrying.")
):
    
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        image_bytes = await file.read()
        prediction_result = await predict_material(image_bytes, incorrect_prediction)
        
        # Handle both old string format and new dict format for backward compatibility
        if isinstance(prediction_result, str):
            return ClothingAnalysisResponse(
                filename=file.filename,
                material_type=prediction_result,
                fiber_category="Semi-synthetic",
                description="Material analysis pending. Durability: moderate. Wrinkle resistance: average. Breathability: standard.",
                dirt_level=3,
                confidence_score=0.7,
                is_retry=incorrect_prediction is not None,
                previous_wrong_prediction=incorrect_prediction
            )
        else:
            return ClothingAnalysisResponse(
                filename=file.filename,
                material_type=prediction_result.get("material_type", "Unknown"),
                fiber_category=prediction_result.get("fiber_category", "Semi-synthetic"),
                description=prediction_result.get("description", "Analysis pending."),
                dirt_level=prediction_result.get("dirt_level", 3),
                confidence_score=prediction_result.get("confidence_score", 0.7),
                is_retry=incorrect_prediction is not None,
                previous_wrong_prediction=incorrect_prediction,
                error=prediction_result.get("error")
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def submit_feedback(feedback: FeedbackRequest):
    
    result = save_feedback(
        image_id=feedback.image_id,
        predicted=feedback.predicted_material,
        correct=feedback.correct_material
    )
    return {
        "message": "Feedback recorded successfully",
        "feedback": result,
        "hint": "You can now retry prediction with 'incorrect_prediction' parameter set to the wrong prediction"
    }


@app.get("/feedback")
async def list_feedback():
    """
    Get all recorded feedback about incorrect predictions.
    """
    feedbacks = get_all_feedback()
    return {
        "total_feedbacks": len(feedbacks),
        "feedbacks": feedbacks
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
