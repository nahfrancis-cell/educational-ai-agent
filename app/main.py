from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from .decision_brain import QueryParser
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Zava Educational AI",
    description="LangGraph-powered educational agent matching architecture",
    version="2.0.0"
)

parser = QueryParser()

@app.post("/ask")
async def ask_question(query: str = Form(...)):
    """Main endpoint - matches architecture workflow"""
    try:
        if not query or query.strip() == "":
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        result = parser.process_user_input(query)
        
        return {
            "success": result["success"],
            "answer": result["final_answer"],
            "query_type": result.get("query_type"),
            "routing": result.get("routing_decision")
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )

@app.post("/query")
async def process_query(query: str = Form(...)):
    """Text-only query endpoint"""
    return await ask_question(query)

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """PDF upload endpoint - matches architecture"""
    try:
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Process with decision_brain
        result = parser.process_user_input(
            query="Process this PDF and extract questions",
            pdf_file_path=temp_path
        )
        
        # Clean up
        os.unlink(temp_path)
        
        return {
            "success": result["success"],
            "message": result["final_answer"],
            "metadata": result.get("metadata", {})
        }
        
    except Exception as e:
        logger.error(f"PDF upload error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )

@app.get("/health")
async def health_check():
    """Health check"""
    return {"status": "healthy", "version": "2.0.0", "architecture": "LangGraph StateGraph"}

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Zava Educational AI - Architecture-Compliant Implementation",
        "version": "2.0.0",
        "architecture": {
            "framework": "LangGraph StateGraph",
            "states": 9,
            "nodes": 8,
            "tools": ["Pinecone", "FireCrawl", "CodeExecutor"]
        }
    }
