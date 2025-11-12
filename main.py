import os
import tempfile
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from ai_services import AIServices
from file_converter import FileConverter
from workflow import DocumentProcessingWorkflow

load_dotenv()

# Inicializar FastAPI
app = FastAPI(title="OCR & LLM Extractor API", version="2.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inicializar servicios
ai_service = AIServices(
    mistral_api_key=os.getenv("MISTRAL_API_KEY"),
    gemini_api_key=os.getenv("GEMINI_API_KEY")
)

file_converter = FileConverter(output_folder="temp_outputs")

# Workflow de LangGraph
workflow = DocumentProcessingWorkflow(ai_service, file_converter)


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    method: str = Form("mistral")
):
    """
    Endpoint principal para procesar documentos
    
    Args:
        file: Archivo PDF, DOCX o PPTX
        method: "mistral", "gemini", o "ambos"
    
    Returns:
        JSON con texto extraído, gráficos clasificados y metadata
    """
    
    if method not in ["mistral", "gemini", "ambos"]:
        raise HTTPException(
            status_code=400, 
            detail="Método inválido. Usa: mistral, gemini, o ambos"
        )
    
    # Validar tipo de archivo
    allowed_extensions = [".pdf", ".docx", ".pptx"]
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado. Usa: {', '.join(allowed_extensions)}"
        )
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Guardar archivo temporal
            file_path = os.path.join(temp_dir, file.filename)
            
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)
            
            # Ejecutar workflow asíncrono
            result = await workflow.run(
                filename=file.filename,
                file_path=file_path,
                method=method
            )
            
            if result is None:
                raise HTTPException(
                    status_code=500,
                    detail="Error al procesar el archivo. Revisa los logs."
                )
            
            return JSONResponse(
                content={
                    "success": True,
                    "data": result
                }
            )
    
    except Exception as e:
        print(f"❌ Error en /upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def read_root():
    return FileResponse("static/index.html") 



@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "OCR & LLM Extractor"}


# Montar carpeta estática para el frontend
app.mount("/static", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )