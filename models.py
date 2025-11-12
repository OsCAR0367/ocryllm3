from pydantic import BaseModel, Field
from typing import List, Dict, Any, Literal
from datetime import datetime

class DocumentMetadata(BaseModel):
    filename: str
    title: str = "Sin título"
    summary: str = "No hay resumen disponible."
    pages: int
    total_graphics: int = 0
    extraction_method: str
    processed_date: str = Field(default_factory=lambda: datetime.now().isoformat())
    pages_with_errors: List[str] = []

class GraphicInfo(BaseModel):
    page: int
    type: Literal["bar_chart", "line_chart", "text", "table", "unknown"] = "unknown"
    description: str
    id: str | None = None
    confidence: float = 0.0
    data_extracted: Dict[str, Any] = {}

class ExtractionResult(BaseModel):
    text: str
    graphics: List[GraphicInfo] = []
    metadata: DocumentMetadata

class ProcessingState(BaseModel):
    """Estado del flujo de LangGraph"""
    filename: str
    file_path: str
    method: Literal["mistral", "gemini", "ambos"]
    image_paths: List[str] = []
    ocr_text: str = ""
    analysis_text: str = ""
    raw_graphics: List[Dict[str, Any]] = []
    classified_graphics: List[GraphicInfo] = []
    final_result: ExtractionResult | None = None
    errors: List[str] = []