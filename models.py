from pydantic import BaseModel, Field
from typing import List, Dict, Any, Literal, Union
from datetime import datetime

# --- METADATA DEL DOCUMENTO ---

class DocumentMetadata(BaseModel):
    filename: str
    title: str = "Sin título"
    summary: str = "No hay resumen disponible."
    pages: int
    total_graphics: int = 0
    extraction_method: str
    processed_date: str = Field(default_factory=lambda: datetime.now().isoformat())
    pages_with_errors: List[str] = []

# --- ESTRUCTURAS DE GRÁFICOS (UNIÓN DISCRIMINADA) ---

class BaseGraphicInfo(BaseModel):
    """Información base compartida por todos los gráficos"""
    page: int = Field(description="Número de página donde se encontró el gráfico")
    id: str | None = Field(default=None, description="ID interno (si aplica, ej. de Mistral)")

# --- 1. Modelo detallado para Gráfico de Barras ---

class BarSegment(BaseModel):
    """Representa un único segmento dentro de una barra (para gráficos apilados)"""
    label: str = Field(description="Etiqueta del segmento, ej. '1 de enero a 23 de febrero'")
    value: float | None = Field(description="Valor numérico de este segmento, ej. 11.5")


class BarDataPoint(BaseModel):
    """Representa una categoría completa en el eje X (ej. 'BR')"""
    category: str = Field(description="La etiqueta en el eje X para esta barra, ej. 'BR', 'CO'")
    segments: List[BarSegment] = Field(description="Lista de segmentos que componen la barra. Para barras simples, tendrá un solo segmento.")
    marker_value: float | None = Field(default=None, description="Un valor de marcador adicional, como el punto 'Acumulado 2022'")


class BarChartInfo(BaseGraphicInfo):
    """Datos extraídos de un gráfico de barras (simple o apilado)"""
    type: Literal["bar_chart"] = "bar_chart"
    description: str = Field(description="Descripción generada por IA del gráfico de barras")
    title: str | None = Field(default=None, description="Título principal del gráfico, ej. 'El impacto de la guerra en las monedas emergentes'")
    x_axis_label: str | None = Field(default=None, description="Etiqueta del eje X (si existe)")
    y_axis_label: str | None = Field(default=None, description="Etiqueta del eje Y (si existe), ej. 'en %'")
    legend: Dict[str, str] = Field(default={}, description="Mapeo de los elementos de la leyenda, ej. {'(verde)': '1 de enero a 23 de febrero'}")
    data: List[BarDataPoint] = Field(description="Lista de puntos de datos extraídos del gráfico")

# --- 2. Modelo detallado para Gráfico Lineal ---


class LineDataPoint(BaseModel):
    """Un punto de dato individual en un gráfico lineal."""
    x_value: str | float | int = Field(description="Valor en el eje X (puede ser una categoría, fecha o número)")
    y_value: float | None = Field(description="Valor en el eje Y")


class LineSeries(BaseModel):
    """Representa una única serie (línea) en un gráfico."""
    series_name: str = Field(description="Nombre de la serie, ej. 'Nikkei', 'Dow Jones'")
    data_points: List[LineDataPoint] = Field(description="Lista de puntos de datos (x,y) para esta línea")
    final_value: str | None = Field(default=None, description="Valor final o etiqueta de resumen, ej. '-16,4%'")


class LineChartInfo(BaseGraphicInfo):
    """Datos extraídos de un gráfico lineal (simple o múltiple)"""
    type: Literal["line_chart"] = "line_chart"
    description: str = Field(description="Descripción generada por IA del gráfico lineal")
    title: str | None = Field(default=None, description="Título principal del gráfico, ej. 'El impacto del coronavirus...'")
    x_axis_label: str | None = Field(default=None, description="Etiqueta del eje X (si existe), ej. 'enero, febrero...'")
    y_axis_label: str | None = Field(default=None, description="Etiqueta del eje Y (si existe), ej. '%'")
    data: List[LineSeries] = Field(description="Lista de series (líneas) de datos extraídas del gráfico")
    source: str | None = Field(default=None, description="Fuente de los datos, ej. 'Fuente: Bloomberg...'")

# --- 3. Modelos para otros tipos ---

class TableInfo(BaseGraphicInfo):
    """Datos extraídos de una tabla"""
    type: Literal["table"] = "table"
    description: str = Field(description="Descripción generada por IA de la tabla")
    headers: List[str] = Field(default=[], description="Encabezados de la tabla")
    rows: List[List[str]] = Field(default=[], description="Filas de la tabla como listas de strings")
    
class TextInfo(BaseGraphicInfo):
    """Bloque de texto identificado como gráfico"""
    type: Literal["text"] = "text"
    description: str = Field(description="Descripción o resumen del bloque de texto")
    content: str = Field(default="", description="El texto extraído")

class UnknownInfo(BaseGraphicInfo):
    """Gráfico no identificado"""
    type: Literal["unknown"] = "unknown"
    description: str = Field(description="Descripción de un gráfico no reconocido o fallido")

# --- UNIÓN PRINCIPAL ---
# Tipo unión para cualquier gráfico reconocido

GraphicInfo = Union[BarChartInfo, LineChartInfo, TableInfo, TextInfo, UnknownInfo]


# --- MODELOS DE ORQUESTACIÓN Y RESULTADO ---

class ExtractionResult(BaseModel):
    """El objeto de resultado final que se devuelve al usuario"""
    text: str
    graphics: List[GraphicInfo] = [] 
    metadata: DocumentMetadata

class ProcessingState(BaseModel):
    """Estado del flujo"""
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

class GraphicClassification(BaseModel):
    """Modelo contenedor para la clasificación de gráficos por el LLM"""
    graphics: List[GraphicInfo] = Field(description="Lista de gráficos clasificados y extraídos")