from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from models import ProcessingState, ExtractionResult, DocumentMetadata, GraphicInfo
from ai_services import AIServices
from file_converter import FileConverter


class WorkflowState(TypedDict):
    """Estado del workflow de LangGraph"""
    filename: str
    file_path: str
    method: Literal["mistral", "gemini", "ambos"]
    image_paths: list[str]
    ocr_text: str
    analysis_text: str
    raw_graphics: list[dict]
    classified_graphics: list[GraphicInfo]
    final_result: dict 
    errors: list[str]


class DocumentProcessingWorkflow:
    """Orquestador principal usando LangGraph"""
    
    def __init__(self, ai_service: AIServices, file_converter: FileConverter):
        self.ai_service = ai_service
        self.file_converter = file_converter
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Construye el grafo de LangGraph"""
        workflow = StateGraph(WorkflowState)
        
        # Nodos del workflow
        workflow.add_node("convert_to_images", self.convert_to_images)
        workflow.add_node("process_mistral_ocr", self.process_mistral_ocr)
        workflow.add_node("process_gemini_vision", self.process_gemini_vision)
        workflow.add_node("classify_graphics", self.classify_graphics)
        workflow.add_node("consolidate_results", self.consolidate_results)
        
        # Punto de entrada
        workflow.set_entry_point("convert_to_images")
        
        # Flujo condicional según el método
        workflow.add_conditional_edges(
            "convert_to_images",
            self.route_by_method,
            {
                "mistral": "process_mistral_ocr",
                "gemini": "process_gemini_vision",
                "ambos": "process_mistral_ocr"
            }
        )
        
        # Desde Mistral OCR
        workflow.add_conditional_edges(
            "process_mistral_ocr",
            lambda state: "gemini" if state["method"] == "ambos" else "classify",
            {
                "gemini": "process_gemini_vision",
                "classify": "classify_graphics"
            }
        )
        
        # Desde Gemini Vision
        workflow.add_edge("process_gemini_vision", "classify_graphics")
        
        # Final
        workflow.add_edge("classify_graphics", "consolidate_results")
        workflow.add_edge("consolidate_results", END)
        
        return workflow.compile()
    
    def route_by_method(self, state: WorkflowState) -> str:
        """Enruta según el método seleccionado"""
        return state["method"] if state["method"] != "ambos" else "mistral"
    
    async def convert_to_images(self, state: WorkflowState) -> WorkflowState:
        """Nodo 1: Convierte el archivo a imágenes"""
        print("📄 [NODO 1] Convirtiendo archivo a imágenes...")
        
        try:
            file_ext = state["file_path"].split('.')[-1].lower()
            image_paths = self.file_converter.convert_to_images(
                state["file_path"], 
                file_ext
            )
            state["image_paths"] = image_paths
            print(f"✅ Conversión completa: {len(image_paths)} imágenes generadas.")
        except Exception as e:
            error_msg = f"Error en conversión: {str(e)}"
            print(f"❌ {error_msg}")
            state["errors"].append(error_msg)
        
        return state
    
    async def process_mistral_ocr(self, state: WorkflowState) -> WorkflowState:
        """Nodo 2: Procesamiento con Mistral OCR"""
        print("🔍 [NODO 2] Ejecutando Mistral OCR...")
        
        try:
            text, graphics = await self.ai_service.extract_with_mistral_ocr(
                state["image_paths"]
            )
            state["ocr_text"] = text
            state["raw_graphics"].extend(graphics)
        except Exception as e:
            error_msg = f"Error en Mistral OCR: {str(e)}"
            print(f"❌ {error_msg}")
            state["errors"].append(error_msg)
        
        return state
    
    async def process_gemini_vision(self, state: WorkflowState) -> WorkflowState:
        """Nodo 3: Análisis con Gemini Vision"""
        print("✨ [NODO 3] Ejecutando Gemini Vision...")
        
        try:
            text, graphics = await self.ai_service.analyze_with_gemini_vision(
                state["image_paths"]
            )
            state["analysis_text"] = text
            state["raw_graphics"].extend(graphics)
        except Exception as e:
            error_msg = f"Error en Gemini Vision: {str(e)}"
            print(f"❌ {error_msg}")
            state["errors"].append(error_msg)
        
        return state
    
    async def classify_graphics(self, state: WorkflowState) -> WorkflowState:
        """Nodo 4: Clasificación de gráficos"""
        print("🏷️ [NODO 4] Clasificando gráficos...")
        
        try:
            classified = await self.ai_service.classify_graphics(
                state["raw_graphics"]
            )
            state["classified_graphics"] = classified
        except Exception as e:
            error_msg = f"Error en clasificación: {str(e)}"
            print(f"❌ {error_msg}")
            state["errors"].append(error_msg)
        
        return state
    
    async def consolidate_results(self, state: WorkflowState) -> WorkflowState:
        """Nodo 5: Consolida resultados finales"""
        print("📦 [NODO 5] Consolidando resultados...")
        
        try:
            # Combinar textos según método
            if state["method"] == "mistral":
                final_text = state["ocr_text"]
                method_name = "Mistral OCR"
            elif state["method"] == "gemini":
                final_text = state["analysis_text"]
                method_name = "Gemini Vision"
            else:  # ambos
                final_text = (
                    f"<h1>Resultados de Mistral OCR (Texto Extraído)</h1>\n"
                    f"{state['ocr_text']}\n\n"
                    f"<br><hr><br>\n\n"
                    f"<h1>Resultados de Gemini Vision (Análisis)</h1>\n"
                    f"{state['analysis_text']}"
                )
                method_name = "Mistral OCR + Gemini Vision"
            
            title, summary = await self.ai_service.generate_metadata(
                final_text[:3000], 
                state["filename"]
            )
            
            metadata = DocumentMetadata(
                filename=state["filename"],
                title=title,
                summary=summary,
                pages=len(state["image_paths"]),
                total_graphics=len(state["classified_graphics"]),
                extraction_method=method_name,
                pages_with_errors=state["errors"]
            )
            
            result = ExtractionResult(
                text=final_text,
                graphics=state["classified_graphics"],
                metadata=metadata
            )
            
            state["final_result"] = result.model_dump()
            print("✅ Consolidación completa!")
            
        except Exception as e:
            error_msg = f"Error en consolidación: {str(e)}"
            print(f"❌ {error_msg}")
            state["errors"].append(error_msg)
        
        return state
    
    async def run(self, filename: str, file_path: str, method: str) -> dict:
        """Ejecuta el workflow completo"""
        print(f"\n{'='*60}")
        print(f"🚀 INICIANDO WORKFLOW: {filename}")
        print(f"📋 Método: {method}")
        print(f"{'='*60}\n")
        
        initial_state: WorkflowState = {
            "filename": filename,
            "file_path": file_path,
            "method": method,
            "image_paths": [],
            "ocr_text": "",
            "analysis_text": "",
            "raw_graphics": [],
            "classified_graphics": [],
            "final_result": None,
            "errors": []
        }
        
        final_state = await self.graph.ainvoke(initial_state)
        
        print(f"\n{'='*60}")
        print(f"✅ WORKFLOW COMPLETADO")
        print(f"{'='*60}\n")
        
        return final_state["final_result"]