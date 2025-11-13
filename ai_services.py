import base64
import json
import asyncio
from typing import List, Dict
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from mistralai import Mistral
import google.generativeai as genai
from models import GraphicClassification, GraphicInfo, UnknownInfo

class AIServices:
    """Servicios de IA usando LangChain para conexión con modelos"""
    
    def __init__(self, mistral_api_key: str, gemini_api_key: str):
        # Clientes nativos para OCR y gemini
        self.mistral_client = Mistral(api_key=mistral_api_key)
        genai.configure(api_key=gemini_api_key)
        self.gemini_vision_model = genai.GenerativeModel("gemini-2.5-flash-lite")
        
        self.gemini_chat = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            google_api_key=gemini_api_key,
            temperature=0
        )
    
    async def process_single_image_mistral(self, image_path: str, page_num: int) -> Dict:
        """OCR con Mistral usando API nativa (asíncrono simulado)"""
        try:
            # Ejecutar en thread pool para no bloquear
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, 
                self._process_image_mistral_sync, 
                image_path, 
                page_num
            )
            return result
        except Exception as e:
            print(f"Error procesando imagen {image_path}: {e}")
            return {
                "page": page_num,
                "text": f"\n\n## Página {page_num}\n\nError al procesar la imagen.",
                "graphics_data": [],
                "success": False,
                "error": str(e)
            }
    
    
    def _process_image_mistral_sync(self, image_path: str, page_num: int) -> Dict:
        """Procesamiento síncrono de Mistral OCR"""
        with open(image_path, "rb") as img_file:
            image_data = base64.b64encode(img_file.read()).decode("utf-8")
        
        response_ocr = self.mistral_client.ocr.process(
            model="mistral-ocr-latest",
            document={
                "type": "image_url", 
                "image_url": f"data:image/jpeg;base64,{image_data}"
            },
        )

        page = response_ocr.pages[0]
        text = page.markdown

        graphics = []
        if hasattr(page, 'images') and page.images:
            for img in page.images:
                graphics.append({
                    "page": page_num,
                    "id": img.id
                })

        return {
            "page": page_num,
            "text": f"\n\n## Página {page_num}\n\n{text}",
            "graphics_data": graphics,
            "success": True
        }
    
    async def extract_with_mistral_ocr(self, image_paths: List[str]) -> tuple[str, List[Dict]]:
        """Orquestador asíncrono de Mistral OCR"""
        print(f" Procesando {len(image_paths)} páginas con Mistral OCR...")
        
        tasks = [
            self.process_single_image_mistral(img_path, i+1) 
            for i, img_path in enumerate(image_paths)
        ]
        results = await asyncio.gather(*tasks)
        
        all_text = []
        all_graphics = []
        
        for result in results:
            all_text.append(result["text"])
            all_graphics.extend(result["graphics_data"])
        
        combined_text = "".join(all_text)
        print(f"✅ OCR completo. {len(all_graphics)} gráficos encontrados.")
        
        return combined_text, all_graphics
    
    async def analyze_single_image_gemini(self, image_path: str, page_num: int) -> tuple[str, bool, int]:
        """
        Analiza una imagen con Gemini Vision (100% Asíncrono)
        """
        try:
            
            img = Image.open(image_path)
            prompt = f"""--- INSTRUCCIONES ---
            1. Analiza la página {page_num} y describe su contenido clave en formato Markdown.
            2. Busca gráficos, tablas o diagramas.
            3. Responde EXACTAMENTE en este formato:

            <analysis_markdown>
            [análisis completo en Markdown]
            </analysis_markdown>

            <graphics_json>
            [
            {{"type": "tipo de gráfico", "description": "descripción breve"}},
            {{"type": "tabla", "description": "descripción breve"}}
            ]
            </graphics_json>

            Si no hay gráficos, devuelve lista vacía [].
            """
            response = await self.gemini_vision_model.generate_content_async([prompt, img])
            
            return (response.text, True, page_num)
        
        except Exception as e:
            print(f"Error en Gemini para {image_path}: {e}")
            return (f"Error: {e}", False, page_num)


    async def analyze_with_gemini_vision(self, image_paths: List[str]) -> tuple[str, List[Dict]]:
        """Orquestador asíncrono de Gemini Vision"""
        print(f"🔄 Analizando {len(image_paths)} páginas con Gemini Vision...")
        
        tasks = [
            self.analyze_single_image_gemini(img_path, i+1)
            for i, img_path in enumerate(image_paths)
        ]
        results = await asyncio.gather(*tasks)
                
        all_analysis = []
        all_graphics = []
        
        for raw_text, success, page_num in results:
            if not success:
                all_analysis.append(f"\n\n## Página {page_num}\n\n{raw_text}")
                continue
            
            try:
                md_part = raw_text.split('<analysis_markdown>')[1].split('</analysis_markdown>')[0].strip()
                all_analysis.append(f"\n\n## Página {page_num} (Análisis Gemini)\n\n{md_part}")

                json_part = raw_text.split('<graphics_json>')[1].split('</graphics_json>')[0].strip()
                graphics_on_page = json.loads(json_part)
                
                for graphic in graphics_on_page:
                    graphic['page'] = page_num
                    all_graphics.append(graphic)
            except Exception as e:
                print(f" Error parseando P{page_num}: {e}")
                all_analysis.append(f"\n\n## Página {page_num}\n\nError al parsear.")
        
        combined_analysis = "\n".join(all_analysis)
        print(f" Análisis completo. {len(all_graphics)} gráficos encontrados.")
        
        return combined_analysis, all_graphics
    


    async def classify_graphics(self, graphics: List[Dict]) -> List[GraphicInfo]:
        """Clasifica gráficos en: bar_chart, line_chart, text usando LangChain"""
        if not graphics:
            return []
        
        print(f" Clasificando {len(graphics)} gráficos...")
        
        is_gemini_data = any(g.get("description") is not None for g in graphics if g)

        if is_gemini_data:
            print("    Detectados datos de Gemini Vision. Usando LLM para clasificar y extraer...")
            parser = PydanticOutputParser(pydantic_object=GraphicClassification)
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", """Eres un experto en análisis de documentos.
                Tu tarea es analizar la siguiente lista de descripciones de gráficos.
                Para CADA gráfico, elige el tipo de estructura de datos MÁS APROPIADO:
                - bar_chart: Gráfico de barras
                - line_chart: Gráfico lineal
                - text: Bloque de texto
                - table: Tabla
                - unknown: No identificado

                Intenta extraer los datos clave (como 'data', 'headers', 'rows', 'title', 'legend', 'source') 
                si la descripción o el contexto lo permiten. Si no, deja los campos de datos vacíos.
                Genera una descripción mejorada para cada gráfico.
                
                {format_instructions}"""),
                ("human", """Clasifica y extrae datos de estos gráficos:
                {graphics_list}

                Para cada uno, asigna el tipo correcto y genera una descripción mejorada.""")
            ])
            
            chain = prompt | self.gemini_chat | parser
            graphics_str = json.dumps(graphics, indent=2, ensure_ascii=False)
            
            try:
                result = await chain.ainvoke({
                    "graphics_list": graphics_str,
                    "format_instructions": parser.get_format_instructions()
                })
                print(f"✅ Clasificación LLM completa: {len(result.graphics)} gráficos.")
                return result.graphics
            except Exception as e:
                print(f" Error en clasificación LLM: {e}")
                
                return [
                    UnknownInfo(
                        page=g.get('page', 0),
                        description=g.get('description', 'Error en clasificación LLM'),
                        id=g.get('id')
                    ) for g in graphics
                ]
        
        else:

            print("    Detectados datos de Mistral OCR (solo IDs). Formateando como 'UnknownInfo'...")
            mistral_graphics = []
            for g in graphics:
                if g.get("description") is None:
                    mistral_graphics.append(
                        UnknownInfo(
                            page=g.get('page', 0),
                            description="Gráfico detectado por OCR (tipo no analizado)",
                            id=g.get('id')
                        )
                    )
            print(f" Formateo de Mistral completo: {len(mistral_graphics)} gráficos.")
            return mistral_graphics
    
    async def generate_metadata(self, text: str, filename: str) -> tuple[str, str]:
        """Genera título y resumen usando LangChain"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Eres un asistente que genera títulos y resúmenes concisos."),
            ("human", """Basado en el siguiente texto de un documento, genera:
            1. Un título conciso (máximo 10 palabras)
            2. Un resumen breve (2-3 frases)
            TEXTO DEL DOCUMENTO:
            {text}
            Responde en formato:
            Título: [tu título]
            Resumen: [tu resumen]""")
        ])
        
        chain = prompt | self.gemini_chat
        
        try:
            response = await chain.ainvoke({"text": text[:5000]}) 
            lines = response.content.split('\n')
            title = f"Análisis de {filename}"
            summary = "No se pudo generar resumen."
            
            for line in lines:
                if line.startswith("Título:"):
                    title = line.replace("Título:", "").strip()
                if line.startswith("Resumen:"):
                    summary = line.replace("Resumen:", "").strip()
            
            return title, summary
        except Exception as e:
            print(f" Error generando metadata: {e}")
            return f"Análisis de {filename}", "No se pudo generar resumen."