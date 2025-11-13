import base64
import json
import asyncio
from typing import List, Dict
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.schema.messages import HumanMessage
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
    
    #httpsx httpcore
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
        y extrae TANTO el análisis en markdown COMO los gráficos estructurados.
        """
        try:
            # 1. Preparamos el parser y las instrucciones
            parser = PydanticOutputParser(pydantic_object=GraphicClassification)
            format_instructions = parser.get_format_instructions()

            # 2. Preparamos el prompt
            prompt_text = f"""--- INSTRUCCIONES ---
            1. Analiza la página {page_num} y describe su contenido clave en formato Markdown.
            2. Busca gráficos, tablas o diagramas. Para cada uno, extrae TANTOS DATOS COMO SEA POSIBLE (títulos, ejes, leyenda y los valores numéricos de las barras/líneas).
            3. Responde EXACTAMENTE en este formato:

            <analysis_markdown>
            [Aquí va tu análisis completo en Markdown de la página]
            </analysis_markdown>

            <graphics_json>
            {format_instructions}
            </graphics_json>
            """
            
            # 3. Preparamos la imagen
            with Image.open(image_path) as img:
                with open(image_path, "rb") as image_file:
                    image_data = base64.b64encode(image_file.read()).decode("utf-8")
                    # Corregir formato de imagen
                    img_format = img.format.lower()
                    if img_format == "jpeg":
                        img_format = "image/jpeg"
                    elif img_format == "png":
                        img_format = "image/png"
                    else:
                        img_format = f"image/{img_format}"
                        
                    image_url = f"data:{img_format};base64,{image_data}"

            # 4. Creamos el mensaje multimodal para LangChain
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ]
            )

            # 5. Llamamos al LLM (el 'chat' ahora ve la imagen)
            response = await self.gemini_chat.ainvoke([msg])
            
            # 6. Devolvemos el texto crudo para que el orquestador lo parsee
            return (response.content, True, page_num)
        
        except Exception as e:
            print(f"Error en Gemini para {image_path}: {e}")
            return (f"Error: {e}", False, page_num)


    # --- 2. SEGUNDA FUNCIÓN REEMPLAZADA ---
    async def analyze_with_gemini_vision(self, image_paths: List[str]) -> tuple[str, List[GraphicInfo]]:
        """
        Orquestador asíncrono de Gemini Vision.
        Ahora también parsea el JSON estructurado.
        """
        print(f"🔄 Analizando {len(image_paths)} páginas con Gemini Vision...")
        
        tasks = [
            self.analyze_single_image_gemini(img_path, i+1)
            for i, img_path in enumerate(image_paths)
        ]
        results = await asyncio.gather(*tasks)
                
        all_analysis = []
        all_graphics = [] 
        
        # 1. Definimos el parser aquí para validar
        parser = PydanticOutputParser(pydantic_object=GraphicClassification)
        
        for raw_text, success, page_num in results:
            if not success:
                all_analysis.append(f"\n\n## Página {page_num}\n\n{raw_text}")
                continue
            
            try:
                # 2. Extraemos el Markdown
                md_part = raw_text.split('<analysis_markdown>')[1].split('</analysis_markdown>')[0].strip()
                all_analysis.append(f"\n\n## Página {page_num} (Análisis Gemini)\n\n{md_part}")

                # 3. Extraemos y PARSEAMOS el JSON
                json_part = raw_text.split('<graphics_json>')[1].split('</graphics_json>')[0].strip()
                
                # Usamos el parser de Pydantic para validar
                parsed_data: GraphicClassification = parser.parse(json_part)
                
                # Asignamos el número de página a los gráficos validados
                for graphic in parsed_data.graphics:
                    graphic.page = page_num
                    all_graphics.append(graphic)
                    
            except Exception as e:
                print(f"❌ Error parseando P{page_num} (Gemini): {e}")
                all_analysis.append(f"\n\n## Página {page_num}\n\nError al parsear la respuesta estructurada.")
        
        combined_analysis = "\n".join(all_analysis)
        print(f"✅ Análisis completo. {len(all_graphics)} gráficos estructurados encontrados.")
        
        # 4. Devolvemos los datos estructurados (¡ya no son dicts!)
        return combined_analysis, all_graphics


    # --- 3. TERCERA FUNCIÓN REEMPLAZADA ---
    async def classify_graphics(self, raw_graphics_list: List[Dict]) -> List[GraphicInfo]:
        """
        formatea los datos de MISTRAL (solo IDs) como 'UnknownInfo'.
        YA NO LLAMA A NINGÚN LLM.
        """
        if not raw_graphics_list:
            return []
        
        print(f"🏷️ [NODO 4] Formateando {len(raw_graphics_list)} gráficos de Mistral...")
        
        mistral_graphics = []
        for g in raw_graphics_list:
            # (esto evita procesar dos veces en modo 'ambos')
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