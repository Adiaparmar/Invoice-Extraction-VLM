import os
import json
import requests
import time
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv

from src.utils.logger import setup_logger
from src.utils.image_utils import image_to_base64
from config.prompts import EXTRACTION_PROMPT

load_dotenv()

logger = setup_logger(__name__)


class VLMExtractor:
    def __init__(self, model: str = "qwen/qwen-2.5-vl-7b-instruct:free", timeout: int = 30, max_retries: int = 3):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables")
        
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
    
    def extract(self, image_path: str, prompt: str = EXTRACTION_PROMPT) -> Dict[str, Any]:
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image_b64 = image_to_base64(image_path)
        
        for attempt in range(self.max_retries):
            try:
                response = self._call_api(image_b64, prompt)
                extracted_data = self._parse_response(response)
                
                return {
                    "model": self.model,
                    "data": extracted_data,
                    "raw_response": response,
                    "success": True
                }
            
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"All retries failed for {image_path}")
                    return {
                        "model": self.model,
                        "data": {},
                        "error": str(e),
                        "success": False
                    }
    
    def _call_api(self, image_b64: str, prompt: str) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            }
                        }
                    ]
                }
            ]
        }
        
        response = requests.post(
            self.base_url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )
        
        response.raise_for_status()
        return response.json()
    
    def _parse_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        try:
            content = response["choices"][0]["message"]["content"]
            
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            return json.loads(content)
        
        except (KeyError, json.JSONDecodeError) as e:
            logger.error(f"Failed to parse response: {str(e)}")
            raise ValueError(f"Invalid response format: {str(e)}")
