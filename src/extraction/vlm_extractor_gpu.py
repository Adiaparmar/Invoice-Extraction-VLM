import os
import json
import torch
from typing import Dict, Any, Optional
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from src.utils.logger import setup_logger
from config.prompts import EXTRACTION_PROMPT

logger = setup_logger(__name__)


class VLMExtractorGPU:

    def __init__(
        self, 
        model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
        device: str = "auto",
        torch_dtype: str = "auto"
    ):

        self.model_name = model_name

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
      
        if torch_dtype == "auto":
            if self.device == "cuda":
                self.torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self.torch_dtype = torch.float32
        else:
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32
            }
            self.torch_dtype = dtype_map.get(torch_dtype, torch.float32)
        
        logger.info(f"Initializing {model_name} on {self.device} with dtype {self.torch_dtype}")
        
        try:
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                trust_remote_code=True
            )
            
            logger.info(f"Model loaded successfully on {self.device}")
            
            if torch.cuda.is_available():
                logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
                logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def extract(self, image_path: str, prompt: str = EXTRACTION_PROMPT) -> Dict[str, Any]:

        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            
            inputs = inputs.to(self.device)
            
            # Remove token_type_ids if present (Qwen2-VL doesn't use it)
            if 'token_type_ids' in inputs:
                inputs.pop('token_type_ids')
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    temperature=0.1,
                    top_p=0.9,
                    do_sample=True
                )
            
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            response_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
            
            extracted_data = self._parse_response(response_text)
            
            return {
                "model": self.model_name,
                "data": extracted_data,
                "raw_response": response_text,
                "success": True
            }
        
        except Exception as e:
            logger.error(f"Extraction failed for {image_path}: {str(e)}")
            return {
                "model": self.model_name,
                "data": {},
                "error": str(e),
                "success": False
            }
    
    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        try:
            content = response_text.strip()
            
            # Try to extract JSON from markdown code blocks first
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            # Try parsing as JSON
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # If JSON parsing fails, try to parse markdown format
                logger.warning("JSON parsing failed, attempting to parse markdown format")
                return self._parse_markdown_response(content)
        
        except Exception as e:
            logger.error(f"Failed to parse response: {str(e)}")
            logger.error(f"Response text: {response_text}")
            raise ValueError(f"Invalid response format: {str(e)}")
    
    def _parse_markdown_response(self, text: str) -> Dict[str, Any]:
        """Parse markdown-formatted response from models like Llama"""
        import re
        
        data = {
            "company": None,
            "date": None,
            "address": None,
            "total": None,
            "tax": None,
            "category": None,
            "items": []
        }
        
        # Extract company
        company_match = re.search(r'\*\*Company:\*\*\s*(.+?)(?:\n|$)', text)
        if company_match:
            data["company"] = company_match.group(1).strip()
        
        # Extract date
        date_match = re.search(r'\*\*Date:\*\*\s*(.+?)(?:\n|$)', text)
        if date_match:
            data["date"] = date_match.group(1).strip()
        
        # Extract address
        address_match = re.search(r'\*\*Address:\*\*\s*(.+?)(?:\n|$)', text)
        if address_match:
            data["address"] = address_match.group(1).strip()
        
        # Extract total
        total_match = re.search(r'\*\*Total:\*\*\s*(?:RM\s*)?(\d+\.?\d*)', text)
        if total_match:
            data["total"] = total_match.group(1)
        
        # Extract tax
        tax_match = re.search(r'\*\*Tax:\*\*\s*(?:RM\s*)?(\d+\.?\d*)', text)
        if tax_match:
            data["tax"] = tax_match.group(1)
        
        # Extract category
        category_match = re.search(r'\*\*Category:\*\*\s*(.+?)(?:\n|$)', text)
        if category_match:
            data["category"] = category_match.group(1).strip()
        
        # Extract items
        items_section = re.search(r'\*\*Items:\*\*\s*\n((?:.*\n)*)', text)
        if items_section:
            items_text = items_section.group(1)
            # Match lines like: - **Item Name**: quantity unit, price, total
            item_pattern = r'-\s*\*\*(.+?)\*\*:\s*(\d+)\s*unit[s]?,\s*(?:RM\s*)?(\d+\.?\d*),\s*(?:RM\s*)?(\d+\.?\d*)'
            
            for match in re.finditer(item_pattern, items_text):
                item = {
                    "name": match.group(1).strip(),
                    "quantity": float(match.group(2)),
                    "unit_price": float(match.group(3)),
                    "total": float(match.group(4))
                }
                data["items"].append(item)
        
        logger.info(f"Parsed markdown response: {data}")
        return data
    
    def clear_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("GPU cache cleared")
