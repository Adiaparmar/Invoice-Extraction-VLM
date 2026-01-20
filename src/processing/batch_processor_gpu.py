import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from src.processing.table_detector import TableDetector
from src.processing.categorizer import ExpenseCategorizer
from src.validation.validator import ValidationLayer
from src.reporting.report_generator import ReportGenerator
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class BatchProcessorGPU:
    def __init__(self, config_path: str = "config/config.yaml", use_gpu: bool = False, use_ocr: bool = True):
        self.config = load_config(config_path)
        self.use_gpu = use_gpu
        self.use_ocr = use_ocr
        
        if use_gpu:
            logger.info("Initializing GPU-based VLM extractor")
            from src.extraction.vlm_extractor_gpu import VLMExtractorGPU
            
            model_name = self.config.get('vlm', {}).get('gpu_model', 'Qwen/Qwen2-VL-7B-Instruct')
            self.vlm = VLMExtractorGPU(model_name=model_name)
        else:
            logger.info("Initializing API-based VLM extractor")
            from src.extraction.vlm_extractor import VLMExtractor
            self.vlm = VLMExtractor(model=self.config['vlm']['models'][0])
        
        if use_ocr:
            logger.info("Initializing OCR baseline")
            from src.extraction.ocr_baseline import OCRBaseline
            self.ocr = OCRBaseline()
        else:
            logger.info("OCR disabled - skipping OCR initialization")
            self.ocr = None
        
        self.table_detector = TableDetector()
        self.categorizer = ExpenseCategorizer()
        self.validator = ValidationLayer()
        self.report_generator = ReportGenerator()
    
    def process_single_invoice(
        self,
        image_path: str,
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        result = {
            'image_path': str(image_path),
            'success': False,
            'vlm_result': None,
            'ocr_result': None,
            'table_result': None,
            'category_result': None,
            'validation_result': None,
            'errors': []
        }
        
        try:
            vlm_result = self.vlm.extract(image_path)
            result['vlm_result'] = vlm_result
            
            if not vlm_result['success']:
                result['errors'].append(f"VLM extraction failed: {vlm_result.get('error')}")
                return result
            
            if self.ocr is not None:
                ocr_result = self.ocr.extract(image_path)
                result['ocr_result'] = {
                    'success': ocr_result['success'],
                    'text_blocks': len(ocr_result.get('bounding_boxes', [])),
                    'extracted_fields': ocr_result.get('extracted_fields', {})
                }
            else:
                ocr_result = {
                    'success': False,
                    'bounding_boxes': [],
                    'extracted_fields': {}
                }
                result['ocr_result'] = {
                    'success': False,
                    'text_blocks': 0,
                    'extracted_fields': {},
                    'skipped': True
                }
            
            table_result = self.table_detector.extract_line_items(
                vlm_result['data'],
                ocr_result
            )
            result['table_result'] = table_result
            
            vlm_category = vlm_result['data'].get('category')
            category_result = self.categorizer.categorize(
                vendor_name=vlm_result['data'].get('company'),
                items=table_result['items'],
                vlm_category=vlm_category
            )
            result['category_result'] = category_result
            
            if ground_truth:
                validation_result = self.validator.validate_extraction(
                    vlm_output=vlm_result['data'],
                    ground_truth=ground_truth,
                    ocr_output=ocr_result.get('extracted_fields')
                )
                result['validation_result'] = validation_result
            
            result['invoice_data'] = {
                **vlm_result['data'],
                'items': table_result['items'],
                'category': category_result['category'],
                'category_confidence': category_result['confidence'],
                'category_source': category_result['source'],
                'item_count': table_result['item_count'],
                'totals_match': table_result['totals_match'],
                'calculated_total': table_result['calculated_total']
            }
            
            result['success'] = True
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {str(e)}")
            result['errors'].append(str(e))
        
        return result
    
    def process_batch(
        self,
        image_dir: str,
        ground_truth_dir: Optional[str] = None,
        output_file: Optional[str] = None,
        individual_output_dir: Optional[str] = None
    ) -> Dict[str, Any]:

        image_path = Path(image_dir)
        
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
        
        if not image_files:
            logger.warning(f"No images found in {image_dir}")
            return {'processed': 0, 'results': []}
        
        logger.info(f"Found {len(image_files)} images to process")
        logger.info(f"Using {'GPU' if self.use_gpu else 'API'} mode")
  
        if individual_output_dir:
            individual_path = Path(individual_output_dir)
            individual_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Individual results will be saved to {individual_output_dir}")
        
        results = []
        successful = 0
        failed = 0
        
        for img_file in tqdm(image_files, desc="Processing invoices"):
            ground_truth = None
            if ground_truth_dir:
                gt_file = Path(ground_truth_dir) / f"{img_file.stem}.txt"
                if gt_file.exists():
                    try:
                        with open(gt_file, 'r', encoding='utf-8') as f:
                            ground_truth = json.load(f)
                    except Exception as e:
                        logger.warning(f"Could not load ground truth for {img_file.name}: {e}")
           
            result = self.process_single_invoice(str(img_file), ground_truth)
            results.append(result)
            
            if result['success']:
                successful += 1
            else:
                failed += 1
            
            if individual_output_dir:
                individual_file = individual_path / f"{img_file.stem}_result.json"
                try:
                    with open(individual_file, 'w', encoding='utf-8') as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)
                except Exception as e:
                    logger.error(f"Failed to save individual result for {img_file.name}: {e}")
           
            if self.use_gpu and (successful + failed) % 10 == 0:
                self.vlm.clear_cache()
        
        batch_result = {
            'total_processed': len(image_files),
            'successful': successful,
            'failed': failed,
            'success_rate': (successful / len(image_files) * 100) if image_files else 0,
            'mode': 'GPU' if self.use_gpu else 'API',
            'results': results
        }
        
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(batch_result, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Batch results saved to {output_path}")
        
        if individual_output_dir:
            logger.info(f"Saved {len(image_files)} individual result files to {individual_output_dir}")
        
        if self.use_gpu:
            self.vlm.clear_cache()
        
        return batch_result
    
    def generate_batch_reports(
        self,
        batch_result: Dict[str, Any],
        report_name: str = "batch_report"
    ) -> Dict[str, str]:
        invoices = []
        for result in batch_result['results']:
            if result['success'] and 'invoice_data' in result:
                invoices.append(result['invoice_data'])
        
        if not invoices:
            logger.warning("No successful invoices to generate reports")
            return {}
        
        reports = self.report_generator.generate_all_reports(invoices, report_name)
        
        return reports
    
    def get_batch_statistics(self, batch_result: Dict[str, Any]) -> Dict[str, Any]:
        stats = {
            'total': batch_result['total_processed'],
            'successful': batch_result['successful'],
            'failed': batch_result['failed'],
            'success_rate': batch_result['success_rate'],
            'mode': batch_result.get('mode', 'Unknown'),
            'vlm_errors': 0,
            'ocr_errors': 0,
            'validation_stats': {
                'total_validated': 0,
                'average_accuracy': 0.0,
                'hallucinations': 0
            },
            'category_distribution': {},
            'totals_match_rate': 0.0
        }
        
        validated_count = 0
        total_accuracy = 0.0
        total_hallucinations = 0
        totals_matched = 0
        total_with_items = 0
        
        for result in batch_result['results']:
            if not result['success']:
                if result.get('vlm_result') and not result['vlm_result']['success']:
                    stats['vlm_errors'] += 1
                if result.get('ocr_result') and not result['ocr_result']['success']:
                    stats['ocr_errors'] += 1

            if result.get('validation_result'):
                validated_count += 1
                summary = result['validation_result']['summary']
                total_accuracy += summary['accuracy']
                total_hallucinations += summary['hallucinations']

            if result.get('category_result'):
                category = result['category_result']['category']
                stats['category_distribution'][category] = \
                    stats['category_distribution'].get(category, 0) + 1

            if result.get('table_result'):
                total_with_items += 1
                if result['table_result']['totals_match']:
                    totals_matched += 1

        if validated_count > 0:
            stats['validation_stats']['total_validated'] = validated_count
            stats['validation_stats']['average_accuracy'] = total_accuracy / validated_count
            stats['validation_stats']['hallucinations'] = total_hallucinations
        
        if total_with_items > 0:
            stats['totals_match_rate'] = (totals_matched / total_with_items) * 100
        
        return stats
