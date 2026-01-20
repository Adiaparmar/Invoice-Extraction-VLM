import sys
import json
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.ocr_baseline import OCRBaseline
from src.validation.validator import ValidationLayer
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def process_ocr_batch(image_dir, ground_truth_dir=None, output_dir="data/outputs/ocr_results", output_file="data/outputs/ocr_batch_results.json"):
    print(f"\n{'='*70}")
    print("OCR-Only Batch Processing with Validation")
    print(f"{'='*70}\n")
    
    print("Initializing PaddleOCR...")
    ocr = OCRBaseline()
    print("✓ OCR initialized")
    
    print("Initializing validator with fuzzy matching...")
    validator = ValidationLayer(confidence_threshold=80)
    print("✓ Validator initialized\n")
    
    image_path = Path(image_dir)
    image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
    
    if not image_files:
        print(f"✗ No images found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images to process\n")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = []
    successful = 0
    failed = 0
    validated_count = 0
    total_accuracy = 0.0
    total_hallucinations = 0
    
    for img_file in tqdm(image_files, desc="Processing with OCR"):
        result = {
            'image_path': str(img_file),
            'image_name': img_file.name,
            'success': False,
            'ocr_result': None,
            'validation_result': None,
            'errors': []
        }
        
        try:
            ocr_result = ocr.extract(str(img_file))
            
            result['ocr_result'] = {
                'success': ocr_result['success'],
                'text_blocks': len(ocr_result.get('bounding_boxes', [])),
                'extracted_fields': ocr_result.get('extracted_fields', {}),
                'full_text_length': len(ocr_result.get('full_text', ''))
            }
            
            ground_truth = None
            if ground_truth_dir:
                gt_file = Path(ground_truth_dir) / f"{img_file.stem}.txt"
                if gt_file.exists():
                    try:
                        with open(gt_file, 'r', encoding='utf-8') as f:
                            ground_truth = json.load(f)
                    except Exception as e:
                        logger.warning(f"Could not load ground truth for {img_file.name}: {e}")
            
            if ground_truth and ocr_result['success']:
                validation_result = validator.validate_extraction(
                    ocr_output=ocr_result['extracted_fields'],
                    ground_truth=ground_truth
                )
                result['validation_result'] = validation_result
                
                validated_count += 1
                total_accuracy += validation_result['summary']['accuracy']
                total_hallucinations += validation_result['summary']['hallucinations']
            
            output_file_path = output_path / f"{img_file.stem}_ocr.json"
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            result['success'] = ocr_result['success']
            
            if ocr_result['success']:
                successful += 1
            else:
                failed += 1
                
        except Exception as e:
            logger.error(f"Failed to process {img_file.name}: {e}")
            result['errors'].append(str(e))
            failed += 1
        
        results.append(result)
    
    batch_result = {
        'total_processed': len(image_files),
        'successful': successful,
        'failed': failed,
        'success_rate': (successful / len(image_files) * 100) if image_files else 0,
        'validation_stats': {
            'total_validated': validated_count,
            'average_accuracy': total_accuracy / validated_count if validated_count > 0 else 0,
            'hallucinations': total_hallucinations
        },
        'results': results
    }
    
    if output_file:
        output_file_path = Path(output_file)
        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(batch_result, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*70}")
    print("OCR Processing Complete")
    print(f"{'='*70}\n")
    
    print(f"Total Processed: {len(image_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success Rate: {batch_result['success_rate']:.1f}%\n")
    
    if validated_count > 0:
        print("Validation Statistics:")
        print(f"  Validated: {validated_count}")
        print(f"  Average Accuracy: {batch_result['validation_stats']['average_accuracy']:.1f}%")
        print(f"  Hallucinations: {total_hallucinations}\n")
    
    print(f"Individual results saved to: {output_dir}")
    print(f"Consolidated results saved to: {output_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    process_ocr_batch(
        image_dir="data/test/img",
        ground_truth_dir="data/test/entities",
        output_dir="data/outputs/ocr_results",
        output_file="data/outputs/ocr_batch_results.json"
    )
