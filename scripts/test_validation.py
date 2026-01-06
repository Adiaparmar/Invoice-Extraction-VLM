import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.extraction.ocr_baseline import OCRBaseline
from src.validation.validator import ValidationLayer
from src.utils.config_loader import load_config


def load_ground_truth(image_name: str) -> dict:
    gt_path = Path(f"data/raw/sroie_dataset/entities/{image_name}.txt")
    
    if not gt_path.exists():
        entity_name = Path(image_name).stem
        gt_path = Path(f"data/raw/{entity_name}.txt")
    
    if gt_path.exists():
        with open(gt_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    return {}


def test_validation(image_path: str):
    print(f"\n{'='*60}")
    print("Testing Validation Layer")
    print(f"{'='*60}\n")
    
    image_name = Path(image_path).stem
    
    print("Step 1: Extracting with OCR...")
    ocr = OCRBaseline()
    ocr_result = ocr.extract(image_path)
    
    if ocr_result['success']:
        print(f"✓ OCR extracted {len(ocr_result['bounding_boxes'])} text blocks")
    else:
        print(f"✗ OCR failed: {ocr_result.get('error')}")
    
    print("\nStep 2: Extracting with VLM...")
    config = load_config()
    vlm = VLMExtractor(model=config['vlm']['models'][0])
    vlm_result = vlm.extract(image_path)
    
    if vlm_result['success']:
        print(f"✓ VLM extraction successful")
        print(f"  Model: {vlm_result['model']}")
    else:
        print(f"✗ VLM failed: {vlm_result.get('error')}")
        return
    
    print("\nStep 3: Loading ground truth...")
    ground_truth = load_ground_truth(image_name)
    
    if ground_truth:
        print(f"✓ Ground truth loaded with {len(ground_truth)} fields")
    else:
        print("⚠ No ground truth found, validation will be limited")
    
    print("\nStep 4: Validating extraction...")
    validator = ValidationLayer(confidence_threshold=80)
    
    validation = validator.validate_extraction(
        vlm_output=vlm_result['data'],
        ground_truth=ground_truth,
        ocr_output=ocr_result['extracted_fields']
    )
    
    print(f"\n{'='*60}")
    print("Validation Results")
    print(f"{'='*60}\n")
    
    for field, result in validation['field_results'].items():
        status_icon = "✓" if result['status'] == 'correct' else "✗" if result['status'] == 'incorrect' else "~"
        hallucination = " [HALLUCINATION]" if result['is_hallucination'] else ""
        
        print(f"{status_icon} {field.upper()}")
        print(f"  VLM:    {result['vlm_value']}")
        print(f"  GT:     {result['ground_truth']}")
        print(f"  OCR:    {result['ocr_value']}")
        print(f"  Status: {result['status']} (confidence: {result['confidence']})")
        print(f"  GT Similarity: {result['gt_similarity']:.1f}%{hallucination}")
        print()
    
    summary = validation['summary']
    print(f"{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"Accuracy: {summary['accuracy']:.1f}% ({summary['correct_fields']}/{summary['total_fields']} fields)")
    print(f"Avg Similarity: {summary['avg_similarity']:.1f}%")
    print(f"Hallucinations: {summary['hallucinations']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_validation.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)
    
    test_validation(image_path)
