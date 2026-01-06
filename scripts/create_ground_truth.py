import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def create_ground_truth_template(image_name: str):
    """Create a ground truth JSON template for manual annotation"""
    
    template = {
        "company": "",
        "date": "",
        "address": "",
        "total": "",
        "tax": ""
    }
    
    output_path = Path(f"data/raw/{image_name}.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=2)
    
    print(f"Created ground truth template: {output_path}")
    print("\nPlease fill in the correct values for:")
    print("  - company: Business/vendor name")
    print("  - date: Invoice date (DD/MM/YYYY)")
    print("  - address: Full address")
    print("  - total: Total amount")
    print("  - tax: Tax amount (if present)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python create_ground_truth.py <image_name>")
        print("Example: python create_ground_truth.py X51005230616")
        sys.exit(1)
    
    image_name = sys.argv[1].replace('.jpg', '').replace('.png', '')
    create_ground_truth_template(image_name)
