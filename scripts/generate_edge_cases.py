import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.testing.edge_case_image_generator import EdgeCaseImageGenerator


def generate_edge_case_images():
    print(f"\n{'='*70}")
    print("Generate Edge Case Test Images")
    print(f"{'='*70}\n")
    
    source_dir = "data/test/img"
    if not Path(source_dir).exists():
        print(f"Error: Source directory not found: {source_dir}")
        print("\nPlease ensure the SROIE dataset is in data/test/")
        return
    
    generator = EdgeCaseImageGenerator(source_dir=source_dir, output_dir="data/edge_cases")
    
    print("This will create 10 variations of 20 random images (200 total images)\n")
    
    num_images = 20
    print(f"Generating edge cases from {num_images} random images...\n")
    
    results = generator.generate_all_edge_cases(num_images=num_images)
    
    print(f"\n{'='*70}")
    print("Edge Case Types Generated")
    print(f"{'='*70}\n")
    
    print("1. BLURRY - Gaussian blur applied (simulates out-of-focus camera)")
    print("2. LOW CONTRAST - Reduced contrast (simulates poor lighting)")
    print("3. NOISY - Random noise added (simulates sensor noise)")
    print("4. ROTATED - Various rotation angles (simulates misaligned scans)")
    print("5. WATERMARKED - Semi-transparent watermark (simulates protected docs)")
    print("6. DARK - Underexposed (simulates poor lighting)")
    print("7. OVEREXPOSED - Overexposed (simulates flash/bright light)")
    print("8. COMPRESSED - Heavy JPEG compression (simulates low-quality scans)")
    print("9. PARTIAL CROP - Bottom portion cropped (simulates incomplete scans)")
    print("10. SKEWED - Perspective distortion (simulates angled scans)")
    
    print(f"\n{'='*70}")
    print("Next Steps")
    print(f"{'='*70}\n")
    
    print("1. Review generated images in: data/edge_cases/")
    print("2. Run batch processing on edge cases:")
    print("   python scripts/run_edge_case_batch.py")
    print("3. Analyze results to identify weaknesses")
    print()


if __name__ == "__main__":
    generate_edge_case_images()
