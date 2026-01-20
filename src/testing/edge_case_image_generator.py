from PIL import Image, ImageFilter, ImageEnhance, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import random
import cv2


class EdgeCaseImageGenerator:
    """Generate synthetic edge case images for testing"""
    
    def __init__(self, source_dir: str = "data/test/img", output_dir: str = "data/edge_cases"):
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for each edge case type
        self.case_dirs = {
            'blurry': self.output_dir / '01_blurry',
            'low_contrast': self.output_dir / '02_low_contrast',
            'noisy': self.output_dir / '03_noisy',
            'rotated': self.output_dir / '04_rotated',
            'watermarked': self.output_dir / '05_watermarked',
            'dark': self.output_dir / '06_dark',
            'overexposed': self.output_dir / '07_overexposed',
            'compressed': self.output_dir / '08_compressed',
            'partial': self.output_dir / '09_partial_crop',
            'skewed': self.output_dir / '10_skewed'
        }
        
        for case_dir in self.case_dirs.values():
            case_dir.mkdir(parents=True, exist_ok=True)
    
    def select_random_images(self, count: int = 20) -> list:
        """Select random images from source directory"""
        all_images = list(self.source_dir.glob("*.jpg"))
        
        if len(all_images) < count:
            print(f"Warning: Only {len(all_images)} images available, using all")
            return all_images
        
        return random.sample(all_images, count)
    
    def create_blurry_image(self, image_path: Path, severity: str = 'medium') -> Path:
        """Apply blur effect"""
        img = Image.open(image_path)
        
        blur_radius = {
            'light': 2,
            'medium': 5,
            'severe': 10
        }[severity]
        
        blurred = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        output_path = self.case_dirs['blurry'] / f"{image_path.stem}_{severity}_blur.jpg"
        blurred.save(output_path, quality=95)
        
        return output_path
    
    def create_low_contrast_image(self, image_path: Path) -> Path:
        """Reduce contrast"""
        img = Image.open(image_path)
        
        enhancer = ImageEnhance.Contrast(img)
        low_contrast = enhancer.enhance(0.3)  # Reduce to 30% contrast
        
        output_path = self.case_dirs['low_contrast'] / f"{image_path.stem}_low_contrast.jpg"
        low_contrast.save(output_path, quality=95)
        
        return output_path
    
    def create_noisy_image(self, image_path: Path) -> Path:
        """Add random noise"""
        img = Image.open(image_path)
        img_array = np.array(img)
        
        # Add Gaussian noise
        noise = np.random.normal(0, 25, img_array.shape)
        noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        
        noisy = Image.fromarray(noisy_img)
        
        output_path = self.case_dirs['noisy'] / f"{image_path.stem}_noisy.jpg"
        noisy.save(output_path, quality=95)
        
        return output_path
    
    def create_rotated_image(self, image_path: Path, angle: int = None) -> Path:
        """Rotate image"""
        img = Image.open(image_path)
        
        if angle is None:
            angle = random.choice([90, 180, 270, 15, -15, 30, -30])
        
        rotated = img.rotate(angle, expand=True, fillcolor='white')
        
        output_path = self.case_dirs['rotated'] / f"{image_path.stem}_rotated_{angle}deg.jpg"
        rotated.save(output_path, quality=95)
        
        return output_path
    
    def create_watermarked_image(self, image_path: Path) -> Path:
        """Add watermark"""
        img = Image.open(image_path).convert('RGBA')
        
        # Create watermark layer
        watermark = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(watermark)
        
        # Try to use a font, fallback to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 80)
        except:
            font = ImageFont.load_default()
        
        # Add diagonal watermark text
        text = "CONFIDENTIAL"
        
        # Calculate position (center)
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (img.width - text_width) // 2
        y = (img.height - text_height) // 2
        
        # Draw semi-transparent text
        draw.text((x, y), text, fill=(128, 128, 128, 100), font=font)
        
        # Rotate watermark
        watermark = watermark.rotate(45, expand=False)
        
        # Composite
        watermarked = Image.alpha_composite(img, watermark)
        watermarked = watermarked.convert('RGB')
        
        output_path = self.case_dirs['watermarked'] / f"{image_path.stem}_watermarked.jpg"
        watermarked.save(output_path, quality=95)
        
        return output_path
    
    def create_dark_image(self, image_path: Path) -> Path:
        """Make image darker (underexposed)"""
        img = Image.open(image_path)
        
        enhancer = ImageEnhance.Brightness(img)
        dark = enhancer.enhance(0.4)  # 40% brightness
        
        output_path = self.case_dirs['dark'] / f"{image_path.stem}_dark.jpg"
        dark.save(output_path, quality=95)
        
        return output_path
    
    def create_overexposed_image(self, image_path: Path) -> Path:
        """Make image brighter (overexposed)"""
        img = Image.open(image_path)
        
        enhancer = ImageEnhance.Brightness(img)
        bright = enhancer.enhance(1.8)  # 180% brightness
        
        output_path = self.case_dirs['overexposed'] / f"{image_path.stem}_overexposed.jpg"
        bright.save(output_path, quality=95)
        
        return output_path
    
    def create_compressed_image(self, image_path: Path) -> Path:
        """Heavy JPEG compression"""
        img = Image.open(image_path)
        
        output_path = self.case_dirs['compressed'] / f"{image_path.stem}_compressed.jpg"
        img.save(output_path, quality=10)  # Very low quality
        
        return output_path
    
    def create_partial_crop_image(self, image_path: Path) -> Path:
        """Crop part of the image"""
        img = Image.open(image_path)
        
        width, height = img.size
        
        # Crop bottom 30%
        cropped = img.crop((0, 0, width, int(height * 0.7)))
        
        output_path = self.case_dirs['partial'] / f"{image_path.stem}_partial_crop.jpg"
        cropped.save(output_path, quality=95)
        
        return output_path
    
    def create_skewed_image(self, image_path: Path) -> Path:
        """Apply perspective skew"""
        img = cv2.imread(str(image_path))
        height, width = img.shape[:2]
        
        # Define source and destination points for perspective transform
        src_points = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ])
        
        # Skew the image
        dst_points = np.float32([
            [width * 0.1, height * 0.05],
            [width * 0.9, height * 0.1],
            [width * 0.95, height * 0.9],
            [width * 0.05, height * 0.95]
        ])
        
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        skewed = cv2.warpPerspective(img, matrix, (width, height), 
                                      borderMode=cv2.BORDER_CONSTANT, 
                                      borderValue=(255, 255, 255))
        
        output_path = self.case_dirs['skewed'] / f"{image_path.stem}_skewed.jpg"
        cv2.imwrite(str(output_path), skewed)
        
        return output_path
    
    def generate_all_edge_cases(self, num_images: int = 20):
        """Generate all edge case variations"""
        
        print(f"\n{'='*70}")
        print("Edge Case Image Generator")
        print(f"{'='*70}\n")
        
        # Select random images
        print(f"Selecting {num_images} random images from {self.source_dir}...")
        selected_images = self.select_random_images(num_images)
        print(f"Selected {len(selected_images)} images\n")
        
        results = {
            'blurry': [],
            'low_contrast': [],
            'noisy': [],
            'rotated': [],
            'watermarked': [],
            'dark': [],
            'overexposed': [],
            'compressed': [],
            'partial': [],
            'skewed': []
        }
        
        total_generated = 0
        
        # Generate edge cases
        for i, img_path in enumerate(selected_images, 1):
            print(f"Processing {i}/{len(selected_images)}: {img_path.name}")
            
            try:
                # Generate different variations
                results['blurry'].append(self.create_blurry_image(img_path, 'medium'))
                results['low_contrast'].append(self.create_low_contrast_image(img_path))
                results['noisy'].append(self.create_noisy_image(img_path))
                results['rotated'].append(self.create_rotated_image(img_path))
                results['watermarked'].append(self.create_watermarked_image(img_path))
                results['dark'].append(self.create_dark_image(img_path))
                results['overexposed'].append(self.create_overexposed_image(img_path))
                results['compressed'].append(self.create_compressed_image(img_path))
                results['partial'].append(self.create_partial_crop_image(img_path))
                results['skewed'].append(self.create_skewed_image(img_path))
                
                total_generated += 10  # 10 variations per image
                
            except Exception as e:
                print(f"  ❌ Error processing {img_path.name}: {e}")
        
        print(f"\n{'='*70}")
        print("Generation Complete")
        print(f"{'='*70}\n")
        
        print(f"Total Images Generated: {total_generated}\n")
        
        print("Edge Cases by Type:")
        for case_type, paths in results.items():
            print(f"  {case_type.replace('_', ' ').title():<20} {len(paths):>3} images")
        
        print(f"\nOutput Directory: {self.output_dir}")
        
        return results
