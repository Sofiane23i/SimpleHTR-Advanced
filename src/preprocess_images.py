"""
Preprocess IAM line images to proper size for HTR model.
Maintains aspect ratio, pads to target width, normalizes height.
"""
import cv2
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm

# Configuration
SOURCE_DIR = Path('../data/img')
TARGET_DIR = Path('../data/img_preprocessed')
TARGET_HEIGHT = 32
TARGET_WIDTH = 1024

def preprocess_image(img_path, target_height=32, target_width=1024):
    """
    Preprocess image:
    1. Resize to target height while maintaining aspect ratio
    2. Pad or crop to target width
    3. Normalize to grayscale
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    
    h, w = img.shape
    
    # Calculate new width to maintain aspect ratio
    new_width = int(w * target_height / h)
    
    # Resize to target height
    img = cv2.resize(img, (new_width, target_height), interpolation=cv2.INTER_AREA)
    
    # Pad or crop to target width
    if new_width < target_width:
        # Pad with white (255) on the right
        pad_width = target_width - new_width
        img = np.pad(img, ((0, 0), (0, pad_width)), mode='constant', constant_values=255)
    elif new_width > target_width:
        # Crop from center (or just take left portion)
        img = img[:, :target_width]
    
    return img

def main():
    # Find all PNG files
    all_images = list(SOURCE_DIR.glob('**/*.png'))
    # Exclude lmdb folder
    all_images = [p for p in all_images if 'lmdb' not in str(p)]
    
    print(f"Found {len(all_images)} images")
    
    processed = 0
    failed = 0
    
    for img_path in tqdm(all_images, desc="Preprocessing"):
        # Build output path (same structure)
        rel_path = img_path.relative_to(SOURCE_DIR)
        out_path = TARGET_DIR / rel_path
        
        # Create output directory
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Preprocess
        img = preprocess_image(img_path, TARGET_HEIGHT, TARGET_WIDTH)
        
        if img is not None:
            cv2.imwrite(str(out_path), img)
            processed += 1
        else:
            failed += 1
            print(f"Failed: {img_path}")
    
    # Copy gt folder
    gt_src = SOURCE_DIR / 'gt'
    gt_dst = TARGET_DIR / 'gt'
    if gt_src.exists():
        gt_dst.mkdir(parents=True, exist_ok=True)
        for f in gt_src.glob('*'):
            import shutil
            shutil.copy(f, gt_dst / f.name)
        print(f"Copied gt folder")
    
    print(f"\nDone! Processed: {processed}, Failed: {failed}")
    print(f"Output directory: {TARGET_DIR}")

if __name__ == '__main__':
    main()
