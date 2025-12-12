"""
Check a few samples to verify image-label alignment
"""
import os
from pathlib import Path

# Read annotation file
annotation_file = Path('../data/img/gt/words.txt')

samples = []
with open(annotation_file, 'r') as f:
    for line in f:
        if line.startswith('#') or not line.strip():
            continue
        parts = line.strip().split(' ')
        if len(parts) < 9:
            continue
        
        file_id = parts[0]
        status = parts[1]
        gt_text = ' '.join(parts[8:]).replace('|', ' ')
        
        # Build image path
        parts_split = file_id.split('-')
        subdir1 = parts_split[0]
        subdir2 = f"{parts_split[0]}-{parts_split[1]}"
        img_path = Path(f'../data/img/{subdir1}/{subdir2}/{file_id}.png')
        
        if img_path.exists():
            samples.append({
                'id': file_id,
                'path': str(img_path),
                'text': gt_text,
                'status': status
            })

print(f"Total valid samples: {len(samples)}")
print("\n=== First 10 samples ===")
for i, s in enumerate(samples[:10]):
    print(f"\n{i+1}. ID: {s['id']}")
    print(f"   Status: {s['status']}")
    print(f"   Text: '{s['text']}'")
    print(f"   Path exists: {Path(s['path']).exists()}")
    
    # Check image dimensions
    try:
        import cv2
        img = cv2.imread(s['path'], cv2.IMREAD_GRAYSCALE)
        if img is not None:
            h, w = img.shape
            print(f"   Image size: {w}x{h}")
            print(f"   Chars per pixel: {len(s['text'])/w:.3f}")
        else:
            print(f"   ERROR: Could not read image!")
    except:
        print(f"   (cv2 not available)")

print("\n=== Sample text lengths ===")
text_lengths = [len(s['text']) for s in samples]
print(f"Min text length: {min(text_lengths)}")
print(f"Max text length: {max(text_lengths)}")
print(f"Avg text length: {sum(text_lengths)/len(text_lengths):.1f}")

# Check for very long texts
long_samples = [s for s in samples if len(s['text']) > 100]
print(f"\nSamples with text > 100 chars: {len(long_samples)}")
if long_samples:
    print("First 3 long samples:")
    for s in long_samples[:3]:
        print(f"  '{s['text'][:50]}...' (len={len(s['text'])})")
