#!/usr/bin/env python3
"""
Extract annotations from words.txt or lines.txt based on folder names in train/validation/test files.
Creates three separate files with all annotations belonging to those folders.

Usage:
    python extract_by_folders.py words   # Extract from words.txt
    python extract_by_folders.py lines   # Extract from lines.txt
"""

import argparse
import sys


def load_folder_ids(filepath):
    """Load folder IDs from train/validation/test files."""
    with open(filepath, 'r') as f:
        return set(line.strip() for line in f if line.strip())


def extract_annotations(source_file, folder_ids, mode='words'):
    """Extract annotations from words.txt or lines.txt that match the folder IDs.
    
    Args:
        source_file: Path to words.txt or lines.txt
        folder_ids: Set of folder IDs to match
        mode: 'words' or 'lines' - determines parsing format
    """
    annotations = []
    
    with open(source_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            
            # words.txt format: a01-000u-00-00 ok 154 408 768 27 51 AT A
            # lines.txt format: a01-000u-00 ok 154 19 408 746 1663 91 A|MOVE|to|stop
            if mode == 'words':
                if len(parts) < 9:
                    continue
                item_id = parts[0]
                # Extract base folder ID (e.g., a01-000u from a01-000u-00-00)
                folder_id = '-'.join(item_id.split('-')[:2])
            else:  # lines
                if len(parts) < 9:
                    continue
                item_id = parts[0]
                # Extract base folder ID (e.g., a01-000u from a01-000u-00)
                folder_id = '-'.join(item_id.split('-')[:2])
            
            if folder_id in folder_ids:
                annotations.append(line)
    
    return annotations


def save_annotations(annotations, output_file, split_name, mode):
    """Save annotations to output file."""
    with open(output_file, 'w') as f:
        f.write(f"# {split_name.upper()} SET ANNOTATIONS ({mode.upper()})\n")
        f.write(f"# Total: {len(annotations)} entries\n")
        f.write('#' + '='*78 + '\n\n')
        for line in annotations:
            f.write(line + '\n')
    print(f"Created {output_file} with {len(annotations)} entries")


def main():
    parser = argparse.ArgumentParser(
        description='Extract annotations from words.txt or lines.txt based on folder splits.'
    )
    parser.add_argument(
        'mode',
        choices=['words', 'lines'],
        help='Extract from words.txt or lines.txt'
    )
    parser.add_argument(
        '--base_dir',
        default='/mnt/d/HTR/SimpleHTRNew/data/aachen word',
        help='Base directory containing split files (train.txt, validation.txt, test.txt)'
    )
    parser.add_argument(
        '--source_dir',
        default='/mnt/d/HTR/SimpleHTRNew/data/ascii',
        help='Directory containing words.txt and lines.txt'
    )
    
    args = parser.parse_args()
    
    mode = args.mode
    base_dir = args.base_dir
    source_dir = args.source_dir
    
    # Source file based on mode
    source_file = f'{source_dir}/{mode}.txt'
    
    print(f"Mode: {mode}")
    print(f"Source file: {source_file}")
    print(f"Split files directory: {base_dir}")
    print()
    
    # Load folder IDs from split files
    print("Loading folder IDs from split files...")
    train_folders = load_folder_ids(f'{base_dir}/train.txt')
    validation_folders = load_folder_ids(f'{base_dir}/validation.txt')
    test_folders = load_folder_ids(f'{base_dir}/test.txt')
    
    print(f"Train folders: {len(train_folders)}")
    print(f"Validation folders: {len(validation_folders)}")
    print(f"Test folders: {len(test_folders)}")
    
    # Output file suffix
    suffix = f'_{mode}' if mode == 'lines' else ''
    
    # Extract annotations for each split
    print(f"\nExtracting train annotations from {mode}.txt...")
    train_annotations = extract_annotations(source_file, train_folders, mode)
    save_annotations(train_annotations, f'{base_dir}/train_annotations{suffix}.txt', 'train', mode)
    
    print(f"Extracting validation annotations from {mode}.txt...")
    val_annotations = extract_annotations(source_file, validation_folders, mode)
    save_annotations(val_annotations, f'{base_dir}/validation_annotations{suffix}.txt', 'validation', mode)
    
    print(f"Extracting test annotations from {mode}.txt...")
    test_annotations = extract_annotations(source_file, test_folders, mode)
    save_annotations(test_annotations, f'{base_dir}/test_annotations{suffix}.txt', 'test', mode)
    
    # Print summary
    print("\n" + "="*80)
    print(f"SUMMARY ({mode.upper()})")
    print("="*80)
    print(f"Train annotations: {len(train_annotations)}")
    print(f"Validation annotations: {len(val_annotations)}")
    print(f"Test annotations: {len(test_annotations)}")
    print(f"Total: {len(train_annotations) + len(val_annotations) + len(test_annotations)}")


if __name__ == '__main__':
    main()
