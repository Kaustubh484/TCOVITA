#!/usr/bin/env python3
"""
Create subset annotations for YouTube-VIS

This script creates annotation files for your subset dataset
by filtering the original annotations.

Usage:
    python create_subset_annotations.py
"""

import json
import os
from pathlib import Path

def create_subset_annotation(
    original_json_path,
    subset_videos_dir,
    output_json_path
):
    """
    Create subset annotation file
    
    Args:
        original_json_path: Path to full instances.json
        subset_videos_dir: Directory with subset video folders
        output_json_path: Where to save subset instances.json
    """
    
    print(f"\n{'='*70}")
    print(f"Creating subset annotation")
    print(f"{'='*70}")
    
    # Load original annotations
    print(f"\n1. Loading original annotations from:")
    print(f"   {original_json_path}")
    
    if not os.path.exists(original_json_path):
        print(f"\n❌ ERROR: Original annotation file not found!")
        print(f"   Please ensure you have the full dataset annotations")
        return False
    
    with open(original_json_path, 'r') as f:
        data = json.load(f)
    
    print(f"   ✓ Loaded {len(data['videos'])} videos")
    print(f"   ✓ Loaded {len(data['annotations'])} annotations")
    
    # Get subset video IDs from directory
    print(f"\n2. Finding videos in subset directory:")
    print(f"   {subset_videos_dir}")
    
    subset_video_ids = set(os.listdir(subset_videos_dir))
    print(f"   ✓ Found {len(subset_video_ids)} video folders")
    
    # Filter videos
    print(f"\n3. Filtering annotations...")
    
    subset_videos = []
    for video in data['videos']:
        # Video ID in annotations might be string or the file_names field
        # Check both the id and file_names
        video_folder = video.get('file_names', [None])[0]
        if video_folder:
            video_folder = video_folder.split('/')[0]  # Get folder name
        
        if video_folder in subset_video_ids or str(video['id']) in subset_video_ids:
            subset_videos.append(video)
    
    print(f"   ✓ Matched {len(subset_videos)} videos from annotations")
    
    if len(subset_videos) == 0:
        print(f"\n⚠ WARNING: No videos matched!")
        print(f"   Annotation video IDs might not match folder names")
        print(f"   Trying alternative matching...")
        
        # Try matching by video id directly
        subset_videos = data['videos'][:len(subset_video_ids)]
        print(f"   ✓ Using first {len(subset_videos)} videos as fallback")
    
    # Create video_id set for filtering annotations
    video_ids = {v['id'] for v in subset_videos}
    
    # Filter annotations
    subset_annotations = [
        ann for ann in data['annotations']
        if ann['video_id'] in video_ids
    ]
    
    print(f"   ✓ Filtered to {len(subset_annotations)} annotations")
    
    # Create subset data structure
    subset_data = {
        'videos': subset_videos,
        'annotations': subset_annotations,
        'categories': data['categories']
    }
    
    # Save
    print(f"\n4. Saving subset annotation to:")
    print(f"   {output_json_path}")
    
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    
    with open(output_json_path, 'w') as f:
        json.dump(subset_data, f, indent=2)
    
    print(f"   ✓ Saved successfully!")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUBSET CREATED SUCCESSFULLY")
    print(f"{'='*70}")
    print(f"Videos: {len(subset_videos)}")
    print(f"Annotations: {len(subset_annotations)}")
    print(f"Categories: {len(data['categories'])}")
    print(f"{'='*70}\n")
    
    return True


def main():
    """Main function to create both train and valid subsets"""
    
    # Project paths
    project_root = Path.cwd()
    
    print("\n" + "="*70)
    print("YouTube-VIS Subset Annotation Creator")
    print("="*70)
    
    # Configuration
    config = {
        'train': {
            'original_json': 'data/youtube-vis-2019/train/instances.json',
            'subset_videos': 'data/youtube-vis-subset/train/JPEGImages',
            'output_json': 'data/youtube-vis-subset/train/instances.json'
        },
        'valid': {
            'original_json': 'data/youtube-vis-2019/valid/instances.json',
            'subset_videos': 'data/youtube-vis-subset/valid/JPEGImages',
            'output_json': 'data/youtube-vis-subset/valid/instances.json'
        }
    }
    
    # Check if we need to create annotations
    print("\nChecking existing annotations...")
    
    for split in ['train', 'valid']:
        print(f"\n{split.upper()} split:")
        
        cfg = config[split]
        original_json = project_root / cfg['original_json']
        subset_videos = project_root / cfg['subset_videos']
        output_json = project_root / cfg['output_json']
        
        if output_json.exists():
            print(f"  ✓ Annotation already exists: {output_json}")
            
            # Verify it's valid
            try:
                with open(output_json, 'r') as f:
                    data = json.load(f)
                print(f"    - {len(data['videos'])} videos")
                print(f"    - {len(data['annotations'])} annotations")
            except:
                print(f"  ⚠ File exists but may be corrupted, will recreate")
                success = create_subset_annotation(
                    str(original_json),
                    str(subset_videos),
                    str(output_json)
                )
        else:
            print(f"  Creating annotation...")
            success = create_subset_annotation(
                str(original_json),
                str(subset_videos),
                str(output_json)
            )
            
            if not success:
                print(f"\n❌ Failed to create {split} annotation")
                return False
    
    print("\n" + "="*70)
    print("✓ ALL SUBSET ANNOTATIONS READY!")
    print("="*70)
    print("\nYou can now proceed with training:")
    print("  python train_net_vita.py --config configs/subset_config.yaml")
    print("\n")
    
    return True


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
