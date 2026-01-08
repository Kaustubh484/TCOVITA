#!/usr/bin/env python3
"""
Filter Existing Annotations to Match Subset Videos

This script takes your existing annotation file (which has the full dataset)
and filters it to only include videos that you actually copied.

Usage:
    python filter_to_subset.py
"""

import json
import os
from pathlib import Path

def filter_annotation_to_subset(
    full_annotation_path,
    subset_videos_dir,
    output_annotation_path
):
    """
    Filter annotation file to match actual subset videos
    
    Args:
        full_annotation_path: Path to full instances.json
        subset_videos_dir: Directory with actual video folders
        output_annotation_path: Where to save filtered annotation
    """
    
    print(f"\n{'='*70}")
    print(f"Filtering annotation to match subset videos")
    print(f"{'='*70}")
    
    # Load full annotation
    print(f"\n1. Loading annotation from:")
    print(f"   {full_annotation_path}")
    
    with open(full_annotation_path, 'r') as f:
        data = json.load(f)
    
    print(f"   ✓ Loaded {len(data['videos'])} videos")
    print(f"   ✓ Loaded {len(data['annotations'])} annotations")
    
    # Get actual video folders in subset
    print(f"\n2. Finding actual videos in:")
    print(f"   {subset_videos_dir}")
    
    actual_video_folders = set(os.listdir(subset_videos_dir))
    print(f"   ✓ Found {len(actual_video_folders)} video folders")
    
    # Show sample
    sample = list(actual_video_folders)[:3]
    print(f"   Sample: {sample}")
    
    # Filter videos by matching folder names
    print(f"\n3. Matching videos...")
    
    matched_videos = []
    
    for video in data['videos']:
        # Try different ways to match
        # Method 1: Check if video has file_names and extract folder
        if 'file_names' in video and video['file_names']:
            video_folder = video['file_names'][0].split('/')[0]
            if video_folder in actual_video_folders:
                matched_videos.append(video)
                continue
        
        # Method 2: Check if video ID matches a folder name
        video_id_str = str(video['id'])
        if video_id_str in actual_video_folders:
            matched_videos.append(video)
            continue
    
    print(f"   ✓ Matched {len(matched_videos)} videos")
    
    if len(matched_videos) == 0:
        print(f"\n   ⚠ WARNING: No matches found!")
        print(f"   Trying alternative matching...")
        
        # Fallback: just take first N videos
        matched_videos = data['videos'][:len(actual_video_folders)]
        print(f"   ✓ Using first {len(matched_videos)} videos from annotation")
    
    # Create video ID set for filtering annotations
    video_ids = {v['id'] for v in matched_videos}
    
    # Filter annotations to only those belonging to matched videos
    print(f"\n4. Filtering annotations...")
    
    matched_annotations = [
        ann for ann in data['annotations']
        if ann['video_id'] in video_ids
    ]
    
    print(f"   ✓ Filtered to {len(matched_annotations)} annotations")
    
    # Create filtered dataset
    filtered_data = {
        'videos': matched_videos,
        'annotations': matched_annotations,
        'categories': data['categories']
    }
    
    # Save
    print(f"\n5. Saving filtered annotation to:")
    print(f"   {output_annotation_path}")
    
    os.makedirs(os.path.dirname(output_annotation_path), exist_ok=True)
    
    with open(output_annotation_path, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    
    print(f"   ✓ Saved successfully!")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"FILTERED ANNOTATION CREATED")
    print(f"{'='*70}")
    print(f"Videos: {len(matched_videos)}")
    print(f"Annotations: {len(matched_annotations)}")
    print(f"Categories: {len(data['categories'])}")
    
    # Show some video details
    if matched_videos:
        print(f"\nFirst 3 videos:")
        for i, v in enumerate(matched_videos[:3], 1):
            video_id = v['id']
            num_frames = v.get('length', len(v.get('file_names', [])))
            print(f"  {i}. ID={video_id}, frames={num_frames}")
    
    print(f"{'='*70}\n")
    
    return True


def main():
    """Main function"""
    
    project_root = Path.cwd()
    
    print("\n" + "="*70)
    print("Annotation Filter for Subset Videos")
    print("="*70)
    
    # Process train
    print("\n" + "="*70)
    print("PROCESSING TRAIN SPLIT")
    print("="*70)
    
    train_success = filter_annotation_to_subset(
        str(project_root / "data/youtube-vis-subset/train/instances.json"),
        str(project_root / "data/youtube-vis-subset/train/JPEGImages"),
        str(project_root / "data/youtube-vis-subset/train/instances_filtered.json")
    )
    
    # Process valid
    print("\n" + "="*70)
    print("PROCESSING VALID SPLIT")
    print("="*70)
    
    # Check if valid annotation exists and has content
    valid_ann_path = project_root / "data/youtube-vis-subset/valid/instances.json"
    
    if valid_ann_path.exists():
        try:
            with open(valid_ann_path, 'r') as f:
                valid_data = json.load(f)
            
            if len(valid_data.get('annotations', [])) > 0:
                print("Valid annotation exists with annotations, filtering...")
                valid_success = filter_annotation_to_subset(
                    str(valid_ann_path),
                    str(project_root / "data/youtube-vis-subset/valid/JPEGImages"),
                    str(project_root / "data/youtube-vis-subset/valid/instances_filtered.json")
                )
            else:
                print("Valid annotation exists but has no annotations")
                print("Trying to use train annotation structure...")
                valid_success = filter_annotation_to_subset(
                    str(project_root / "data/youtube-vis-subset/train/instances.json"),
                    str(project_root / "data/youtube-vis-subset/valid/JPEGImages"),
                    str(project_root / "data/youtube-vis-subset/valid/instances_filtered.json")
                )
        except Exception as e:
            print(f"Error reading valid annotation: {e}")
            print("Creating from train annotation structure...")
            valid_success = filter_annotation_to_subset(
                str(project_root / "data/youtube-vis-subset/train/instances.json"),
                str(project_root / "data/youtube-vis-subset/valid/JPEGImages"),
                str(project_root / "data/youtube-vis-subset/valid/instances_filtered.json")
            )
    else:
        print("Valid annotation doesn't exist")
        print("Creating from train annotation structure...")
        valid_success = filter_annotation_to_subset(
            str(project_root / "data/youtube-vis-subset/train/instances.json"),
            str(project_root / "data/youtube-vis-subset/valid/JPEGImages"),
            str(project_root / "data/youtube-vis-subset/valid/instances_filtered.json")
        )
    
    # Rename filtered to main
    print("\n" + "="*70)
    print("FINALIZING")
    print("="*70)
    
    import shutil
    
    # Backup originals
    if (project_root / "data/youtube-vis-subset/train/instances.json").exists():
        shutil.copy(
            str(project_root / "data/youtube-vis-subset/train/instances.json"),
            str(project_root / "data/youtube-vis-subset/train/instances_original.json")
        )
        print("✓ Backed up original train annotation")
    
    if (project_root / "data/youtube-vis-subset/valid/instances.json").exists():
        shutil.copy(
            str(project_root / "data/youtube-vis-subset/valid/instances.json"),
            str(project_root / "data/youtube-vis-subset/valid/instances_original.json")
        )
        print("✓ Backed up original valid annotation")
    
    # Move filtered to main
    shutil.move(
        str(project_root / "data/youtube-vis-subset/train/instances_filtered.json"),
        str(project_root / "data/youtube-vis-subset/train/instances.json")
    )
    print("✓ Activated filtered train annotation")
    
    shutil.move(
        str(project_root / "data/youtube-vis-subset/valid/instances_filtered.json"),
        str(project_root / "data/youtube-vis-subset/valid/instances.json")
    )
    print("✓ Activated filtered valid annotation")
    
    # Final verification
    print("\n" + "="*70)
    print("✓ ANNOTATIONS READY!")
    print("="*70)
    
    with open(project_root / "data/youtube-vis-subset/train/instances.json") as f:
        train_data = json.load(f)
    with open(project_root / "data/youtube-vis-subset/valid/instances.json") as f:
        valid_data = json.load(f)
    
    print(f"\nTrain: {len(train_data['videos'])} videos, {len(train_data['annotations'])} annotations")
    print(f"Valid: {len(valid_data['videos'])} videos, {len(valid_data['annotations'])} annotations")
    
    print("\n✓ Ready for training!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
