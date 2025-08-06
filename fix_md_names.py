#!/usr/bin/env python3

"""
Fix MD file naming for TBSS compatibility
TBSS expects files to be named like: subject_MD.nii.gz (without the group prefix)
"""

import os
from pathlib import Path
import shutil

def fix_md_file_names():
    """
    Rename MD files to be compatible with TBSS
    """
    md_dir = Path("/home/dev0v/Videos/LATAM_DATA_MRI/analysis_output/tbss_analysis/MD")
    
    if not md_dir.exists():
        print(f"ERROR: MD directory not found: {md_dir}")
        return
    
    print("=== FIXING MD FILE NAMES FOR TBSS ===")
    
    # Get all MD files
    md_files = list(md_dir.glob("*.nii.gz"))
    print(f"Found {len(md_files)} MD files")
    
    renamed_count = 0
    
    for md_file in md_files:
        original_name = md_file.name
        
        # Remove group prefix and keep subject ID
        # AD_sub-COB101_MD.nii.gz -> sub-COB101_MD.nii.gz
        # PD_sub-COA00101_MD.nii.gz -> sub-COA00101_MD.nii.gz
        
        if original_name.startswith('AD_') or original_name.startswith('PD_'):
            # Remove the group prefix
            new_name = original_name[3:]  # Remove 'AD_' or 'PD_'
            new_path = md_dir / new_name
            
            if new_path.exists():
                print(f"  SKIP: {new_name} already exists")
                continue
            
            try:
                # Rename the file
                md_file.rename(new_path)
                print(f"  RENAMED: {original_name} -> {new_name}")
                renamed_count += 1
                
            except Exception as e:
                print(f"  ERROR renaming {original_name}: {e}")
        else:
            print(f"  KEEP: {original_name} (already in correct format)")
    
    print(f"\nRENAMED {renamed_count} files")
    
    # List final files
    final_files = list(md_dir.glob("*.nii.gz"))
    print(f"\nFinal MD files ({len(final_files)} total):")
    for i, f in enumerate(sorted(final_files)[:10]):
        print(f"  {i+1}. {f.name}")
    if len(final_files) > 10:
        print(f"  ... and {len(final_files)-10} more files")

    # Check group distribution
    ad_count = sum(1 for f in final_files if 'COB' in f.name)
    pd_count = sum(1 for f in final_files if 'COA' in f.name or 'CLB' in f.name)
    print(f"\nGroup distribution:")
    print(f"  AD (COB): {ad_count} files")
    print(f"  PD (COA/CLB): {pd_count} files")

if __name__ == "__main__":
    fix_md_file_names()
