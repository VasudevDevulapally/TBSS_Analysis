"""
LATAM DWI Analysis Pipeline for AD vs PD Comparison

Required software and Python packages:
    - FSL (https://fsl.fmrib.ox.ac.uk/fsl/fslwiki)
    - Python packages: numpy, pandas, nibabel, scipy, matplotlib, seaborn, joblib

Dataset structure expected:
/home/dev0v/Videos/LATAM_DATA_MRI/
├── AD/           # Alzheimer's Disease patients
│   ├── *.nii.gz (DWI data)
│   ├── *.bval
│   └── *.bvec
│   └── ...
└── PD/           # Parkinson's Disease patients
    ├── *.nii.gz (DWI data)
    ├── *.bval
    └── *.bvec
    └── ...
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import subprocess
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import glob
from joblib import Parallel, delayed
import multiprocessing
import time

class LATAM_DWI_Pipeline:
    def __init__(self, base_dir="/home/dev0v/Videos/LATAM_DATA_MRI", n_jobs=-1):
        """
        Initialize the LATAM DWI analysis pipeline for AD vs PD comparison
        
        Args:
            base_dir: Base directory containing AD and PD subdirectories
            n_jobs: Number of parallel jobs (-1 for all available cores, or specify number)
        """
        self.base_dir = Path(base_dir)
        self.group_dirs = {
            'AD': self.base_dir / "AD",
            'PD': self.base_dir / "PD"
        }
        self.n_jobs = n_jobs if n_jobs != -1 else multiprocessing.cpu_count()
        print(f"Using {self.n_jobs} parallel processes")
        
        # Set up parallel processing environment
        self._setup_parallel_environment()
        
        self.subjects_info = self._discover_latam_subjects()
        self.output_dir = self.base_dir / "analysis_output"
        self.output_dir.mkdir(exist_ok=True)
        
        # ROI names for the white matter tracts
        self.roi_names = [
            'superior_longitudinal_fasciculus',
            'uncinate_fasciculus', 
            'centrum_semiovale',
            'arcuate_fasciculus',
            'corpus_callosum_genu',
            'corpus_callosum_splenium'  # Added relevant ROIs for neurodegenerative diseases
        ]
        
    def _setup_parallel_environment(self):
        """
        Set up optimal parallel processing environment
        """
        print("Setting up parallel processing environment...")
        
        # Set OpenMP threads for FSL operations
        os.environ['OMP_NUM_THREADS'] = str(max(1, self.n_jobs // 2))
        print(f"  OMP_NUM_THREADS set to: {os.environ['OMP_NUM_THREADS']}")
        
        # Disable FSL's own parallel job submission to avoid conflicts
        os.environ['FSLPARALLEL'] = '0'
        
        # Set MKL threads (for numpy operations)
        os.environ['MKL_NUM_THREADS'] = str(max(1, self.n_jobs // 4))
        
        # Set output type for FSL
        os.environ['FSLOUTPUTTYPE'] = 'NIFTI_GZ'
        
        print(f"  Total CPU cores available: {multiprocessing.cpu_count()}")
        print(f"  Using {self.n_jobs} processes for subject-level parallelization")
        print(f"  Using {os.environ['OMP_NUM_THREADS']} threads per FSL operation")

    def run_fsl_command(self, command, use_omp=True):
        """Execute FSL command with OpenMP optimization"""
        env = os.environ.copy()
        if use_omp:
            # Threads per FSL command (already set in environment)
            env['OMP_NUM_THREADS'] = str(max(1, self.n_jobs // 4))
        
        try:
            result = subprocess.run(command, shell=True, check=True, 
                                  capture_output=True, text=True, env=env)
            return result
        except subprocess.CalledProcessError as e:
            print(f"Error running command: {command}")
            print(f"Error: {e.stderr}")
            raise

    def _discover_latam_subjects(self):
        """
        Discover all subjects in the LATAM AD and PD directories
        Files are directly in AD/ and PD/ directories with format:
        sub-XXXXX_dwi.nii.gz, sub-COB131_dwi.bval, sub-COB136_dwi.bvec
        BUT the naming might not be perfectly matched - need to find matching sets
        """
        subjects_info = {}
        
        for group_name, group_dir in self.group_dirs.items():
            if not group_dir.exists():
                print(f"Warning: Directory {group_dir} does not exist")
                continue
                
            print(f"\nAnalyzing {group_name} directory: {group_dir}")
            
            # Find all DWI files of each type
            dwi_files = list(group_dir.glob("*_dwi.nii.gz"))
            bval_files = list(group_dir.glob("*_dwi.bval"))
            bvec_files = list(group_dir.glob("*_dwi.bvec"))
            
            print(f"  Found {len(dwi_files)} .nii.gz files")
            print(f"  Found {len(bval_files)} .bval files")
            print(f"  Found {len(bvec_files)} .bvec files")
            
            # Extract subject IDs from each file type
            dwi_subjects = set()
            bval_subjects = set()
            bvec_subjects = set();
            
            for dwi_file in dwi_files:
                # Extract subject ID: sub-COB131_dwi.nii.gz -> sub-COB131
                subject_base = dwi_file.name.replace('_dwi.nii.gz', '')
                dwi_subjects.add(subject_base)
            
            for bval_file in bval_files:
                # Extract subject ID: sub-COB135_dwi.bval -> sub-COB135
                subject_base = bval_file.name.replace('_dwi.bval', '')
                bval_subjects.add(subject_base)
            
            for bvec_file in bvec_files:
                # Extract subject ID: sub-COB136_dwi.bvec -> sub-COB136
                subject_base = bvec_file.name.replace('_dwi.bvec', '')
                bvec_subjects.add(subject_base)
            
            print(f"  Unique DWI subjects: {len(dwi_subjects)}")
            print(f"  Unique BVAL subjects: {len(bval_subjects)}")
            print(f"  Unique BVEC subjects: {len(bvec_subjects)}")
            
            # Find subjects that have all three file types
            complete_subjects = dwi_subjects.intersection(bval_subjects).intersection(bvec_subjects)
            print(f"  Complete subjects (all 3 files): {len(complete_subjects)}")
            
            if len(complete_subjects) > 0:
                print(f"  Examples of complete subjects: {sorted(list(complete_subjects))[:5]}")
            
            # Show what's missing for incomplete subjects
            incomplete_subjects = dwi_subjects.union(bval_subjects).union(bvec_subjects) - complete_subjects
            if len(incomplete_subjects) > 0:
                print(f"  Incomplete subjects: {len(incomplete_subjects)}")
                for subj in sorted(list(incomplete_subjects))[:5]:  # Show first 5
                    missing = []
                    if subj not in dwi_subjects:
                        missing.append("nii.gz")
                    if subj not in bval_subjects:
                        missing.append("bval")
                    if subj not in bvec_subjects:
                        missing.append("bvec")
                    print(f"    {subj}: missing {', '.join(missing)}")
            
            # Add complete subjects to subjects_info
            for subject_base in complete_subjects:
                subject_id = f"{group_name}_{subject_base}"  # Prefix with group
                
                # Construct file paths
                dwi_file = group_dir / f"{subject_base}_dwi.nii.gz"
                bval_file = group_dir / f"{subject_base}_dwi.bval"
                bvec_file = group_dir / f"{subject_base}_dwi.bvec"
                
                # Verify files actually exist (double check)
                if dwi_file.exists() and bval_file.exists() and bvec_file.exists():
                    subjects_info[subject_id] = {
                        'group': group_name,
                        'path': group_dir,
                        'original_id': subject_base,
                        'dwi_file': dwi_file,
                        'bval_file': bval_file,
                        'bvec_file': bvec_file
                    }
                    print(f"  Added subject {subject_id} ({subject_base})")
                else:
                    print(f"  Warning: Files don't exist for {subject_base}")
        
        if not subjects_info:
            print("\nERROR DIAGNOSIS:")
            print("No subjects with complete DWI data found.")
            print("\nLet's check the actual file naming patterns:")
            
            for group_name, group_dir in self.group_dirs.items():
                if group_dir.exists():
                    print(f"\n{group_name} directory contents:")
                    all_files = sorted([f.name for f in group_dir.glob("*") if f.is_file()])
                    
                    print("  All files (first 10):")
                    for f in all_files[:10]:
                        print(f"    {f}")
                    
                    print("  File patterns found:")
                    nii_pattern = [f for f in all_files if f.endswith('.nii.gz')]
                    bval_pattern = [f for f in all_files if f.endswith('.bval')]
                    bvec_pattern = [f for f in all_files if f.endswith('.bvec')]
                    
                    print(f"    .nii.gz files: {len(nii_pattern)} (examples: {nii_pattern[:3]})")
                    print(f"    .bval files: {len(bval_pattern)} (examples: {bval_pattern[:3]})")
                    print(f"    .bvec files: {len(bvec_pattern)} (examples: {bvec_pattern[:3]})")
                    
                    # Check if there might be other naming patterns
                    other_patterns = [f for f in all_files if not any(f.endswith(ext) for ext in ['.nii.gz', '.bval', '.bvec'])]
                    if other_patterns:
                        print(f"    Other files: {len(other_patterns)} (examples: {other_patterns[:5]})")
            
            raise ValueError("No subjects with complete DWI data found in the specified directories")
        
        print(f"\nDiscovered {len(subjects_info)} subjects total:")
        for group in ['AD', 'PD']:
            count = sum(1 for info in subjects_info.values() if info['group'] == group)
            print(f"  {group}: {count} subjects")
        
        return subjects_info

    def find_latam_dwi_files(self, subject_id):
        """
        Find and organize DWI files for a LATAM subject
        Files are stored directly in group directories
        """
        subject_info = self.subjects_info[subject_id]
        
        print(f"  - Processing LATAM subject: {subject_info['original_id']} from {subject_info['group']}")
        
        # Files are already identified during discovery
        dwi_file = subject_info['dwi_file']
        bval_file = subject_info['bval_file']
        bvec_file = subject_info['bvec_file']
        
        print(f"    DWI: {dwi_file.name}")
        print(f"    BVAL: {bval_file.name}")
        print(f"    BVEC: {bvec_file.name}")
        
        # Verify files exist
        if not all([dwi_file.exists(), bval_file.exists(), bvec_file.exists()]):
            raise ValueError(f"Missing files for {subject_id}")
        
        return {
            'dwi': dwi_file,
            'bval': bval_file,
            'bvec': bvec_file
        }
    
    def preprocess_latam_subject(self, subject_id):
        """
        Preprocess DWI data for a single LATAM subject
        Simplified preprocessing since we don't have reverse phase encoding
        """
        print(f"Preprocessing LATAM subject: {subject_id}")
        
        output_subj_dir = self.output_dir / subject_id
        output_subj_dir.mkdir(exist_ok=True)
        
        # Find DWI files
        files_dict = self.find_latam_dwi_files(subject_id)
        
        dwi_file = files_dict['dwi']
        bval_file = files_dict['bval']
        bvec_file = files_dict['bvec']
        
        # Copy files to output directory for processing
        proc_dwi = output_subj_dir / f"{subject_id}_dwi.nii.gz"
        proc_bval = output_subj_dir / f"{subject_id}_dwi.bval"
        proc_bvec = output_subj_dir / f"{subject_id}_dwi.bvec"
        
        print(f"  - Copying files to processing directory")
        self.run_fsl_command(f"cp {dwi_file} {proc_dwi}")
        self.run_fsl_command(f"cp {bval_file} {proc_bval}")
        self.run_fsl_command(f"cp {bvec_file} {proc_bvec}")
        
        # Check data dimensions and validate consistency
        print(f"  - Validating data consistency for {subject_id}")
        img = nib.load(proc_dwi)
        n_vols = img.shape[3] if len(img.shape) > 3 else 1;
        
        # Read and validate bvals/bvecs
        with open(proc_bval, 'r') as f:
            bvals = f.read().strip().split()
        
        with open(proc_bvec, 'r') as f:
            bvecs_lines = f.readlines()
            bvecs = [line.strip().split() for line in bvecs_lines]
        
        n_bvals = len(bvals)
        n_bvecs = len(bvecs[0]) if bvecs else 0
        
        print(f"    DWI volumes: {n_vols}")
        print(f"    BVAL entries: {n_bvals}")
        print(f"    BVEC entries: {n_bvecs}")
        
        # Check for consistency
        if n_vols != n_bvals or n_vols != n_bvecs:
            print(f"    WARNING: Dimension mismatch detected!")
            print(f"    Attempting to fix...")
            
            # Use the minimum number to ensure consistency
            min_entries = min(n_vols, n_bvals, n_bvecs)
            print(f"    Using first {min_entries} entries for consistency")
            
            # Truncate DWI data if needed
            if n_vols > min_entries:
                print(f"    Truncating DWI data from {n_vols} to {min_entries} volumes")
                truncated_dwi = output_subj_dir / f"{subject_id}_dwi_truncated.nii.gz"
                self.run_fsl_command(f"fslroi {proc_dwi} {truncated_dwi} 0 {min_entries}")
                proc_dwi = truncated_dwi
            
            # Truncate bvals if needed
            if n_bvals > min_entries:
                print(f"    Truncating bvals from {n_bvals} to {min_entries} entries")
                truncated_bvals = bvals[:min_entries]
                with open(proc_bval, 'w') as f:
                    f.write(' '.join(truncated_bvals))
            
            # Truncate bvecs if needed
            if n_bvecs > min_entries:
                print(f"    Truncating bvecs from {n_bvecs} to {min_entries} entries")
                truncated_bvecs = []
                for i in range(3):  # x, y, z components
                    if i < len(bvecs):
                        truncated_bvecs.append(' '.join(bvecs[i][:min_entries]))
                    else:
                        truncated_bvecs.append(' '.join(['0'] * min_entries))
                
                with open(proc_bvec, 'w') as f:
                    for line in truncated_bvecs:
                        f.write(line + '\n')
        
        # Extract b0 volume for brain extraction
        print(f"  - Extracting b0 volume for {subject_id}")
        
        # Re-read bvals after potential truncation
        with open(proc_bval, 'r') as f:
            bvals = np.array([float(x) for x in f.read().strip().split()])
        
        b0_indices = np.where(bvals < 50)[0]
        if len(b0_indices) == 0:
            b0_indices = [0]  # Use first volume if no clear b0
            print(f"    Warning: No clear b0 volumes found, using first volume")
        
        b0_vol = output_subj_dir / f"{subject_id}_b0.nii.gz"
        self.run_fsl_command(f"fslroi {proc_dwi} {b0_vol} {b0_indices[0]} 1")
        
        # Brain extraction
        print(f"  - Brain extraction for {subject_id}")
        bet_output = output_subj_dir / f"{subject_id}_b0_brain"
        self.run_fsl_command(f"bet {b0_vol} {bet_output} -f 0.3 -m")
        
        # Check if brain extraction was successful
        mask_file = f"{bet_output}_mask.nii.gz"
        if Path(mask_file).exists():
            result = self.run_fsl_command(f"fslstats {mask_file} -V")
            mask_volume = result.stdout.strip().split()[0]
            print(f"    Brain mask created with {mask_volume} voxels")
        else:
            print(f"    ERROR: Brain mask not created for {subject_id}")
            raise FileNotFoundError(f"Brain extraction failed for {subject_id}")
        
        # Simple eddy current correction
        print(f"  - Eddy current correction for {subject_id}")
        
        # Re-check dimensions after potential truncation
        final_img = nib.load(proc_dwi)
        final_n_vols = final_img.shape[3] if len(final_img.shape) > 3 else 1
        
        eddy_output = output_subj_dir / f"{subject_id}_dwi_eddy"
        
        try:
            # Try simple eddy_correct
            print(f"    Using eddy_correct for {subject_id}")
            eddy_cmd = f"eddy_correct {proc_dwi} {eddy_output} 0"
            self.run_fsl_command(eddy_cmd)
            print(f"    Eddy correction completed")
            
            # Check if eddy_correct changed the number of volumes
            corrected_img = nib.load(f"{eddy_output}.nii.gz")
            corrected_n_vols = corrected_img.shape[3] if len(corrected_img.shape) > 3 else 1
            
            if corrected_n_vols != final_n_vols:
                print(f"    WARNING: Eddy correction changed volume count from {final_n_vols} to {corrected_n_vols}")
                # Adjust bval/bvec files to match
                if corrected_n_vols < final_n_vols:
                    print(f"    Adjusting bval/bvec files to match corrected data")
                    # Truncate bvals
                    with open(proc_bval, 'r') as f:
                        bvals = f.read().strip().split()
                    with open(proc_bval, 'w') as f:
                        f.write(' '.join(bvals[:corrected_n_vols]))
                    
                    # Truncate bvecs
                    with open(proc_bvec, 'r') as f:
                        bvecs_lines = f.readlines()
                    with open(proc_bvec, 'w') as f:
                        for line in bvecs_lines:
                            components = line.strip().split()
                            f.write(' '.join(components[:corrected_n_vols]) + '\n')
            
            # Create rotated bvecs file (eddy_correct doesn't do this automatically)
            corrected_bvecs = f"{eddy_output}.eddy_rotated_bvecs"
            self.run_fsl_command(f"cp {proc_bvec} {corrected_bvecs}")
            
        except Exception as e:
            print(f"    Eddy correction failed: {e}")
            print(f"    Using original data without correction")
            # Just copy the original file
            self.run_fsl_command(f"cp {proc_dwi} {eddy_output}.nii.gz")
            corrected_bvecs = proc_bvec
        
        # Final validation before DTI fitting
        print(f"  - Final validation before DTI fitting")
        
        # Check final file dimensions
        final_dwi = f"{eddy_output}.nii.gz" if Path(f"{eddy_output}.nii.gz").exists() else proc_dwi
        final_img = nib.load(final_dwi)
        final_vols = final_img.shape[3] if len(final_img.shape) > 3 else 1
        
        # Check final bvals/bvecs
        with open(proc_bval, 'r') as f:
            final_bvals = f.read().strip().split()
        
        with open(corrected_bvecs, 'r') as f:
            final_bvecs_lines = f.readlines()
            final_bvecs_entries = len(final_bvecs_lines[0].strip().split()) if final_bvecs_lines else 0
        
        print(f"    Final DWI volumes: {final_vols}")
        print(f"    Final BVAL entries: {len(final_bvals)}")
        print(f"    Final BVEC entries: {final_bvecs_entries}")
        
        if final_vols != len(final_bvals) or final_vols != final_bvecs_entries:
            print(f"    ERROR: Still have dimension mismatch after correction!")
            print(f"    This subject may need manual inspection: {subject_id}")
            raise ValueError(f"Cannot resolve dimension mismatch for {subject_id}")
        
        # Fit diffusion tensor model
        print(f"  - Fitting DTI model for {subject_id}")
        dti_output = output_subj_dir / f"{subject_id}_dti"
        
        dtifit_cmd = f"""dtifit --data={final_dwi} \
                               --mask={bet_output}_mask \
                               --bvecs={corrected_bvecs} \
                               --bvals={proc_bval} \
                               --out={dti_output}"""
        
        try:
            self.run_fsl_command(dtifit_cmd)
            print(f"  - DTI fitting completed for {subject_id}")
        except Exception as e:
            print(f"  - DTI fitting failed for {subject_id}: {e}")
            
            # Additional debugging
            print(f"    Debugging DTI fitting failure:")
            print(f"    DWI file: {final_dwi}")
            print(f"    Mask file: {bet_output}_mask.nii.gz")
            print(f"    BVEC file: {corrected_bvecs}")
            print(f"    BVAL file: {proc_bval}")
            
            # Check if all files exist
            for check_file in [final_dwi, f"{bet_output}_mask.nii.gz", corrected_bvecs, proc_bval]:
                if Path(check_file).exists():
                    print(f"      {Path(check_file).name}: EXISTS")
                else:
                    print(f"      {Path(check_file).name}: MISSING")
            
            raise
        
        print(f"  - Preprocessing completed for {subject_id}")
        return output_subj_dir
    
    def register_to_standard_space(self, subject_id):
        """
        Register FA maps to MNI standard space
        """
        print(f"Registering {subject_id} to standard space")
        
        subj_dir = self.output_dir / subject_id
        fa_file = subj_dir / f"{subject_id}_dti_FA.nii.gz"
        
        # Registration to MNI152 space
        reg_dir = subj_dir / "registration"
        reg_dir.mkdir(exist_ok=True)
        
        # Linear registration
        flirt_cmd = f"""flirt -in {fa_file} \
                             -ref $FSLDIR/data/standard/FMRIB58_FA_1mm \
                             -out {reg_dir}/{subject_id}_FA_std \
                             -omat {reg_dir}/{subject_id}_FA_to_std.mat"""
        self.run_fsl_command(flirt_cmd)
        
        # Apply transformation to MD map
        md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
        flirt_cmd = f"""flirt -in {md_file} \
                             -ref $FSLDIR/data/standard/FMRIB58_FA_1mm \
                             -applyxfm -init {reg_dir}/{subject_id}_FA_to_std.mat \
                             -out {reg_dir}/{subject_id}_MD_std"""
        self.run_fsl_command(flirt_cmd)
        
        return reg_dir
    
    def create_roi_masks(self):
        """
        Create ROI masks for white matter tracts using FSL atlases
        """
        roi_dir = self.output_dir / "roi_masks"
        roi_dir.mkdir(exist_ok=True)
        
        # Use JHU white matter atlas
        jhu_atlas = "$FSLDIR/data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz"
        
        # ROI label mappings for neurodegenerative diseases
        roi_labels = {
            'superior_longitudinal_fasciculus': [13, 14],  # Left and right SLF
            'uncinate_fasciculus': [15, 16],               # Left and right UF
            'centrum_semiovale': [1, 2],                   # Bilateral centrum semiovale
            'arcuate_fasciculus': [19, 20],                # Left and right AF
            'corpus_callosum_genu': [3],                   # CC genu
            'corpus_callosum_splenium': [5]                # CC splenium
        }
        
        for roi_name, labels in roi_labels.items():
            roi_mask = roi_dir / f"{roi_name}_mask.nii.gz"
            
            # Create binary mask for this ROI
            mask_cmd = f"fslmaths {jhu_atlas} -thr {labels[0]} -uthr {labels[0]} {roi_mask}"
            self.run_fsl_command(mask_cmd)
            
            # Add additional labels if present
            for label in labels[1:]:
                temp_mask = roi_dir / f"temp_{label}.nii.gz"
                self.run_fsl_command(f"fslmaths {jhu_atlas} -thr {label} -uthr {label} {temp_mask}")
                self.run_fsl_command(f"fslmaths {roi_mask} -add {temp_mask} {roi_mask}")
                os.remove(temp_mask)
            
            # Binarize final mask
            self.run_fsl_command(f"fslmaths {roi_mask} -bin {roi_mask}")
        
        return roi_dir
    
    def extract_roi_values(self, subject_id, roi_dir):
        """
        Extract FA and MD values from ROIs for a subject
        """
        subj_reg_dir = self.output_dir / subject_id / "registration"
        fa_std = subj_reg_dir / f"{subject_id}_FA_std.nii.gz"
        md_std = subj_reg_dir / f"{subject_id}_MD_std.nii.gz"
        
        subject_info = self.subjects_info[subject_id]
        roi_values = {
            'subject_id': subject_id,
            'group': subject_info['group'],
            'original_id': subject_info['original_id']
        }
        
        for roi_name in self.roi_names:
            roi_mask = roi_dir / f"{roi_name}_mask.nii.gz"
            
            # Extract FA values
            fa_result = self.run_fsl_command(f"fslstats {fa_std} -k {roi_mask} -M")
            fa_mean = float(fa_result.stdout.strip())
            roi_values[f"{roi_name}_FA"] = fa_mean
            
            # Extract MD values
            md_result = self.run_fsl_command(f"fslstats {md_std} -k {roi_mask} -M")
            md_mean = float(md_result.stdout.strip())
            roi_values[f"{roi_name}_MD"] = md_mean
        
        return roi_values
    
    def preprocess_subjects_parallel(self, subject_ids):
        """
        Preprocess multiple subjects in parallel
        """
        print(f"Preprocessing {len(subject_ids)} subjects in parallel using {self.n_jobs} processes")
        
        # Use joblib for parallel processing
        def preprocess_wrapper(subject_id):
            try:
                return self.preprocess_latam_subject(subject_id)
            except Exception as e:
                print(f"Error preprocessing {subject_id}: {e}")
                return None
        
        # Run preprocessing in parallel
        results = Parallel(n_jobs=self.n_jobs, verbose=1)(
            delayed(preprocess_wrapper)(subject_id) for subject_id in subject_ids
        )
        
        successful = [r for r in results if r is not None]
        print(f"Successfully preprocessed {len(successful)} out of {len(subject_ids)} subjects")
        return successful

    def register_subjects_parallel(self, subject_ids):
        """
        Register multiple subjects to standard space in parallel
        """
        print(f"Registering {len(subject_ids)} subjects in parallel")
        
        def register_wrapper(subject_id):
            try:
                return self.register_to_standard_space(subject_id)
            except Exception as e:
                print(f"Error registering {subject_id}: {e}")
                return None
        
        results = Parallel(n_jobs=self.n_jobs, verbose=1)(
            delayed(register_wrapper)(subject_id) for subject_id in subject_ids
        )
        
        successful = [r for r in results if r is not None]
        print(f"Successfully registered {len(successful)} subjects")
        return successful

    def extract_roi_values_parallel(self, subject_ids, roi_dir):
        """
        Extract ROI values for multiple subjects in parallel
        """
        print(f"Extracting ROI values for {len(subject_ids)} subjects in parallel")
        
        def extract_wrapper(subject_id):
            try:
                return self.extract_roi_values(subject_id, roi_dir)
            except Exception as e:
                print(f"Error extracting ROI values for {subject_id}: {e}")
                return None
        
        results = Parallel(n_jobs=self.n_jobs, verbose=1)(
            delayed(extract_wrapper)(subject_id) for subject_id in subject_ids
        )
        
        successful = [r for r in results if r is not None]
        print(f"Successfully extracted ROI values for {len(successful)} subjects")
        return successful

    def run_full_latam_pipeline_parallel(self):
        """
        Run the complete LATAM analysis pipeline with parallel processing
        """
        print("Starting LATAM DWI Analysis Pipeline: AD vs PD (PARALLEL VERSION)")
        
        subject_ids = list(self.subjects_info.keys())
        
        # Step 1: Parallel preprocessing
        print("\n=== LATAM PARALLEL PREPROCESSING PHASE ===")
        self.preprocess_subjects_parallel(subject_ids)
        
        # Step 2: Parallel registration
        print("\n=== LATAM PARALLEL REGISTRATION PHASE ===")
        self.register_subjects_parallel(subject_ids)
        
        # Step 3: Create ROI masks (single-threaded, but fast)
        print("\n=== CREATING LATAM ROI MASKS ===")
        roi_dir = self.create_roi_masks()
        
        # Step 4: Parallel ROI extraction
        print("\n=== PARALLEL ROI VALUE EXTRACTION ===")
        all_data = self.extract_roi_values_parallel(subject_ids, roi_dir)
        
        # Step 5: Create results dataframe
        results_df = pd.DataFrame(all_data)
        results_file = self.output_dir / "latam_roi_results.csv"
        results_df.to_csv(results_file, index=False)
        
        print(f"\n=== LATAM PARALLEL ANALYSIS COMPLETE ===")
        print(f"Results saved to: {results_file}")
        
        return results_df
    
    def run_full_latam_pipeline(self):
        """
        Run the complete LATAM analysis pipeline
        """
        print("Starting LATAM DWI Analysis Pipeline: AD vs PD")
        
        # Step 1: Preprocess all subjects
        print("\n=== LATAM PREPROCESSING PHASE ===")
        for subject_id in self.subjects_info.keys():
            self.preprocess_latam_subject(subject_id)
        
        # Step 2: Register to standard space
        print("\n=== LATAM REGISTRATION PHASE ===")
        for subject_id in self.subjects_info.keys():
            self.register_to_standard_space(subject_id)
        
        # Step 3: Create ROI masks
        print("\n=== CREATING LATAM ROI MASKS ===")
        roi_dir = self.create_roi_masks()
        
        # Step 4: Extract ROI values
        print("\n=== EXTRACTING LATAM ROI VALUES ===")
        all_data = []
        for subject_id in self.subjects_info.keys():
            roi_values = self.extract_roi_values(subject_id, roi_dir)
            all_data.append(roi_values)
        
        # Step 5: Create results dataframe
        results_df = pd.DataFrame(all_data)
        results_file = self.output_dir / "latam_roi_results.csv"
        results_df.to_csv(results_file, index=False)
        
        print(f"\n=== LATAM ANALYSIS COMPLETE ===")
        print(f"Results saved to: {results_file}")
        
        return results_df
    
    def perform_latam_statistical_analysis(self, results_df):
        """
        Perform statistical comparisons between AD and PD groups
        """
        print("\n=== LATAM STATISTICAL ANALYSIS: AD vs PD ===")
        
        # Separate groups
        group_ad = results_df[results_df['group'] == 'AD']
        group_pd = results_df[results_df['group'] == 'PD']
        
        statistical_results = []
        
        # ROI atlas info for reporting
        roi_atlas_info = {
            'superior_longitudinal_fasciculus': {
                'atlas': 'JHU White Matter Tractography Atlas',
                'roi_labels': 'Labels 13-14 (Left and Right Superior Longitudinal Fasciculus)',
                'coordinates': 'MNI152 1mm space'
            },
            'uncinate_fasciculus': {
                'atlas': 'JHU White Matter Tractography Atlas', 
                'roi_labels': 'Labels 15-16 (Left and Right Uncinate Fasciculus)',
                'coordinates': 'MNI152 1mm space'
            },
            'centrum_semiovale': {
                'atlas': 'JHU White Matter Tractography Atlas',
                'roi_labels': 'Labels 1-2 (Bilateral Centrum Semiovale)',
                'coordinates': 'MNI152 1mm space'
            },
            'arcuate_fasciculus': {
                'atlas': 'JHU White Matter Tractography Atlas',
                'roi_labels': 'Labels 19-20 (Left and Right Arcuate Fasciculus)',
                'coordinates': 'MNI152 1mm space'
            },
            'corpus_callosum_genu': {
                'atlas': 'JHU White Matter Tractography Atlas',
                'roi_labels': 'Label 3 (Corpus Callosum Genu)',
                'coordinates': 'MNI152 1mm space'
            },
            'corpus_callosum_splenium': {
                'atlas': 'JHU White Matter Tractography Atlas',
                'roi_labels': 'Label 5 (Corpus Callosum Splenium)',
                'coordinates': 'MNI152 1mm space'
            }
        }
        
        # Analyze each ROI and metric
        for roi_name in self.roi_names:
            for metric in ['FA', 'MD']:
                column_name = f"{roi_name}_{metric}"
                
                # Get values for each group
                values_ad = group_ad[column_name].values
                values_pd = group_pd[column_name].values
                
                # Remove any NaN values
                values_ad = values_ad[~np.isnan(values_ad)]
                values_pd = values_pd[~np.isnan(values_pd)]
                
                if len(values_ad) == 0 or len(values_pd) == 0:
                    print(f"Warning: No valid data for {roi_name} {metric}")
                    continue
                
                # Sample sizes
                n_ad = len(values_ad)
                n_pd = len(values_pd)
                
                # Means and standard deviations
                mean_ad = np.mean(values_ad)
                mean_pd = np.mean(values_pd)
                std_ad = np.std(values_ad, ddof=1)
                std_pd = np.std(values_pd, ddof=1)
                
                # Perform independent samples t-test
                from scipy import stats as scipy_stats
                t_stat, p_value = scipy_stats.ttest_ind(values_ad, values_pd)
                
                # Degrees of freedom
                df = n_ad + n_pd - 2
                
                # Calculate pooled standard error for confidence intervals
                pooled_var = ((n_ad - 1) * std_ad**2 + (n_pd - 1) * std_pd**2) / df
                pooled_se = np.sqrt(pooled_var * (1/n_ad + 1/n_pd))
                
                # 95% Confidence interval for the difference between means
                mean_diff = mean_pd - mean_ad
                t_critical = scipy_stats.t.ppf(0.975, df)
                ci_lower = mean_diff - t_critical * pooled_se
                ci_upper = mean_diff + t_critical * pooled_se
                
                # Individual group 95% confidence intervals
                se_ad = std_ad / np.sqrt(n_ad)
                se_pd = std_pd / np.sqrt(n_pd)
                
                ci_ad_lower = mean_ad - scipy_stats.t.ppf(0.975, n_ad-1) * se_ad
                ci_ad_upper = mean_ad + scipy_stats.t.ppf(0.975, n_ad-1) * se_ad
                
                ci_pd_lower = mean_pd - scipy_stats.t.ppf(0.975, n_pd-1) * se_pd
                ci_pd_upper = mean_pd + scipy_stats.t.ppf(0.975, n_pd-1) * se_pd
                
                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt(pooled_var)
                cohens_d = mean_diff / pooled_std
                
                # Format ROI name for display
                roi_display = roi_name.replace('_', ' ').title()
                
                # Metric units
                metric_unit = "unitless" if metric == "FA" else "mm²/s × 10⁻³"
                
                statistical_results.append({
                    'comparison_groups': 'Alzheimer\'s Disease vs Parkinson\'s Disease',
                    'region_of_interest': f'{roi_display} - {metric}',
                    'atlas_and_roi_info': f"{roi_atlas_info[roi_name]['atlas']} | {roi_atlas_info[roi_name]['roi_labels']} | {roi_atlas_info[roi_name]['coordinates']}",
                    'statistical_test': 'Independent samples t-test (two-tailed)',
                    'sample_size_group1': f'AD: n={n_ad}',
                    'sample_size_group2': f'PD: n={n_pd}',
                    'total_sample_size': n_ad + n_pd,
                    't_value': round(t_stat, 4),
                    'degrees_of_freedom': df,
                    'mean_group1_AD': f'{mean_ad:.4f} ± {std_ad:.4f}',
                    'mean_group2_PD': f'{mean_pd:.4f} ± {std_pd:.4f}',
                    'mean_difference': f'{mean_diff:.4f}',
                    'ci_95_group1': f'[{ci_ad_lower:.4f}, {ci_ad_upper:.4f}]',
                    'ci_95_group2': f'[{ci_pd_lower:.4f}, {ci_pd_upper:.4f}]',
                    'ci_95_difference': f'[{ci_lower:.4f}, {ci_upper:.4f}]',
                    'p_value': f'{p_value:.6f}' if p_value >= 0.001 else '< 0.001',
                    'p_value_numeric': p_value,
                    'effect_size_cohens_d': round(cohens_d, 4),
                    'effect_size_interpretation': self._interpret_effect_size(abs(cohens_d)),
                    'metric_units': metric_unit,
                    'significant_at_05': 'Yes' if p_value < 0.05 else 'No',
                    'significant_at_01': 'Yes' if p_value < 0.01 else 'No',
                    'significant_at_001': 'Yes' if p_value < 0.001 else 'No'
                })
        
        # Create comprehensive dataframe
        stats_df = pd.DataFrame(statistical_results)
        
        # Save detailed statistical results
        detailed_stats_file = self.output_dir / "latam_detailed_statistical_results.csv"
        stats_df.to_csv(detailed_stats_file, index=False)
        
        # Create formatted report table
        report_columns = [
            'comparison_groups',
            'region_of_interest', 
            'atlas_and_roi_info',
            'statistical_test',
            'sample_size_group1',
            'sample_size_group2', 
            't_value',
            'degrees_of_freedom',
            'mean_group1_AD',
            'mean_group2_PD',
            'ci_95_group1',
            'ci_95_group2',
            'ci_95_difference',
            'p_value',
            'effect_size_cohens_d',
            'effect_size_interpretation'
        ]
        
        formatted_report = stats_df[report_columns].copy()
        
        # Rename columns to match requested format
        formatted_report.columns = [
            'Comparison Groups',
            'Region of Interest', 
            'Atlas Used and ROI Name/# or Coordinates',
            'Statistical Test',
            'Sample Size Group 1',
            'Sample Size Group 2',
            't-value',
            'df',
            'Mean of Group 1 (AD) ± SD',
            'Mean of Group 2 (PD) ± SD', 
            '95% CI Group 1',
            '95% CI Group 2',
            '95% CI Difference',
            'p-value',
            'Effect Size (Cohen\'s d)',
            'Effect Size Interpretation'
        ]
        
        # Save formatted report
        formatted_report_file = self.output_dir / "latam_statistical_report_formatted.csv"
        formatted_report.to_csv(formatted_report_file, index=False)
        
        print(f"LATAM detailed statistical results saved to: {detailed_stats_file}")
        print(f"LATAM formatted statistical report saved to: {formatted_report_file}")
        
        # Print summary
        print("\nSUMMARY OF SIGNIFICANT DIFFERENCES (AD vs PD):")
        significant_results = stats_df[stats_df['significant_at_05'] == 'Yes']
        if len(significant_results) > 0:
            for _, row in significant_results.iterrows():
                print(f"{row['region_of_interest']}: t({row['degrees_of_freedom']}) = {row['t_value']}, "
                      f"p = {row['p_value']}, Cohen's d = {row['effect_size_cohens_d']} ({row['effect_size_interpretation']})")
        else:
            print("No significant differences found at α = 0.05")
        
        return stats_df
    
    def _interpret_effect_size(self, cohens_d):
        """Interpret Cohen's d effect size"""
        if cohens_d < 0.2:
            return "Negligible"
        elif cohens_d < 0.5:
            return "Small"
        elif cohens_d < 0.8:
            return "Medium"
        else:
            return "Large"

    def create_latam_visualizations(self, results_df, stats_df):
        """
        Create visualizations for AD vs PD comparison
        """
        print("\n=== CREATING LATAM VISUALIZATIONS ===")
        
        # Set up professional plotting style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_context("paper", font_scale=1.2)
        
        plt.rcParams['font.family'] = ['DejaVu Sans', 'Liberation Sans', 'sans-serif']
        
        # Create figure for all ROIs - 2 rows (FA and MD) x 6 columns (ROIs)
        fig, axes = plt.subplots(2, 6, figsize=(24, 8))
        
        # Define consistent colors for groups
        colors = ["#1f77b4", "#d62728"]  # Blue for AD, Red for PD
        
        # Process all 6 ROIs
        for i, roi_name in enumerate(self.roi_names):
            roi_display_name = roi_name.replace("_", " ").title()
            
            # FA plot (top row)
            ax_fa = axes[0, i]
            fa_column = f"{roi_name}_FA"
            
            # Get data for both groups
            ad_fa = results_df[results_df['group'] == 'AD'][fa_column].values
            pd_fa = results_df[results_df['group'] == 'PD'][fa_column].values
            
            # Create violin plot for FA
            parts = ax_fa.violinplot([ad_fa, pd_fa], positions=[1, 2], widths=0.6, showmeans=True, showmedians=True)
            
            # Color the violin plots
            for j, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[j])
                pc.set_alpha(0.7)
            
            # Overlay individual points
            x_ad = np.random.normal(1, 0.04, size=len(ad_fa))
            x_pd = np.random.normal(2, 0.04, size=len(pd_fa))
            ax_fa.scatter(x_ad, ad_fa, color=colors[0], alpha=0.6, s=20)
            ax_fa.scatter(x_pd, pd_fa, color=colors[1], alpha=0.6, s=20)
            
            ax_fa.set_title(f'{roi_display_name}', fontweight='bold', fontsize=11)
            ax_fa.set_ylabel('Fractional Anisotropy (FA)', fontweight='bold')
            ax_fa.set_xticks([1, 2])
            ax_fa.set_xticklabels(['AD', 'PD'])
            ax_fa.grid(True, alpha=0.3)
            
            # Add significance indicator for FA
            fa_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display_name)) & 
                               (stats_df['region_of_interest'].str.contains('FA'))]
            if not fa_stats.empty and fa_stats.iloc[0]['p_value_numeric'] < 0.05:
                p_val = fa_stats.iloc[0]['p_value_numeric']
                if p_val < 0.001:
                    sig_text = "p < 0.001"
                    sig_marker = "***"
                elif p_val < 0.01:
                    sig_text = f"p < 0.01"
                    sig_marker = "**"
                else:
                    sig_text = f"p = {p_val:.3f}"
                    sig_marker = "*"
                
                # Add significance marker
                ax_fa.text(1.5, ax_fa.get_ylim()[1]*0.95, sig_marker, ha='center', va='center', 
                          fontsize=14, color='red', fontweight='bold')
                
                # Add p-value text
                ax_fa.text(0.02, 0.98, sig_text, transform=ax_fa.transAxes, 
                          va='top', ha='left', fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.8))
            else:
                # Add "ns" for non-significant
                ax_fa.text(1.5, ax_fa.get_ylim()[1]*0.95, "ns", ha='center', va='center', 
                          fontsize=12, color='gray', fontweight='bold')
                p_val = fa_stats.iloc[0]['p_value_numeric'] if not fa_stats.empty else 1.0
                ax_fa.text(0.02, 0.98, f"p = {p_val:.3f}", transform=ax_fa.transAxes, 
                          va='top', ha='left', fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
            
            # MD plot (bottom row)
            ax_md = axes[1, i]
            md_column = f"{roi_name}_MD"
            
            # Get data for both groups
            ad_md = results_df[results_df['group'] == 'AD'][md_column].values
            pd_md = results_df[results_df['group'] == 'PD'][md_column].values
            
            # Create violin plot for MD
            parts = ax_md.violinplot([ad_md, pd_md], positions=[1, 2], widths=0.6, showmeans=True, showmedians=True)
            
            # Color the violin plots
            for j, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[j])
                pc.set_alpha(0.7)
            
            # Overlay individual points
            x_ad = np.random.normal(1, 0.04, size=len(ad_md))
            x_pd = np.random.normal(2, 0.04, size=len(pd_md))
            ax_md.scatter(x_ad, ad_md, color=colors[0], alpha=0.6, s=20)
            ax_md.scatter(x_pd, pd_md, color=colors[1], alpha=0.6, s=20)
            
            ax_md.set_ylabel('Mean Diffusivity (×10⁻³ mm²/s)', fontweight='bold')
            ax_md.set_xticks([1, 2])
            ax_md.set_xticklabels(['AD', 'PD'])
            ax_md.grid(True, alpha=0.3)
            
            # Add significance indicator for MD
            md_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display_name)) & 
                               (stats_df['region_of_interest'].str.contains('MD'))]
            if not md_stats.empty and md_stats.iloc[0]['p_value_numeric'] < 0.05:
                p_val = md_stats.iloc[0]['p_value_numeric']
                if p_val < 0.001:
                    sig_text = "p < 0.001"
                    sig_marker = "***"
                elif p_val < 0.01:
                    sig_text = f"p < 0.01"
                    sig_marker = "**"
                else:
                    sig_text = f"p = {p_val:.3f}"
                    sig_marker = "*"
                
                # Add significance marker
                ax_md.text(1.5, ax_md.get_ylim()[1]*0.95, sig_marker, ha='center', va='center', 
                          fontsize=14, color='red', fontweight='bold')
                
                # Add p-value text
                ax_md.text(0.02, 0.98, sig_text, transform=ax_md.transAxes, 
                          va='top', ha='left', fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.8))
            else:
                # Add "ns" for non-significant
                ax_md.text(1.5, ax_md.get_ylim()[1]*0.95, "ns", ha='center', va='center', 
                          fontsize=12, color='gray', fontweight='bold')
                p_val = md_stats.iloc[0]['p_value_numeric'] if not md_stats.empty else 1.0
                ax_md.text(0.02, 0.98, f"p = {p_val:.3f}", transform=ax_md.transAxes, 
                          va='top', ha='left', fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        # Add legend at the top
        legend_elements = [
            plt.Line2D([0], [0], color=colors[0], linewidth=8, label='Alzheimer\'s Disease'),
            plt.Line2D([0], [0], color=colors[1], linewidth=8, label='Parkinson\'s Disease')
        ]
        fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=14)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.90, hspace=0.3)
        
        # Save plots
        plot_file_png = self.output_dir / "latam_ad_vs_pd_comparison.png"
        plot_file_pdf = self.output_dir / "latam_ad_vs_pd_comparison.pdf"
        
        plt.savefig(plot_file_png, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(plot_file_pdf, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        
        print(f"  LATAM comparison plots saved: {plot_file_png}")

    def generate_plots_from_existing_data(self):
        """
        Generate plots from existing ROI results and statistical analysis
        """
        print("\n=== GENERATING PLOTS FROM EXISTING DATA ===")
        
        # Check for existing results files
        results_file = self.output_dir / "latam_roi_results.csv"
        stats_file = self.output_dir / "latam_detailed_statistical_results.csv"
        
        if not results_file.exists():
            print(f"ERROR: ROI results file not found: {results_file}")
            print("Please run option 1 or 2 first to generate ROI data.")
            return
        
        if not stats_file.exists():
            print(f"ERROR: Statistical results file not found: {stats_file}")
            print("Please run option 5 first to generate statistical analysis.")
            return
        
        # Load the data
        print(f"Loading ROI data from: {results_file}")
        results_df = pd.read_csv(results_file)
        print(f"  Loaded data for {len(results_df)} subjects")
        
        print(f"Loading statistical results from: {stats_file}")
        stats_df = pd.read_csv(stats_file)
        print(f"  Loaded {len(stats_df)} statistical comparisons")
        
        # Verify data structure
        print("\nData verification:")
        print(f"  Groups found: {results_df['group'].unique()}")
        print(f"  Sample sizes: {results_df['group'].value_counts().to_dict()}")
        
        # Check for required columns
        required_roi_columns = []
        for roi_name in self.roi_names:
            for metric in ['FA', 'MD']:
                required_roi_columns.append(f"{roi_name}_{metric}")
        
        missing_columns = [col for col in required_roi_columns if col not in results_df.columns]
        if missing_columns:
            print(f"  WARNING: Missing columns: {missing_columns}")
        else:
            print(f"  ✓ All required ROI columns present")
        
        # Generate the plots
        print("\nGenerating visualizations...")
        self.create_latam_visualizations(results_df, stats_df)
        
        # Generate additional summary plots
        self._create_summary_plots(results_df, stats_df)
        
        print("✓ Plot generation completed!")

    def _create_summary_plots(self, results_df, stats_df):
        """
        Create additional summary plots
        """
        print("Creating additional summary plots...")
        
        # 1. Effect size plot
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Extract effect sizes for significant results
        sig_results = stats_df[stats_df['significant_at_05'] == 'Yes'].copy()
        
        if len(sig_results) > 0:
            roi_names = [name.split(' - ')[0] for name in sig_results['region_of_interest']]
            metrics = [name.split(' - ')[1] for name in sig_results['region_of_interest']]
            effect_sizes = sig_results['effect_size_cohens_d'].values
            
            # Create horizontal bar plot
            y_pos = np.arange(len(roi_names))
            colors = ['blue' if metric == 'FA' else 'red' for metric in metrics]
            
            bars = ax.barh(y_pos, effect_sizes, color=colors, alpha=0.7)
            
            ax.set_yticks(y_pos)
            ax.set_yticklabels([f"{roi} ({metric})" for roi, metric in zip(roi_names, metrics)])
            ax.set_xlabel('Effect Size (Cohen\'s d)', fontweight='bold')
            ax.set_title('Significant Effect Sizes (AD vs PD)', fontweight='bold', fontsize=14)
            ax.grid(True, alpha=0.3)
            
            # Add effect size interpretation lines
            ax.axvline(x=0.2, color='gray', linestyle='--', alpha=0.5, label='Small effect')
            ax.axvline(x=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium effect')
            ax.axvline(x=0.8, color='red', linestyle='--', alpha=0.5, label='Large effect')
            ax.legend()
            
            plt.tight_layout()
            effect_plot_file = self.output_dir / "effect_sizes_summary.png"
            plt.savefig(effect_plot_file, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Effect sizes plot saved: {effect_plot_file}")
            plt.show()
        else:
            print("  No significant results found for effect size plot")
        
        # 2. Correlation matrix plot
        print("Creating correlation matrix...")
        
        # Select only FA and MD columns
        roi_columns = []
        for roi_name in self.roi_names:
            for metric in ['FA', 'MD']:
                col = f"{roi_name}_{metric}"
                if col in results_df.columns:
                    roi_columns.append(col)
        
        if len(roi_columns) > 0:
            correlation_data = results_df[roi_columns]
            
            # Create simplified column names for display
            display_names = []
            for col in roi_columns:
                roi_part = col.replace('_', ' ').title()
                # Shorten long names
                roi_part = roi_part.replace('Superior Longitudinal Fasciculus', 'SLF')
                roi_part = roi_part.replace('Uncinate Fasciculus', 'UF')
                roi_part = roi_part.replace('Centrum Semiovale', 'CS')
                roi_part = roi_part.replace('Arcuate Fasciculus', 'AF')
                roi_part = roi_part.replace('Corpus Callosum Genu', 'CC Genu')
                roi_part = roi_part.replace('Corpus Callosum Splenium', 'CC Splenium')
                display_names.append(roi_part)
            
            # Calculate correlation matrix
            corr_matrix = correlation_data.corr()
            
            # Create heatmap
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle
            
            sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                       square=True, fmt='.2f', cbar_kws={"shrink": .8},
                       xticklabels=display_names, yticklabels=display_names, ax=ax)
            
            ax.set_title('ROI Correlation Matrix', fontweight='bold', fontsize=14)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            corr_plot_file = self.output_dir / "roi_correlation_matrix.png"
            plt.savefig(corr_plot_file, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Correlation matrix saved: {corr_plot_file}")
            plt.show()
        else:
            print("  No ROI columns found for correlation matrix")

if __name__ == "__main__":
    print("=" * 60)
    print("LATAM DWI ANALYSIS PIPELINE - AD vs PD")
    print("=" * 60)
    
    # Check if LATAM directory exists
    latam_dir = Path("/home/dev0v/Videos/LATAM_DATA_MRI")
    if not latam_dir.exists():
        print(f"ERROR: LATAM directory not found: {latam_dir}")
        print("Please ensure the directory exists with AD and PD subdirectories")
        exit(1)
    
    print("Step 1: Checking LATAM directories and file structure...")
    ad_dir = latam_dir / "AD"
    pd_dir = latam_dir / "PD"
    
    print(f"  AD directory: {ad_dir}")
    print(f"    Exists: {ad_dir.exists()}")
    if ad_dir.exists():
        ad_dwi_files = list(ad_dir.glob("sub-*.nii.gz"))
        print(f"    AD DWI files: {len(ad_dwi_files)}")
    
    print(f"  PD directory: {pd_dir}")
    print(f"    Exists: {pd_dir.exists()}")
    if pd_dir.exists():
        pd_dwi_files = list(pd_dir.glob("sub-*.nii.gz"))
        print(f"    PD DWI files: {len(pd_dwi_files)}")
    
    print("\nStep 2: Initializing LATAM Pipeline...")
    try:
        pipeline = LATAM_DWI_Pipeline()
        print(f"  Pipeline initialized successfully!")
        print(f"  Found {len(pipeline.subjects_info)} subjects total")
        
        # Show subject summary
        for group in ['AD', 'PD']:
            subjects_in_group = [s for s, info in pipeline.subjects_info.items() if info['group'] == group]
            print(f"    {group}: {len(subjects_in_group)} subjects")
            
    except Exception as e:
        print(f"ERROR: Failed to initialize LATAM pipeline")
        print(f"Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    print("\nStep 3: LATAM Analysis Options...")
    print("\nChoose analysis to run:")
    print("1. Run full LATAM pipeline (preprocessing + ROI analysis)")
    print("2. Run full LATAM pipeline (PARALLEL VERSION)")
    print("3. ROI analysis only (if preprocessing already done)")
    print("4. ROI analysis only (PARALLEL VERSION)")
    print("5. Statistical analysis from existing data")
    print("6. TBSS analysis (complete pipeline)")
    print("7. TBSS analysis (preprocessing only)")
    print("8. TBSS statistics (if preprocessing done)")
    print("9. Extract significant TBSS regions")
    print("10. Test file discovery for one subject")
    print("11. Show file structure analysis")
    print("12. Exit")
    print("13. Simple MD TBSS analysis (existing MD files only)")
    print("14. Generate plots from existing data")
    
    try:
        choice = input("\nEnter your choice (1-14): ").strip()
        print(f"You selected option: {choice}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        exit(0)
    
    if choice == "1":
        print("\n=== RUNNING FULL LATAM PIPELINE (SEQUENTIAL) ===")
        try:
            results_df = pipeline.run_full_latam_pipeline()
            stats_df = pipeline.perform_latam_statistical_analysis(results_df)
            pipeline.create_latam_visualizations(results_df, stats_df)
            print(f"\nFull LATAM analysis completed!")
        except Exception as e:
            print(f"Error during full LATAM pipeline: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "2":
        print("\n=== RUNNING FULL LATAM PIPELINE (PARALLEL) ===")
        try:
            results_df = pipeline.run_full_latam_pipeline_parallel()
            stats_df = pipeline.perform_latam_statistical_analysis(results_df)
            pipeline.create_latam_visualizations(results_df, stats_df)
            print(f"\nFull LATAM parallel analysis completed!")
        except Exception as e:
            print(f"Error during parallel LATAM pipeline: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "3":
        print("\n=== CREATING LATAM STATISTICAL REPORT ===")
        try:
            results_file = pipeline.output_dir / "latam_roi_results.csv"
            if results_file.exists():
                results_df = pd.read_csv(results_file)
                print(f"Loaded data for {len(results_df)} subjects")
                stats_df = pipeline.perform_latam_statistical_analysis(results_df)
                pipeline.create_latam_visualizations(results_df, stats_df)
                print("Statistical analysis completed!")
            else:
                print(f"No existing results found at: {results_file}")
                print("Please run option 1 or 2 first.")
        except Exception as e:
            print(f"Error creating statistical report: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "6":
        print("\n=== RUNNING COMPLETE TBSS ANALYSIS ===")
        try:
            subject_ids = list(pipeline.subjects_info.keys())
            processed_count = 0
            for subject_id in subject_ids:
                fa_file = pipeline.output_dir / subject_id / f"{subject_id}_dti_FA.nii.gz"
                if fa_file.exists():
                    processed_count += 1
            
            print(f"Found {processed_count} subjects with DTI processing completed")
            
            if processed_count < 2:
                print("ERROR: Need at least 2 subjects with completed DTI processing")
                print("Please run option 1 or 2 first to complete DTI preprocessing")
            else:
                tbss_dir, stats_dir = pipeline.run_complete_tbss_analysis()
                significant_regions = pipeline.extract_significant_tbss_regions(stats_dir)
                print(f"\nComplete TBSS analysis finished!")
                print(f"Results are in: {tbss_dir}")
        except Exception as e:
            print(f"Error during TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "8":
        print("\n=== RUNNING TBSS STATISTICS ===")
        try:
            tbss_dir = pipeline.output_dir / "tbss_analysis"
            if not tbss_dir.exists():
                print("ERROR: TBSS directory not found. Run option 7 first.")
            else:
                stats_dir = pipeline.run_tbss_statistics(tbss_dir)
                pipeline.run_tbss_nonfa_analysis(tbss_dir)
                report_file = pipeline.create_tbss_summary_report(tbss_dir)
                print(f"\nTBSS statistics completed!")
                print(f"Results: {stats_dir}")
        except Exception as e:
            print(f"Error during TBSS statistics: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "13":
        print("\n=== RUNNING SIMPLE MD TBSS ANALYSIS ===")
        try:
            pipeline.run_simple_md_tbss()
        except Exception as e:
            print(f"Error during MD TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "14":
        print("\n=== GENERATING PLOTS FROM EXISTING DATA ===")
        try:
            pipeline.generate_plots_from_existing_data()
        except Exception as e:
            print(f"Error generating plots: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "12":
        print("Exiting...")
    
    else:
        print("Invalid choice. Please run the script again and choose a valid option.")
    
    print("\n" + "=" * 60)
    print("LATAM DWI ANALYSIS PIPELINE - FINISHED")
    print("=" * 60)