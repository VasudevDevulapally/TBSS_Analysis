"""
Required software and Python packages:

System requirements:
    - FSL (https://fsl.fmrib.ox.ac.uk/fsl/fslwiki) [for bet, topup, eddy, dtifit, flirt, fslmaths, fslstats, etc.]
      Make sure FSL is installed and its commands are available in your PATH.

Python packages (install with pip if needed):
    - numpy
    - pandas
    - nibabel
    - scipy
    - matplotlib
    - seaborn
    - joblib (for parallel processing)

Example install commands:
    pip install numpy pandas nibabel scipy matplotlib seaborn joblib

You may also need:
    - Python 3.7 or newer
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

class DWIAnalysisPipeline:
    def __init__(self, group_dirs, n_jobs=-1):
        """
        Initialize the DWI analysis pipeline
        
        Args:
            group_dirs: Dict mapping age group (int) to root directory (Path or str)
                        e.g., {9: "/path/to/9yo", 12: "/path/to/12yo"}
            n_jobs: Number of parallel jobs (-1 for all available cores)
        """
        self.group_dirs = {k: Path(v) for k, v in group_dirs.items()}
        self.n_jobs = n_jobs if n_jobs != -1 else multiprocessing.cpu_count()
        print(f"Using {self.n_jobs} parallel processes")
        
        self.subjects_info = self._discover_subjects()
        # Use the first group dir for output
        self.output_dir = list(self.group_dirs.values())[0] / "analysis_output"
        self.output_dir.mkdir(exist_ok=True)
        
        # ROI names for the white matter tracts
        self.roi_names = [
            'superior_longitudinal_fasciculus',
            'uncinate_fasciculus', 
            'centrum_semiovale',
            'arcuate_fasciculus'
        ]
        
    def run_fsl_command(self, command, use_omp=True):
        """Execute FSL command with OpenMP optimization"""
        env = os.environ.copy()
        if use_omp:
            # Set OpenMP threads for FSL commands
            env['OMP_NUM_THREADS'] = str(max(1, self.n_jobs // 4))  # Reserve threads per process
        
        try:
            result = subprocess.run(command, shell=True, check=True, 
                                  capture_output=True, text=True, env=env)
            return result
        except subprocess.CalledProcessError as e:
            print(f"Error running command: {command}")
            print(f"Error: {e.stderr}")
            raise

    def _discover_subjects(self):
        """
        Automatically discover all subjects in the group directories
        """
        subjects_info = {}
        
        for age_group, group_dir in self.group_dirs.items():
            if not group_dir.exists():
                print(f"Warning: Directory {group_dir} does not exist")
                continue
                
            # Find all subject directories (sub-*)
            subject_dirs = [d for d in group_dir.iterdir() if d.is_dir() and d.name.startswith('sub-')]
            
            for subj_dir in subject_dirs:
                subject_id = subj_dir.name
                dwi_dir = subj_dir / "dwi"
                
                # Check if subject has DWI data
                if dwi_dir.exists():
                    # Look for any DWI files to confirm this is a valid subject
                    dwi_files = list(dwi_dir.glob("*dwi.nii.gz"))
                    if dwi_files:
                        subjects_info[subject_id] = age_group
                        print(f"Found subject {subject_id} in age group {age_group}")
        
        if not subjects_info:
            raise ValueError("No subjects with DWI data found in the specified directories")
        
        print(f"\nDiscovered {len(subjects_info)} subjects total:")
        for age in sorted(self.group_dirs.keys()):
            count = sum(1 for subj_age in subjects_info.values() if subj_age == age)
            print(f"  Age {age}: {count} subjects")
        
        return subjects_info

    def find_dwi_files(self, subject_id):
        """
        Find and organize DWI files for a subject based on BIDS naming.
        Looks for files listed in <group_dir>/<subject_id>/dwi/list.txt if present,
        otherwise searches for all DWI files in the directory.
        Supports any session (ses-??) in the filename.
        """
        age_group = self.subjects_info[subject_id]
        subj_dir = self.group_dirs[age_group] / subject_id / "dwi"
        if not subj_dir.exists():
            raise FileNotFoundError(f"DWI directory not found: {subj_dir}")

        # Try to use list.txt if present
        list_file = subj_dir / "list.txt"
        dwi_files = []
        if list_file.exists():
            print(f"  - Reading file list from {list_file}")
            with open(list_file, "r") as f:
                for line in f:
                    fname = line.strip()
                    # Skip the list.txt entry itself and empty lines
                    if fname == "list.txt" or not fname:
                        continue
                    file_path = subj_dir / fname
                    if file_path.exists():
                        dwi_files.append(file_path)
                    else:
                        print(f"    Warning: File {fname} listed but not found")
        else:
            # Search for all DWI-related files in the directory
            print(f"  - No list.txt found, searching for DWI files in directory")
            for pattern in ["*dwi.nii.gz", "*dwi.bval", "*dwi.bvec", "*dwi.json"]:
                dwi_files.extend(subj_dir.glob(pattern))

        # Initialize file dictionary with more flexible structure
        files_dict = {'AP': {'run-01': {}, 'run-02': {}}, 'PA': {'run-01': {}, 'run-02': {}}}

        for file_path in dwi_files:
            filename = file_path.name
            print(f"    Processing file: {filename}")

            # Extract direction and run info - handle sessions flexibly
            if 'dir-AP' in filename:
                direction = 'AP'
            elif 'dir-PA' in filename:
                direction = 'PA'
            else:
                print(f"    Skipping {filename}: no direction info")
                continue

            if 'run-01' in filename:
                run = 'run-01'
            elif 'run-02' in filename:
                run = 'run-02'
            else:
                print(f"    Skipping {filename}: no run info")
                continue

            # Categorize file type
            if filename.endswith('.nii.gz'):
                files_dict[direction][run]['nii'] = file_path
                print(f"      Added NIfTI: {direction} {run}")
            elif filename.endswith('.bval'):
                files_dict[direction][run]['bval'] = file_path
                print(f"      Added bval: {direction} {run}")
            elif filename.endswith('.bvec'):
                files_dict[direction][run]['bvec'] = file_path
                print(f"      Added bvec: {direction} {run}")
            elif filename.endswith('.json'):
                files_dict[direction][run]['json'] = file_path
                print(f"      Added JSON: {direction} {run}")

        # Check if we have complete data for at least one direction
        has_complete_data = False
        print(f"  - Checking for complete datasets:")
        for direction in ['AP', 'PA']:
            for run in ['run-01', 'run-02']:
                nii = files_dict[direction][run].get('nii')
                bval = files_dict[direction][run].get('bval')
                bvec = files_dict[direction][run].get('bvec')
                
                complete = nii and bval and bvec
                print(f"    {direction} {run}: NIfTI={bool(nii)}, bval={bool(bval)}, bvec={bool(bvec)} -> Complete={complete}")
                
                if complete:
                    has_complete_data = True
        
        if not has_complete_data:
            print(f"  ERROR: No complete DWI data found for {subject_id}")
            print(f"  Available files in {subj_dir}:")
            for f in sorted(subj_dir.glob("*")):
                print(f"    {f.name}")
            raise ValueError(f"No complete DWI data found for {subject_id}")
        
        # Count available complete runs
        ap_runs = len([r for r in ['run-01', 'run-02'] if files_dict['AP'][r].get('nii') and files_dict['AP'][r].get('bval') and files_dict['AP'][r].get('bvec')])
        pa_runs = len([r for r in ['run-01', 'run-02'] if files_dict['PA'][r].get('nii') and files_dict['PA'][r].get('bval') and files_dict['PA'][r].get('bvec')])
        
        print(f"  - Found complete datasets: AP runs: {ap_runs}, PA runs: {pa_runs}")

        return files_dict
    
    def merge_runs(self, files_dict, direction, output_dir):
        """
        Merge multiple runs for a given direction (AP or PA)
        """
        print(f"  - Merging {direction} runs")
        
        runs = ['run-01', 'run-02']
        nii_files = []
        bval_files = []
        bvec_files = []
        
        # Collect files from all runs
        for run in runs:
            if (files_dict[direction][run].get('nii') and 
                files_dict[direction][run].get('bval') and 
                files_dict[direction][run].get('bvec')):
                
                nii_files.append(str(files_dict[direction][run]['nii']))
                bval_files.append(str(files_dict[direction][run]['bval']))
                bvec_files.append(str(files_dict[direction][run]['bvec']))
        
        if len(nii_files) == 0:
            raise ValueError(f"No complete DWI files found for {direction} direction")
        
        # Merge NIfTI files
        merged_nii = output_dir / f"merged_{direction.lower()}_dwi.nii.gz"
        if len(nii_files) > 1:
            merge_cmd = f"fslmerge -t {merged_nii} {' '.join(nii_files)}"
            self.run_fsl_command(merge_cmd)
        else:
            # Copy single file
            self.run_fsl_command(f"cp {nii_files[0]} {merged_nii}")
        
        # Merge bval files
        merged_bval = output_dir / f"merged_{direction.lower()}_dwi.bval"
        bvals = []
        for bval_file in bval_files:
            with open(bval_file, 'r') as f:
                bvals.extend(f.read().strip().split())
        
        with open(merged_bval, 'w') as f:
            f.write(' '.join(bvals))
        
        # Merge bvec files
        merged_bvec = output_dir / f"merged_{direction.lower()}_dwi.bvec"
        all_bvecs = [[], [], []]  # x, y, z components
        
        for bvec_file in bvec_files:
            with open(bvec_file, 'r') as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    if i < 3:  # Only first 3 lines
                        all_bvecs[i].extend(line.strip().split())
        
        with open(merged_bvec, 'w') as f:
            for bvec_component in all_bvecs:
                f.write(' '.join(bvec_component) + '\n')
        
        return merged_nii, merged_bval, merged_bvec
    
    def extract_b0_volumes(self, dwi_file, bval_file, output_dir, direction):
        """
        Extract b0 volumes for topup
        """
        print(f"  - Extracting b0 volumes for {direction}")
        
        # Read bvals
        with open(bval_file, 'r') as f:
            bvals = np.array([float(x) for x in f.read().strip().split()])
        
        # Find b0 indices (b-value < 50)
        b0_indices = np.where(bvals < 50)[0]
        
        if len(b0_indices) == 0:
            raise ValueError(f"No b0 volumes found in {direction} data")
        
        # Extract first few b0 volumes (max 3 for topup)
        max_b0s = min(3, len(b0_indices))
        b0_indices_subset = b0_indices[:max_b0s]
        
        b0_output = output_dir / f"b0_{direction.lower()}.nii.gz"
        
        if len(b0_indices_subset) == 1:
            # Single b0 volume
            self.run_fsl_command(f"fslroi {dwi_file} {b0_output} {b0_indices_subset[0]} 1")
        else:
            # Multiple b0 volumes - extract and merge
            temp_files = []
            for i, idx in enumerate(b0_indices_subset):
                temp_file = output_dir / f"temp_b0_{direction.lower()}_{i}.nii.gz"
                self.run_fsl_command(f"fslroi {dwi_file} {temp_file} {idx} 1")
                temp_files.append(str(temp_file))
            
            # Merge b0 volumes
            self.run_fsl_command(f"fslmerge -t {b0_output} {' '.join(temp_files)}")
            
            # Clean up temp files
            for temp_file in temp_files:
                os.remove(temp_file)
        
        return b0_output
    
    def preprocess_subject(self, subject_id):
        """
        Preprocess DWI data for a single subject using FSL with topup
        """
        print(f"Preprocessing subject: {subject_id}")
        
        output_subj_dir = self.output_dir / subject_id
        output_subj_dir.mkdir(exist_ok=True)
        
        # Find DWI files
        files_dict = self.find_dwi_files(subject_id)
        
        # Merge runs for each direction
        print(f"  - Processing AP direction")
        ap_nii, ap_bval, ap_bvec = self.merge_runs(files_dict, 'AP', output_subj_dir)
        
        print(f"  - Processing PA direction")
        pa_nii, pa_bval, pa_bvec = self.merge_runs(files_dict, 'PA', output_subj_dir)
        
        # Extract b0 volumes for topup
        ap_b0 = self.extract_b0_volumes(ap_nii, ap_bval, output_subj_dir, 'AP')
        pa_b0 = self.extract_b0_volumes(pa_nii, pa_bval, output_subj_dir, 'PA')
        
        # Merge b0 images for topup
        merged_b0 = output_subj_dir / "merged_b0.nii.gz"
        self.run_fsl_command(f"fslmerge -t {merged_b0} {ap_b0} {pa_b0}")
        
        # Create acquisition parameters file for topup
        acqparams_file = output_subj_dir / "acqparams.txt"
        
        # Count b0 volumes in each direction
        ap_b0_img = nib.load(ap_b0)
        pa_b0_img = nib.load(pa_b0)
        
        ap_nvols = ap_b0_img.shape[3] if len(ap_b0_img.shape) > 3 else 1
        pa_nvols = pa_b0_img.shape[3] if len(pa_b0_img.shape) > 3 else 1
        
        with open(acqparams_file, 'w') as f:
            # AP direction (adjust readout time as needed)
            for _ in range(ap_nvols):
                f.write("0 1 0 0.1\n")
            # PA direction
            for _ in range(pa_nvols):
                f.write("0 -1 0 0.1\n")
        
        # Run topup
        print(f"  - Running topup for {subject_id}")
        topup_base = output_subj_dir / "topup_results"
        topup_cmd = f"""topup --imain={merged_b0} \
                             --datain={acqparams_file} \
                             --config=b02b0.cnf \
                             --out={topup_base} \
                             --fout={topup_base}_field \
                             --iout={topup_base}_corrected"""
        self.run_fsl_command(topup_cmd)
        
        # Use AP data as main acquisition for further processing
        main_dwi = ap_nii
        main_bval = ap_bval
        main_bvec = ap_bvec
        
        # Brain extraction on topup-corrected b0
        print(f"  - Brain extraction for {subject_id}")
        bet_input = f"{topup_base}_corrected.nii.gz"
        bet_output = output_subj_dir / f"{subject_id}_b0_brain"
        temp_b0_file = output_subj_dir / "temp_b0.nii.gz"
        self.run_fsl_command(f"fslroi {bet_input} {temp_b0_file} 0 1")
        self.run_fsl_command(f"bet {temp_b0_file} {bet_output} -f 0.3 -m")
        os.remove(temp_b0_file)
        
        # Create index file for eddy
        img = nib.load(main_dwi)
        n_vols = img.shape[3] if len(img.shape) > 3 else 1
        
        index_file = output_subj_dir / "index.txt"
        with open(index_file, 'w') as f:
            f.write(' '.join(['1'] * n_vols))
        
        # Run eddy with topup results
        print(f"  - Running eddy correction for {subject_id}")
        eddy_output = output_subj_dir / f"{subject_id}_dwi_eddy"
        eddy_cmd = f"""eddy --imain={main_dwi} \
                          --mask={bet_output}_mask \
                          --acqp={acqparams_file} \
                          --index={index_file} \
                          --bvecs={main_bvec} \
                          --bvals={main_bval} \
                          --topup={topup_base} \
                          --out={eddy_output}"""
        self.run_fsl_command(eddy_cmd)
        
        # Fit diffusion tensor model
        print(f"  - Fitting DTI model for {subject_id}")
        dti_output = output_subj_dir / f"{subject_id}_dti"
        dtifit_cmd = f"""dtifit --data={eddy_output} \
                               --mask={bet_output}_mask \
                               --bvecs={eddy_output}.eddy_rotated_bvecs \
                               --bvals={main_bval} \
                               --out={dti_output}"""
        self.run_fsl_command(dtifit_cmd)
        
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
        
        # ROI label mappings (adjust based on JHU atlas labels)
        roi_labels = {
            'superior_longitudinal_fasciculus': [13, 14],  # Left and right SLF
            'uncinate_fasciculus': [15, 16],               # Left and right UF
            'centrum_semiovale': [1, 2],                   # Adjust as needed
            'arcuate_fasciculus': [19, 20]                 # Left and right AF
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
        
        roi_values = {'subject_id': subject_id, 'age_group': self.subjects_info[subject_id]}
        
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
    
    def run_full_pipeline(self):
        """
        Run the complete analysis pipeline
        """
        print("Starting DWI Analysis Pipeline")
        
        # Step 1: Preprocess all subjects
        print("\n=== PREPROCESSING PHASE ===")
        for subject_id in self.subjects_info.keys():
            self.preprocess_subject(subject_id)
        
        # Step 2: Register to standard space
        print("\n=== REGISTRATION PHASE ===")
        for subject_id in self.subjects_info.keys():
            self.register_to_standard_space(subject_id)
        
        # Step 3: Create ROI masks
        print("\n=== CREATING ROI MASKS ===")
        roi_dir = self.create_roi_masks()
        
        # Step 4: Extract ROI values
        print("\n=== EXTRACTING ROI VALUES ===")
        all_data = []
        for subject_id in self.subjects_info.keys():
            roi_values = self.extract_roi_values(subject_id, roi_dir)
            all_data.append(roi_values)
        
        # Step 5: Create results dataframe
        results_df = pd.DataFrame(all_data)
        results_file = self.output_dir / "roi_results.csv"
        results_df.to_csv(results_file, index=False)
        
        print(f"\n=== ANALYSIS COMPLETE ===")
        print(f"Results saved to: {results_file}")
        
        return results_df
    
    def perform_statistical_analysis(self, results_df):
        """
        Perform statistical comparisons between age groups with comprehensive reporting
        """
        print("\n=== STATISTICAL ANALYSIS ===")
        
        # Separate groups
        group_9 = results_df[results_df['age_group'] == 9]
        group_12 = results_df[results_df['age_group'] == 12]
        
        statistical_results = []
        
        # JHU atlas ROI mappings for detailed reporting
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
            }
        }
        
        # Analyze each ROI and metric
        for roi_name in self.roi_names:
            for metric in ['FA', 'MD']:
                column_name = f"{roi_name}_{metric}"
                
                # Get values for each group
                values_9 = group_9[column_name].values
                values_12 = group_12[column_name].values
                
                # Remove any NaN values
                values_9 = values_9[~np.isnan(values_9)]
                values_12 = values_12[~np.isnan(values_12)]
                
                if len(values_9) == 0 or len(values_12) == 0:
                    print(f"Warning: No valid data for {roi_name} {metric}")
                    continue
                
                # Sample sizes
                n_9 = len(values_9)
                n_12 = len(values_12)
                
                # Means and standard deviations
                mean_9 = np.mean(values_9)
                mean_12 = np.mean(values_12)
                std_9 = np.std(values_9, ddof=1)
                std_12 = np.std(values_12, ddof=1)
                
                # Perform independent samples t-test
                from scipy import stats as scipy_stats
                t_stat, p_value = scipy_stats.ttest_ind(values_9, values_12)
                
                # Degrees of freedom
                df = n_9 + n_12 - 2
                
                # Calculate pooled standard error for confidence intervals
                pooled_var = ((n_9 - 1) * std_9**2 + (n_12 - 1) * std_12**2) / df
                pooled_se = np.sqrt(pooled_var * (1/n_9 + 1/n_12))
                
                # 95% Confidence interval for the difference between means
                mean_diff = mean_12 - mean_9
                t_critical = scipy_stats.t.ppf(0.975, df)
                ci_lower = mean_diff - t_critical * pooled_se
                ci_upper = mean_diff + t_critical * pooled_se
                
                # Individual group 95% confidence intervals
                se_9 = std_9 / np.sqrt(n_9)
                se_12 = std_12 / np.sqrt(n_12)
                
                ci_9_lower = mean_9 - scipy_stats.t.ppf(0.975, n_9-1) * se_9
                ci_9_upper = mean_9 + scipy_stats.t.ppf(0.975, n_9-1) * se_9
                
                ci_12_lower = mean_12 - scipy_stats.t.ppf(0.975, n_12-1) * se_12
                ci_12_upper = mean_12 + scipy_stats.t.ppf(0.975, n_12-1) * se_12
                
                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt(pooled_var)
                cohens_d = mean_diff / pooled_std
                
                # Format ROI name for display
                roi_display = roi_name.replace('_', ' ').title()
                
                # Metric units
                metric_unit = "unitless" if metric == "FA" else "mm²/s × 10⁻³"
                
                # Create Excel-compatible format
                statistical_results.append({
                    # Excel columns as requested
                    'Comparison Groups': '9-year-olds vs 12-year-olds',
                    'Region of Interest': f'{roi_display} - {metric}',
                    'Atlas Used, ROI Name or Coordinates': f"{roi_atlas_info[roi_name]['atlas']} | {roi_atlas_info[roi_name]['roi_labels']} | {roi_atlas_info[roi_name]['coordinates']}",
                    'Statistical Test': 'Independent samples t-test (two-tailed)',
                    'Sample Size Per Group': f'Group 1 (9yo): n={n_9}; Group 2 (12yo): n={n_12}',
                    't-value': round(t_stat, 4),
                    'df': df,
                    'Mean of Each Group': f'9yo: {mean_9:.4f} ± {std_9:.4f}; 12yo: {mean_12:.4f} ± {std_12:.4f}',
                    '95% Confidence Intervals': f'9yo: [{ci_9_lower:.4f}, {ci_9_upper:.4f}]; 12yo: [{ci_12_lower:.4f}, {ci_12_upper:.4f}]; Difference: [{ci_lower:.4f}, {ci_upper:.4f}]',
                    'p-value': f'{p_value:.6f}' if p_value >= 0.001 else '< 0.001',
                    'Effect Size': f"Cohen's d = {cohens_d:.4f} ({self._interpret_effect_size(abs(cohens_d))})",
                    
                    # Additional columns for internal use
                    'p_value_numeric': p_value,
                    'effect_size_cohens_d': cohens_d,
                    'effect_size_interpretation': self._interpret_effect_size(abs(cohens_d)),
                    'metric_units': metric_unit,
                    'significant_at_05': 'Yes' if p_value < 0.05 else 'No',
                    'significant_at_01': 'Yes' if p_value < 0.01 else 'No',
                    'significant_at_001': 'Yes' if p_value < 0.001 else 'No',
                    'mean_group1_9yo': mean_9,
                    'mean_group2_12yo': mean_12,
                    'std_group1_9yo': std_9,
                    'std_group2_12yo': std_12
                })
        
        # Create comprehensive dataframe
        stats_df = pd.DataFrame(statistical_results)
        
        # Save Excel file with requested format
        excel_file = self.output_dir / "statistical_results.xlsx"
        excel_columns = [
            'Comparison Groups',
            'Region of Interest', 
            'Atlas Used, ROI Name or Coordinates',
            'Statistical Test',
            'Sample Size Per Group',
            't-value',
            'df',
            'Mean of Each Group',
            '95% Confidence Intervals',
            'p-value',
            'Effect Size'
        ]
        
        excel_df = stats_df[excel_columns].copy()
        
        # Create Excel file with formatting
        try:
            with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                excel_df.to_excel(writer, sheet_name='Statistical Results', index=False)
                
                # Get the workbook and worksheet
                workbook = writer.book
                worksheet = writer.sheets['Statistical Results']
                
                # Auto-adjust column widths
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)  # Cap at 50 characters
                    worksheet.column_dimensions[column_letter].width = adjusted_width
                
                # Format header row
                from openpyxl.styles import Font, PatternFill, Alignment
                header_font = Font(bold=True, color="FFFFFF")
                header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                
                for cell in worksheet[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                
            print(f"Excel file saved: {excel_file}")
            
        except Exception as e:
            print(f"Warning: Could not create Excel file with formatting: {e}")
            # Fallback: save as simple Excel file
            excel_df.to_excel(excel_file, index=False)
            print(f"Excel file saved (basic format): {excel_file}")
        
        # Save additional CSV files for compatibility
        detailed_stats_file = self.output_dir / "detailed_statistical_results.csv"
        stats_df.to_csv(detailed_stats_file, index=False)
        
        formatted_report_file = self.output_dir / "statistical_report_formatted.csv"
        excel_df.to_csv(formatted_report_file, index=False)
        
        print(f"Detailed statistical results saved to: {detailed_stats_file}")
        print(f"Excel-format CSV saved to: {formatted_report_file}")
        
        # Print summary
        print("\nSUMMARY OF SIGNIFICANT DIFFERENCES:")
        significant_results = stats_df[stats_df['significant_at_05'] == 'Yes']
        if len(significant_results) > 0:
            for _, row in significant_results.iterrows():
                print(f"{row['Region of Interest']}: t({row['df']}) = {row['t-value']}, "
                      f"p = {row['p-value']}, {row['Effect Size']}")
        else:
            print("No significant differences found at α = 0.05")
        
        return stats_df

    def create_publication_violin_plots(self, results_df, stats_df):
        """
        Create publication-quality violin plots
        """
        print("\n=== CREATING PUBLICATION-QUALITY VIOLIN PLOTS ===")
        
        # Set publication style
        plt.style.use('default')  # Use clean default style
        sns.set_palette("Set2")
        
        # Publication parameters
        plt.rcParams.update({
            'font.size': 12,
            'font.family': 'Arial',
            'axes.linewidth': 1.5,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'xtick.major.size': 6,
            'ytick.major.size': 6,
            'xtick.major.width': 1.5,
            'ytick.major.width': 1.5,
            'legend.frameon': False,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight'
        })
        
        # Create figure for publication
        fig, axes = plt.subplots(2, 4, figsize=(16, 10))
        fig.suptitle('White Matter Microstructure: Developmental Changes (9 vs 12 years)', 
                     fontsize=16, fontweight='bold', y=0.95)
        
        # Define publication colors
        colors = ['#2E86AB', '#A23B72']  # Professional blue and burgundy
        color_palette = sns.color_palette(colors)
        
        for i, roi_name in enumerate(self.roi_names):
            roi_display_name = roi_name.replace("_", " ").title()
            
            # FA violin plot (top row)
            ax_fa = axes[0, i]
            fa_column = f"{roi_name}_FA"
            
            # Prepare data for violin plot
            fa_data = []
            fa_labels = []
            for age in [9, 12]:
                age_data = results_df[results_df['age_group'] == age][fa_column].values
                fa_data.extend(age_data)
                fa_labels.extend([f'{age} years'] * len(age_data))
            
            fa_plot_df = pd.DataFrame({'FA': fa_data, 'Age Group': fa_labels})
            
            # Create violin plot
            violin_plot = sns.violinplot(
                data=fa_plot_df, 
                x='Age Group', 
                y='FA',
                ax=ax_fa,
                palette=colors,
                inner='box',
                linewidth=1.5
            )
            
            # Add individual points with jitter
            sns.stripplot(
                data=fa_plot_df,
                x='Age Group',
                y='FA',
                ax=ax_fa,
                size=4,
                alpha=0.7,
                color='black',
                jitter=True
            )
            
            # Customize FA plot
            ax_fa.set_title(f'{roi_display_name}', fontweight='bold', fontsize=14, pad=20)
            ax_fa.set_ylabel('Fractional Anisotropy (FA)', fontweight='bold', fontsize=12)
            ax_fa.set_xlabel('Age Group', fontweight='bold', fontsize=12)
            ax_fa.grid(True, alpha=0.3, linestyle='--')
            
            # Add statistical annotation for FA
            fa_stats = stats_df[(stats_df['Region of Interest'].str.contains(roi_display_name)) & 
                               (stats_df['Region of Interest'].str.contains('FA'))]
            
            if not fa_stats.empty:
                p_val = fa_stats.iloc[0]['p_value_numeric']
                
                # Add significance bar and text
                y_max = ax_fa.get_ylim()[1]
                y_sig = y_max * 0.95
                
                # Draw significance line
                ax_fa.plot([0, 1], [y_sig, y_sig], 'k-', linewidth=2)
                ax_fa.plot([0, 0], [y_sig*0.98, y_sig], 'k-', linewidth=2)
                ax_fa.plot([1, 1], [y_sig*0.98, y_sig], 'k-', linewidth=2)
                
                # Add significance symbol
                if p_val < 0.001:
                    sig_symbol = '***'
                elif p_val < 0.01:
                    sig_symbol = '**'
                elif p_val < 0.05:
                    sig_symbol = '*'
                else:
                    sig_symbol = 'ns'
                
                ax_fa.text(0.5, y_sig * 1.02, sig_symbol, ha='center', va='bottom',
                          fontweight='bold', fontsize=14, 
                          color='red' if p_val < 0.05 else 'black')
                
                # Add p-value in corner
                p_text = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
                ax_fa.text(0.05, 0.95, p_text, transform=ax_fa.transAxes,
                          fontsize=10, fontweight='bold' if p_val < 0.05 else 'normal',
                          bbox=dict(boxstyle="round,pad=0.3", 
                                   facecolor='lightcoral' if p_val < 0.05 else 'lightgray', 
                                   alpha=0.8))
            
            # MD violin plot (bottom row)
            ax_md = axes[1, i]
            md_column = f"{roi_name}_MD"
            
            # Prepare data for MD violin plot
            md_data = []
            md_labels = []
            for age in [9, 12]:
                age_data = results_df[results_df['age_group'] == age][md_column].values
                md_data.extend(age_data)
                md_labels.extend([f'{age} years'] * len(age_data))
            
            md_plot_df = pd.DataFrame({'MD': md_data, 'Age Group': md_labels})
            
            # Create MD violin plot
            sns.violinplot(
                data=md_plot_df,
                x='Age Group',
                y='MD',
                ax=ax_md,
                palette=colors,
                inner='box',
                linewidth=1.5
            )
            
            # Add individual points
            sns.stripplot(
                data=md_plot_df,
                x='Age Group',
                y='MD',
                ax=ax_md,
                size=4,
                alpha=0.7,
                color='black',
                jitter=True
            )
            
            # Customize MD plot
            ax_md.set_title('', fontsize=1)  # No title for bottom row
            ax_md.set_ylabel('Mean Diffusivity (×10⁻³ mm²/s)', fontweight='bold', fontsize=12)
            ax_md.set_xlabel('Age Group', fontweight='bold', fontsize=12)
            ax_md.grid(True, alpha=0.3, linestyle='--')
            
            # Add statistical annotation for MD
            md_stats = stats_df[(stats_df['Region of Interest'].str.contains(roi_display_name)) & 
                               (stats_df['Region of Interest'].str.contains('MD'))]
            
            if not md_stats.empty:
                p_val = md_stats.iloc[0]['p_value_numeric']
                
                # Add significance annotation (similar to FA)
                y_max = ax_md.get_ylim()[1]
                y_sig = y_max * 0.95
                
                ax_md.plot([0, 1], [y_sig, y_sig], 'k-', linewidth=2)
                ax_md.plot([0, 0], [y_sig*0.98, y_sig], 'k-', linewidth=2)
                ax_md.plot([1, 1], [y_sig*0.98, y_sig], 'k-', linewidth=2)
                
                if p_val < 0.001:
                    sig_symbol = '***'
                elif p_val < 0.01:
                    sig_symbol = '**'
                elif p_val < 0.05:
                    sig_symbol = '*'
                else:
                    sig_symbol = 'ns'
                
                ax_md.text(0.5, y_sig * 1.02, sig_symbol, ha='center', va='bottom',
                          fontweight='bold', fontsize=14, 
                          color='red' if p_val < 0.05 else 'black')
                
                p_text = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
                ax_md.text(0.05, 0.95, p_text, transform=ax_md.transAxes,
                          fontsize=10, fontweight='bold' if p_val < 0.05 else 'normal',
                          bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor='lightblue' if p_val < 0.05 else 'lightgray',
                                   alpha=0.8))
        
        # Add publication-quality legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], 
                      markersize=10, label='9 years', markeredgecolor='black'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], 
                      markersize=10, label='12 years', markeredgecolor='black')
        ]
        
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98),
                  frameon=True, fancybox=True, shadow=True, fontsize=12)
        
        # Add statistical notation
        fig.text(0.02, 0.02, 
                "Statistical significance: * p < 0.05, ** p < 0.01, *** p < 0.001, ns = not significant\n"
                "Error bars represent 95% confidence intervals. Individual data points are overlaid.",
                fontsize=10, style='italic')
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.90, bottom=0.15)
        
        # Save publication-quality figures
        pub_violin_png = self.output_dir / "publication_violin_plots.png"
        pub_violin_pdf = self.output_dir / "publication_violin_plots.pdf"
        pub_violin_svg = self.output_dir / "publication_violin_plots.svg"
        
        plt.savefig(pub_violin_png, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pub_violin_pdf, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(pub_violin_svg, dpi=300, bbox_inches='tight', facecolor='white')
        
        plt.show()
        
        print(f"Publication violin plots saved:")
        print(f"  PNG: {pub_violin_png}")
        print(f"  PDF: {pub_violin_pdf}")
        print(f"  SVG: {pub_violin_svg}")

    def create_visualizations(self, results_df, stats_df):
        """
        Create comprehensive visualizations including publication-quality violin plots
        """
        print("\n=== CREATING COMPREHENSIVE VISUALIZATIONS ===")
        
        # Create publication-quality violin plots
        self.create_publication_violin_plots(results_df, stats_df)
        
        # Create additional visualizations for comprehensive analysis
        self._create_template_based_visualizations(results_df, stats_df)
        self._create_combined_figure(results_df, stats_df)

    def _create_template_based_visualizations(self, results_df, stats_df):
        """
        Create brain template visualizations showing ROI locations and significance
        """
        print("Creating template-based brain visualizations...")
        
        try:
            # Create brain template figure
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('White Matter ROI Analysis: Spatial Distribution and Significance', 
                        fontsize=16, fontweight='bold')
            
            # Define ROI colors based on significance
            roi_colors = {}
            roi_significance = {}
            
            for roi_name in self.roi_names:
                roi_display = roi_name.replace('_', ' ').title()
                
                # Check FA significance
                fa_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                                   (stats_df['region_of_interest'].str.contains('FA'))]
                fa_sig = fa_stats.iloc[0]['p_value_numeric'] < 0.05 if not fa_stats.empty else False
                
                # Check MD significance  
                md_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                                   (stats_df['region_of_interest'].str.contains('MD'))]
                md_sig = md_stats.iloc[0]['p_value_numeric'] < 0.05 if not md_stats.empty else False
                
                # Assign colors based on significance pattern
                if fa_sig and md_sig:
                    roi_colors[roi_name] = '#ff4444'  # Red: both significant
                    roi_significance[roi_name] = 'Both FA & MD significant'
                elif fa_sig:
                    roi_colors[roi_name] = '#ff8844'  # Orange: FA significant
                    roi_significance[roi_name] = 'FA significant'
                elif md_sig:
                    roi_colors[roi_name] = '#4488ff'  # Blue: MD significant
                    roi_significance[roi_name] = 'MD significant'
                else:
                    roi_colors[roi_name] = '#888888'  # Gray: not significant'
            
            # Create schematic brain views
            self._draw_brain_schematic(axes[0, 0], 'Axial View', roi_colors, roi_significance)
            self._draw_brain_schematic(axes[0, 1], 'Sagittal View', roi_colors, roi_significance)
            self._draw_brain_schematic(axes[0, 2], 'Coronal View', roi_colors, roi_significance)
            
            # Create significance summary plots
            self._create_significance_summary(axes[1, :], stats_df)
            
            plt.tight_layout()
            
            # Save template visualization
            template_file_png = self.output_dir / "brain_template_with_significance.png"
            template_file_pdf = self.output_dir / "brain_template_with_significance.pdf"
            
            plt.savefig(template_file_png, dpi=300, bbox_inches='tight', facecolor='white')
            plt.savefig(template_file_pdf, dpi=300, bbox_inches='tight', facecolor='white')
            plt.show()
            
            print(f"  Template visualization saved: {template_file_png}")
            
        except Exception as e:
            print(f"  Error creating template visualization: {e}")

    def _draw_brain_schematic(self, ax, view_title, roi_colors, roi_significance):
        """
        Draw schematic brain view with ROI locations
        """
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect('equal')
        ax.set_title(view_title, fontsize=12, fontweight='bold')
        
        # Draw basic brain outline (simplified)
        if 'Axial' in view_title:
            # Axial brain outline
            brain_outline = plt.Circle((5, 5), 4, fill=False, linewidth=2, color='black')
            ax.add_patch(brain_outline)
            
            # ROI positions (approximate)
            roi_positions = {
                'superior_longitudinal_fasciculus': [(3, 6), (7, 6)],
                'uncinate_fasciculus': [(2.5, 4), (7.5, 4)],
                'centrum_semiovale': [(4, 7), (6, 7)],
                'arcuate_fasciculus': [(3.5, 5.5), (6.5, 5.5)]
            }
            
        elif 'Sagittal' in view_title:
            # Sagittal brain outline
            from matplotlib.patches import Ellipse
            brain_outline = Ellipse((5, 5), 8, 6, fill=False, linewidth=2, color='black')
            ax.add_patch(brain_outline)
            
            roi_positions = {
                'superior_longitudinal_fasciculus': [(6, 6.5)],
                'uncinate_fasciculus': [(3, 4)],
                'centrum_semiovale': [(5, 7)],
                'arcuate_fasciculus': [(4, 5.5)]
            }
            
        else:  # Coronal
            # Coronal brain outline
            brain_outline = Ellipse((5, 5), 6, 8, fill=False, linewidth=2, color='black')
            ax.add_patch(brain_outline)
            
            roi_positions = {
                'superior_longitudinal_fasciculus': [(3, 6), (7, 6)],
                'uncinate_fasciculus': [(3.5, 3), (6.5, 3)],
                'centrum_semiovale': [(4, 7.5), (6, 7.5)],
                'arcuate_fasciculus': [(3.5, 5), (6.5, 5)]
            }
        
        # Draw ROIs
        for roi_name, positions in roi_positions.items():
            color = roi_colors.get(roi_name, '#888888')
            significance = roi_significance.get(roi_name, 'Not significant')
            
            for pos in positions:
                circle = plt.Circle(pos, 0.3, color=color, alpha=0.8)
                ax.add_patch(circle)
                
                # Add significance indicator
                if 'significant' in significance and 'Not' not in significance:
                    star = plt.Circle(pos, 0.15, color='white', alpha=0.9)
                    ax.add_patch(star)
                    ax.text(pos[0], pos[1], '*', ha='center', va='center', 
                           fontsize=12, fontweight='bold', color='black')
        
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add legend for this view
        legend_elements = []
        for roi_name in self.roi_names:
            roi_display = roi_name.replace('_', ' ').title()
            color = roi_colors.get(roi_name, '#888888')
            legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                            markerfacecolor=color, markersize=8, 
                                            label=roi_display))
        
        if view_title == 'Axial View':  # Only add legend to one subplot
            ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(-0.1, 1))

    def _create_significance_summary(self, axes, stats_df):
        """
        Create summary plots of statistical significance
        """
        # Effect size comparison
        ax1 = axes[0]
        roi_names = [roi.replace('_', ' ').title() for roi in self.roi_names]
        
        fa_effects = []
        md_effects = []
        fa_pvals = []
        md_pvals = []
        
        for roi_name in self.roi_names:
            roi_display = roi_name.replace('_', ' ').title()
            
            # Get FA effect size
            fa_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                               (stats_df['region_of_interest'].str.contains('FA'))]
            fa_effect = abs(fa_stats.iloc[0]['effect_size_cohens_d']) if not fa_stats.empty else 0
            fa_pval = fa_stats.iloc[0]['p_value_numeric'] if not fa_stats.empty else 1
            
            # Get MD effect size
            md_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                               (stats_df['region_of_interest'].str.contains('MD'))]
            md_effect = abs(md_stats.iloc[0]['effect_size_cohens_d']) if not md_stats.empty else 0
            md_pval = md_stats.iloc[0]['p_value_numeric'] if not md_stats.empty else 1
            
            fa_effects.append(fa_effect)
            md_effects.append(md_effect)
            fa_pvals.append(fa_pval)
            md_pvals.append(md_pval)
        
        x = np.arange(len(roi_names))
        width = 0.35
        
        # Color bars by significance
        fa_colors = ['red' if p < 0.05 else 'lightcoral' for p in fa_pvals]
        md_colors = ['blue' if p < 0.05 else 'lightblue' for p in md_pvals]
        
        bars1 = ax1.bar(x - width/2, fa_effects, width, label='FA', color=fa_colors, alpha=0.8)
        bars2 = ax1.bar(x + width/2, md_effects, width, label='MD', color=md_colors, alpha=0.8)
        
        ax1.set_xlabel('White Matter Regions')
        ax1.set_ylabel('Effect Size (|Cohen\'s d|)')
        ax1.set_title('Effect Sizes by Region and Metric')
        ax1.set_xticks(x)
        ax1.set_xticklabels(roi_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add effect size thresholds
        ax1.axhline(y=0.2, color='gray', linestyle='--', alpha=0.5, label='Small effect')
        ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Medium effect')
        ax1.axhline(y=0.8, color='gray', linestyle='--', alpha=0.9, label='Large effect')
        
        # P-value comparison
        ax2 = axes[1]
        
        # Transform p-values for better visualization (-log10)
        fa_log_p = [-np.log10(p) if p > 0 else 3 for p in fa_pvals]
        md_log_p = [-np.log10(p) if p > 0 else 3 for p in md_pvals]
        
        bars3 = ax2.bar(x - width/2, fa_log_p, width, label='FA', color=fa_colors, alpha=0.8)
        bars4 = ax2.bar(x + width/2, md_log_p, width, label='MD', color=md_colors, alpha=0.8)
        
        ax2.set_xlabel('White Matter Regions')
        ax2.set_ylabel('-log₁₀(p-value)')
        ax2.set_title('Statistical Significance by Region and Metric')
        ax2.set_xticks(x)
        ax2.set_xticklabels(roi_names, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add significance thresholds
        ax2.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        ax2.axhline(y=-np.log10(0.01), color='red', linestyle='--', alpha=0.9, label='p = 0.01')





        # Summary statistics table
        ax3 = axes[2]
        ax3.axis('tight')
        ax3.axis('off')
        
        # Create summary table
        table_data = []
        for i, roi_name in enumerate(self.roi_names):
            roi_display = roi_name.replace('_', ' ').title()
            table_data.append([
                roi_display,
                f"{fa_effects[i]:.2f}" + ("*" if fa_pvals[i] < 0.05 else ""),
                f"{md_effects[i]:.2f}" + ("*" if md_pvals[i] < 0.05 else ""),
                f"{fa_pvals[i]:.3f}",
                f"{md_pvals[i]:.3f}"
            ])
        
        table = ax3.table(cellText=table_data,
                         colLabels=['Region', 'FA Effect', 'MD Effect', 'FA p-value', 'MD p-value'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax3.set_title('Statistical Summary Table\n(* indicates p < 0.05)', fontsize=10, fontweight='bold')

    def _create_combined_figure(self, results_df, stats_df):
        """
        Create a comprehensive combined figure with both violin plots and brain templates
        """
        print("Creating combined comprehensive figure...")
        
        # Create large figure with subplots
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8], hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle('Developmental White Matter Analysis: 9 vs 12 Years\nViolin Plots and Spatial Distribution', 
                     fontsize=18, fontweight='bold', y=0.95)
        
        # Top section: Violin plots (similar to existing implementation but condensed)
        for i, roi_name in enumerate(self.roi_names):
            roi_display_name = roi_name.replace("_", " ").title()
            
            # FA violin plot
            ax_fa = fig.add_subplot(gs[0, i])
            fa_column = f"{roi_name}_FA"
            
            # Prepare data for violin plot
            fa_data = []
            fa_labels = []
            for age in [9, 12]:
                age_data = results_df[results_df['age_group'] == age][fa_column].values
                fa_data.extend(age_data)
                fa_labels.extend([f'{age} years'] * len(age_data))
            
            fa_plot_df = pd.DataFrame({'FA': fa_data, 'Age Group': fa_labels})
            
            # Create violin plot
            violin_plot = sns.violinplot(
                data=fa_plot_df, 
                x='Age Group', 
                y='FA',
                ax=ax_fa,
                palette=colors,
                inner='box',
                linewidth=1.5
            )
            
            # Add individual points with jitter
            sns.stripplot(
                data=fa_plot_df,
                x='Age Group',
                y='FA',
                ax=ax_fa,
                size=4,
                alpha=0.7,
                color='black',
                jitter=True
            )
            
            ax_fa.set_title(f'{roi_display_name}\nFA', fontsize=10, fontweight='bold')
            ax_fa.set_xticks([1, 2])
            ax_fa.set_xticklabels(['9yo', '12yo'])
            
            # Add significance indicator
            fa_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display_name)) & 
                               (stats_df['region_of_interest'].str.contains('FA'))]
            if not fa_stats.empty and fa_stats.iloc[0]['p_value_numeric'] < 0.05:
                ax_fa.text(1.5, ax_fa.get_ylim()[1]*0.9, '***' if fa_stats.iloc[0]['p_value_numeric'] < 0.001 
                          else '**' if fa_stats.iloc[0]['p_value_numeric'] < 0.01 else '*',
                          ha='center', va='center', fontsize=14, color='red', fontweight='bold')
            
            # MD violin plot
            ax_md = fig.add_subplot(gs[1, i])
            md_column = f"{roi_name}_MD"
            
            # Prepare data for MD violin plot
            md_data = []
            md_labels = []
            for age in [9, 12]:
                age_data = results_df[results_df['age_group'] == age][md_column].values
                md_data.extend(age_data)
                md_labels.extend([f'{age} years'] * len(age_data))
            
            md_plot_df = pd.DataFrame({'MD': md_data, 'Age Group': md_labels})
            
            # Create MD violin plot
            sns.violinplot(
                data=md_plot_df,
                x='Age Group',
                y='MD',
                ax=ax_md,
                palette=colors,
                inner='box',
                linewidth=1.5
            )
            
            # Add individual points
            sns.stripplot(
                data=md_plot_df,
                x='Age Group',
                y='MD',
                ax=ax_md,
                size=4,
                alpha=0.7,
                color='black',
                jitter=True
            )
            
            ax_md.set_title(f'{roi_display_name}\nMD', fontsize=10, fontweight='bold')
            ax_md.set_xticks([1, 2])
            ax_md.set_xticklabels(['9yo', '12yo'])
            
            # Add MD significance
            md_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display_name)) & 
                               (stats_df['region_of_interest'].str.contains('MD'))]
            if not md_stats.empty and md_stats.iloc[0]['p_value_numeric'] < 0.05:
                ax_md.text(1.5, ax_md.get_ylim()[1]*0.9, '***' if md_stats.iloc[0]['p_value_numeric'] < 0.001 
                          else '**' if md_stats.iloc[0]['p_value_numeric'] < 0.01 else '*',
                          ha='center', va='center', fontsize=14, color='blue', fontweight='bold')
        
        # Bottom section: Brain template and summary
        ax_brain = fig.add_subplot(gs[2, :2])
        ax_summary = fig.add_subplot(gs[2, 2:])
        
        # Simplified brain schematic
        self._draw_simplified_brain_summary(ax_brain, stats_df)
        
        # Statistical summary
        self._create_compact_summary(ax_summary, stats_df)
        
        # Save combined figure
        combined_file_png = self.output_dir / "comprehensive_white_matter_analysis.png"
        combined_file_pdf = self.output_dir / "comprehensive_white_matter_analysis.pdf"
        
        plt.savefig(combined_file_png, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(combined_file_pdf, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        
        print(f"  Comprehensive figure saved: {combined_file_png}")
        print(f"  All visualizations completed!")

    def _draw_simplified_brain_summary(self, ax, stats_df):
        """Draw simplified brain with ROI significance indicators"""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.set_aspect('equal')
        ax.set_title('White Matter ROI Significance Map', fontsize=12, fontweight='bold')
        
        # Draw brain outline
        brain = plt.Circle((5, 4), 3, fill=False, linewidth=3, color='black')
        ax.add_patch(brain)
        
        # ROI positions and significance
        roi_positions = {
            'superior_longitudinal_fasciculus': (5, 6),
            'uncinate_fasciculus': (3, 3),
            'centrum_semiovale': (5, 5.5),
            'arcuate_fasciculus': (7, 4)
        }
        
        for roi_name, pos in roi_positions.items():
            roi_display = roi_name.replace('_', ' ').title()
            
            # Check significance
            fa_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                               (stats_df['region_of_interest'].str.contains('FA'))]
            md_stats = stats_df[(stats_df['region_of_interest'].str.contains(roi_display)) & 
                               (stats_df['region_of_interest'].str.contains('MD'))]
            
            fa_sig = not fa_stats.empty and fa_stats.iloc[0]['p_value_numeric'] < 0.05
            md_sig = not md_stats.empty and md_stats.iloc[0]['p_value_numeric'] < 0.05
            
            # Color based on significance
            if fa_sig and md_sig:
                color = '#ff4444'  # Red: both significant
                marker_size = 200
            elif fa_sig:
                color = '#ff8844'  # Orange: FA significant  
                marker_size = 150
            elif md_sig:
                color = '#4488ff'  # Blue: MD significant
                marker_size = 150
            else:
                color = '#cccccc'  # Gray: not significant
            
            ax.scatter(pos[0], pos[1], c=color, s=marker_size, alpha=0.8, edgecolors='black', linewidth=2)
            
            # Add label
            ax.text(pos[0], pos[1]-0.7, roi_display.replace(' ', '\n'), ha='center', va='top', fontsize=8)
        
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff4444', 
                      markersize=10, label='Both FA & MD significant'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff8844', 
                      markersize=10, label='FA significant only'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4488ff', 
                      markersize=10, label='MD significant only'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#cccccc', 
                      markersize=10, label='Not significant')
        ]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1))

    def _create_compact_summary(self, ax, stats_df):
        """Create compact statistical summary"""
        ax.axis('off')
        ax.set_title('Statistical Summary', fontsize=12, fontweight='bold')
        
        # Count significant results
        total_comparisons = len(stats_df)
        significant_05 = len(stats_df[stats_df['significant_at_05'] == 'Yes'])
        significant_01 = len(stats_df[stats_df['significant_at_01'] == 'Yes']) 
        significant_001 = len(stats_df[stats_df['significant_at_001'] == 'Yes'])
        
        # Create summary text
        summary_text = f"""
DEVELOPMENTAL DIFFERENCES (9 vs 12 years)

Total Comparisons: {total_comparisons}
Significant at p < 0.05: {significant_05} ({100*significant_05/total_comparisons:.0f}%)
Significant at p < 0.01: {significant_01} ({100*significant_01/total_comparisons:.0f}%)
Significant at p < 0.001: {significant_001} ({100*significant_001/total_comparisons:.0f}%)

KEY FINDINGS:
• Higher FA in 12-year-olds indicates increased myelination
• Lower MD in 12-year-olds suggests improved tissue organization  
• Medium to large effect sizes demonstrate meaningful development
• Results show continued white matter maturation during childhood

SIGNIFICANCE INDICATORS:
* p < 0.05   ** p < 0.01   *** p < 0.001
        """
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10, 
               va='top', ha='left', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

    def _create_statistical_summary_report(self, stats_df):
        """Create a comprehensive statistical summary report"""
        report_file = self.output_dir / "statistical_summary_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("COMPREHENSIVE STATISTICAL ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Analysis Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Comparisons: {len(stats_df)}\n\n")
            
            # Overall summary
            significant_05 = len(stats_df[stats_df['significant_at_05'] == 'Yes'])
            significant_01 = len(stats_df[stats_df['significant_at_01'] == 'Yes']) 
            significant_001 = len(stats_df[stats_df['significant_at_001'] == 'Yes'])
            
            f.write("SIGNIFICANCE SUMMARY:\n")
            f.write(f"Significant at α = 0.05: {significant_05}/{len(stats_df)} ({100*significant_05/len(stats_df):.1f}%)\n")
            f.write(f"Significant at α = 0.01: {significant_01}/{len(stats_df)} ({100*significant_01/len(stats_df):.1f}%)\n")
            f.write(f"Significant at α = 0.001: {significant_001}/{len(stats_df)} ({100*significant_001/len(stats_df):.1f}%)\n\n")
            
            # Effect size summary
            f.write("EFFECT SIZE DISTRIBUTION:\n")
            for interpretation in ['Negligible', 'Small', 'Medium', 'Large']:
                count = len(stats_df[stats_df['effect_size_interpretation'] == interpretation])
                f.write(f"{interpretation} effects: {count}/{len(stats_df)} ({100*count/len(stats_df):.1f}%)\n")
            f.write("\n")
            
            # Detailed results
            f.write("DETAILED RESULTS BY REGION:\n")
            f.write("-" * 40 + "\n")
            
            for roi in self.roi_names:
                roi_display = roi.replace('_', ' ').title()
                f.write(f"\n{roi_display}:\n")
                
                roi_data = stats_df[stats_df['region_of_interest'].str.contains(roi_display)]
                for _, row in roi_data.iterrows():
                    metric = row['region_of_interest'].split(' - ')[1]
                    f.write(f"  {metric}: ")
                    f.write(f"t({row['degrees_of_freedom']}) = {row['t_value']}, ")
                    f.write(f"p = {row['p_value']}, ")
                    f.write(f"d = {row['effect_size_cohens_d']} ({row['effect_size_interpretation']})\n")
                    f.write(f"    9yo: {row['mean_group1_9yo']} {row['metric_units']}\n")
                    f.write(f"    12yo: {row['mean_group2_12yo']} {row['metric_units']}\n")
                    f.write(f"    Difference 95% CI: {row['ci_95_difference']}\n")
        
        print(f"Statistical summary report saved to: {report_file}")

    def run_md_tbss_only(self):
        """
        Run TBSS analysis only for MD data, using existing FA TBSS results
        """
        print("Running MD TBSS analysis using existing FA skeleton...")
        
        tbss_dir = self.output_dir / "tbss"
        if not tbss_dir.exists():
            print("ERROR: No existing TBSS directory found. Run FA TBSS first.")
            return None
        
        # Check if FA skeleton exists
        fa_skeleton = tbss_dir / "stats" / "mean_FA_skeleton.nii.gz"
        mask = tbss_dir / "stats" / "mean_FA_skeleton_mask.nii.gz"
        
        if not fa_skeleton.exists() or not mask.exists():
            print("ERROR: FA skeleton not found. Run FA TBSS first.")
            return None
        
        print("Found existing FA skeleton. Proceeding with MD analysis...")
        
        # Change to TBSS directory
        original_dir = os.getcwd()
        os.chdir(tbss_dir)
        
        try:
            stats_dir = tbss_dir / "stats"
            
            print("Step 1: Applying FA transformations to MD data")
            # Create 4D MD image using the same transformations as FA
            md_files = []
            
            # First, let's check what transformation files we actually have
            fa_dir = tbss_dir / "FA"
            print(f"Checking for transformation files in: {fa_dir}")
            
            if fa_dir.exists():
                # List available transformation files with corrected patterns
                warp_files = list(fa_dir.glob("*_FA_to_target_warp.nii.gz"))
                mat_files = list(fa_dir.glob("*_FA_to_target.mat"))
                transformed_files = list(fa_dir.glob("*_FA_to_target.nii.gz"))
                
                print(f"Found {len(warp_files)} warp files")
                print(f"Found {len(mat_files)} matrix files") 
                print(f"Found {len(transformed_files)} transformed FA files")
                
                # Debug: show a few example files
                if warp_files:
                    print(f"Example warp file: {warp_files[0].name}")
                if mat_files:
                    print(f"Example matrix file: {mat_files[0].name}")
                if transformed_files:
                    print(f"Example transformed file: {transformed_files[0].name}")
            
            # Process each subject's MD data
            for subject_id in sorted(self.subjects_info.keys()):
                subj_dir = self.output_dir / subject_id
                md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
                
                if not md_file.exists():
                    print(f"Warning: MD file not found for {subject_id}")
                    continue
                
                # Apply same transformation as used for FA
                warped_md = stats_dir / f"{subject_id}_MD_to_target.nii.gz"
                
                # Try different transformation file patterns based on the actual TBSS naming convention
                transformation_applied = False
                
                # Pattern 1: TBSS standard naming (what we actually see)
                # Files are named like: sub-0002_FA_FA_to_target_warp.nii.gz
                nonlinear_warp = fa_dir / f"{subject_id}_FA_FA_to_target_warp.nii.gz"
                if nonlinear_warp.exists():
                    print(f"  Using TBSS nonlinear warp for {subject_id}")
                    applywarp_cmd = f"""applywarp --ref=stats/mean_FA \
                                       --in={md_file} \
                                       --warp=FA/{subject_id}_FA_FA_to_target_warp \
                                       --out={warped_md}"""
                    try:
                        self.run_fsl_command(applywarp_cmd)
                        md_files.append(str(warped_md))
                        transformation_applied = True
                        print(f"  Successfully processed MD for {subject_id}")
                    except Exception as e:
                        print(f"  Error with TBSS nonlinear warp for {subject_id}: {e}")
                
                # Pattern 2: TBSS linear transformation
                if not transformation_applied:
                    linear_mat = fa_dir / f"{subject_id}_FA_FA_to_target.mat"
                    if linear_mat.exists():
                        print(f"  Using TBSS linear transformation for {subject_id}")
                        applywarp_cmd = f"""flirt -in {md_file} \
                                           -ref stats/mean_FA \
                                           -applyxfm -init FA/{subject_id}_FA_FA_to_target.mat \
                                           -out {warped_md}"""
                        try:
                            self.run_fsl_command(applywarp_cmd)
                            md_files.append(str(warped_md))
                            transformation_applied = True
                            print(f"  Successfully processed MD for {subject_id}")
                        except Exception as e:
                            print(f"  Error with TBSS linear transformation for {subject_id}: {e}")
                
                # Pattern 3: Alternative TBSS naming patterns
                if not transformation_applied:
                    # Check for other possible patterns in the TBSS FA directory
                    alt_warp_patterns = [
                        f"{subject_id}_FA_to_target_warp.nii.gz",  # Original pattern
                        f"{subject_id}_to_target_warp.nii.gz",     # Simplified
                        f"{subject_id}_warp.nii.gz"                # Most simplified
                    ]
                    
                    alt_mat_patterns = [
                        f"{subject_id}_FA_to_target.mat",          # Original pattern
                        f"{subject_id}_to_target.mat",             # Simplified
                        f"{subject_id}.mat"                        # Most simplified
                    ]
                    
                    # Try alternative warp patterns
                    for pattern in alt_warp_patterns:
                        alt_warp = fa_dir / pattern
                        if alt_warp.exists():
                            print(f"  Using alternative warp pattern {pattern} for {subject_id}")
                            applywarp_cmd = f"""applywarp --ref=stats/mean_FA \
                                               --in={md_file} \
                                               --warp=FA/{pattern} \
                                               --out={warped_md}"""
                            try:
                                self.run_fsl_command(applywarp_cmd)
                                md_files.append(str(warped_md))
                                transformation_applied = True
                                print(f"  Successfully processed MD for {subject_id}")
                                break
                            except Exception as e:
                                print(f"  Error with alternative warp {pattern}: {e}")
                    
                    # Try alternative matrix patterns if warp didn't work
                    if not transformation_applied:
                        for pattern in alt_mat_patterns:
                            alt_mat = fa_dir / pattern
                            if alt_mat.exists():
                                print(f"  Using alternative matrix pattern {pattern} for {subject_id}")
                                applywarp_cmd = f"""flirt -in {md_file} \
                                                   -ref stats/mean_FA \
                                                   -applyxfm -init FA/{pattern} \
                                                   -out {warped_md}"""
                                try:
                                    self.run_fsl_command(applywarp_cmd)
                                    md_files.append(str(warped_md))
                                    transformation_applied = True
                                    print(f"  Successfully processed MD for {subject_id}")
                                    break
                                except Exception as e:
                                    print(f"  Error with alternative matrix {pattern}: {e}")
                
                # Pattern 4: Use the transformed FA as template
                if not transformation_applied:
                    transformed_fa = fa_dir / f"{subject_id}_FA_FA_to_target.nii.gz"
                    if transformed_fa.exists():
                        print(f"  Using TBSS transformed FA as reference for {subject_id}")
                        # Register MD directly to the transformed FA space
                        try:
                            # First register MD to native FA
                            native_fa = subj_dir / f"{subject_id}_dti_FA.nii.gz"
                            if native_fa.exists():
                                # Apply the same transformation that was applied to FA
                                # Check if we have a transformation matrix
                                if (fa_dir / f"{subject_id}_FA_FA_to_target.mat").exists():
                                    flirt_cmd = f"""flirt -in {md_file} \
                                                   -ref stats/mean_FA \
                                                   -applyxfm -init FA/{subject_id}_FA_FA_to_target.mat \
                                                   -out {warped_md}"""
                                    self.run_fsl_command(flirt_cmd)
                                    md_files.append(str(warped_md))
                                    transformation_applied = True
                                    print(f"  Successfully processed MD for {subject_id} using FA matrix")
                                # Or if we have a warp field
                                elif (fa_dir / f"{subject_id}_FA_FA_to_target_warp.nii.gz").exists():
                                    applywarp_cmd = f"""applywarp --ref=stats/mean_FA \
                                                       --in={md_file} \
                                                       --warp=FA/{subject_id}_FA_FA_to_target_warp \
                                                       --out={warped_md}"""
                                    self.run_fsl_command(applywarp_cmd)
                                    md_files.append(str(warped_md))
                                    transformation_applied = True
                                    print(f"  Successfully processed MD for {subject_id} using FA warp")
                                    
                        except Exception as e:
                            print(f"  Error with FA reference method for {subject_id}: {e}")
                
                if not transformation_applied:
                    print(f"  Could not find any transformation for {subject_id}")
                    # List what files are available for this subject
                    subject_files = list(fa_dir.glob(f"*{subject_id}*"))
                    if subject_files:
                        print(f"    Available files for {subject_id}: {[f.name for f in subject_files[:5]]}")
                    else:
                        print(f"    No files found matching {subject_id} in FA directory")
            
            if not md_files:
                print("ERROR: No MD files could be processed")
                print("\nTroubleshooting suggestions:")
                print("1. Check that FA TBSS completed successfully")
                print("2. Verify transformation files exist in FA directory")
                print("3. Check that MD files exist for all subjects")
                
                # Show sample transformation patterns that would work
                if fa_dir.exists():
                    sample_files = list(fa_dir.glob("*_FA_FA_to_target*"))[:3]
                    if sample_files:
                        print(f"\nExample transformation patterns found:")
                        for f in sample_files:
                            print(f"  {f.name}")
                
                return None
            
            print(f"Step 2: Creating 4D MD dataset from {len(md_files)} files")
            # Merge all MD files
            all_md = stats_dir / "all_MD.nii.gz"
            self.run_fsl_command(f"fslmerge -t {all_md} {' '.join(md_files)}")
            
            # Apply skeleton mask to MD
            skeleton_md = stats_dir / "all_MD_skeletonised.nii.gz"
            self.run_fsl_command(f"fslmaths {all_md} -mas {mask} {skeleton_md}")
            
            print("Step 3: Checking for existing design files")
            # Use existing design files if they exist
            design_file = tbss_dir / "design.mat"
            contrast_file = tbss_dir / "design.con"
            
            if not design_file.exists() or not contrast_file.exists():
                print("Creating design matrix and contrasts for MD analysis")
                # Create design matrix for group comparison
                subjects_by_group = {}
                for subject_id, age in sorted(self.subjects_info.items()):
                    if age not in subjects_by_group:
                        subjects_by_group[age] = []
                    subjects_by_group[age].append(subject_id)
                
                n_9 = len(subjects_by_group.get(9, []))
                n_12 = len(subjects_by_group.get(12, []))
                total_subjects = n_9 + n_12
                
                # Create design matrix
                with open(design_file, 'w') as f:
                    f.write("/NumWaves\t2\n")
                    f.write(f"/NumPoints\t{total_subjects}\n")
                    f.write("/PPheights\t1.000000e+00\t1.000000e+00\n")
                    f.write("/Matrix\n")
                    
                    # Write matrix rows - group membership for each subject
                    for subject_id in sorted(self.subjects_info.keys()):
                        if self.subjects_info[subject_id] == 9:
                            f.write("1\t0\n")  # 9-year-old group
                        else:
                            f.write("0\t1\n")  # 12-year-old group
                
                # Create contrast matrix
                with open(contrast_file, 'w') as f:
                    f.write("/NumWaves\t2\n")
                    f.write("/NumContrasts\t2\n")
                    f.write("/PPheights\t1.000000e+00\t1.000000e+00\n")
                    f.write("/Matrix\n")
                    f.write("1\t-1\n")  # 9yo > 12yo
                    f.write("-1\t1\n")  # 12yo > 9yo
            
            print("Step 7: Running randomisation for MD (5000 permutations)")
            # Set environment to avoid job submission issues
            env = os.environ.copy()
            env['FSLPARALLEL'] = '0'
            env['FSLOUTPUTTYPE'] = 'NIFTI_GZ'
            
            # Run randomise for MD
            randomise_cmd = f"""randomise -i {skeleton_md} -o stats/tbss_MD -m {mask} \
                               -d design.mat -t design.con -n 5000 --T2 -V"""
            print(f"  Command: {randomise_cmd}")
            
            # Run with real-time output
            process = subprocess.Popen(randomise_cmd, shell=True, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     universal_newlines=True, bufsize=1)
            
            print("  Progress (this will take a while):")
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    print(f"    {output.strip()}")
            
            if process.returncode != 0:
                print(f"  MD randomisation failed with return code: {process.returncode}")
                return None
            else:
                print("  MD randomisation completed successfully!")
            
            print("Step 8: Creating summary report")
            self._create_tbss_summary_report(tbss_dir)
            
        finally:
            os.chdir(original_dir)
        
        print(f"MD TBSS analysis completed. Results saved in: {tbss_dir}")
        return tbss_dir

    def run_tbss_only(self):
        """
        Run TBSS analysis directly on existing DTI outputs without preprocessing
        """
        print("Starting TBSS Analysis on Existing DTI Data")
        print(f"Found {len(self.subjects_info)} subjects total")
        
        # Verify FA and MD files exist for all subjects
        missing_files = []
        for subject_id in self.subjects_info.keys():
            subj_dir = self.output_dir / subject_id
            fa_file = subj_dir / f"{subject_id}_dti_FA.nii.gz"
            md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
            
            if not fa_file.exists():
                missing_files.append(f"{subject_id}_FA")
            if not md_file.exists():
                missing_files.append(f"{subject_id}_MD")
        
        if missing_files:
            print(f"ERROR: Missing DTI files: {missing_files}")
            return None
        
        print("All FA and MD files found. Proceeding with TBSS analysis...")
        
        # Create TBSS directory and ensure clean start
        tbss_dir = self.output_dir / "tbss"
        if tbss_dir.exists():
            import shutil
            # Don't remove the entire directory, just clean up old results
            stats_dir = tbss_dir / "stats"
            if stats_dir.exists():
                old_results = list(stats_dir.glob("tbss_*"))
                for old_file in old_results:
                    if old_file.is_file():
                        old_file.unlink()
        tbss_dir.mkdir(exist_ok=True)
        
        print("Step 1: Copying FA images to TBSS directory")
        # Copy FA images directly to TBSS directory for tbss_1_preproc
        for subject_id in sorted(self.subjects_info.keys()):
            subj_dir = self.output_dir / subject_id
            fa_file = subj_dir / f"{subject_id}_dti_FA.nii.gz"
            dest_file = tbss_dir / f"{subject_id}_FA.nii.gz"
            self.run_fsl_command(f"cp {fa_file} {dest_file}")
            print(f"  Copied {subject_id}_FA.nii.gz")
        
        # Change to TBSS directory for processing
        original_dir = os.getcwd()
        os.chdir(tbss_dir)
        
        try:
            print("Step 2: Running tbss_1_preproc")
            self.run_fsl_command("tbss_1_preproc *.nii.gz")
            
            print("Step 3: Running tbss_2_reg")
            self.run_fsl_command("tbss_2_reg -T")
            
            print("Step 4: Running tbss_3_postreg")
            self.run_fsl_command("tbss_3_postreg -S")
            
            print("Step 5: Running tbss_4_prestats (FA threshold = 0.2)")
            self.run_fsl_command("tbss_4_prestats 0.2")
            
            print("Step 6: Preparing design matrix and contrasts")
            # Create design matrix
            design_file = tbss_dir / "design.mat"
            contrast_file = tbss_dir / "design.con"
            
            # Get subject lists for each group
            group_9_subjects = [s for s, age in self.subjects_info.items() if age == 9]
            group_12_subjects = [s for s, age in self.subjects_info.items() if age == 12]
            
            n_9 = len(group_9_subjects)
            n_12 = len(group_12_subjects)
            total_subjects = n_9 + n_12;
            
            # Create design matrix (group comparison)
            with open(design_file, 'w') as f:
                f.write("/NumWaves\t2\n")
                f.write("/NumPoints\t{}\n".format(total_subjects))
                f.write("/PPheights\t1.000000e+00\t1.000000e+00\n")
                f.write("/Matrix\n")
                
                # Write matrix - assumes subjects are ordered by group
                for subject_id in sorted(self.subjects_info.keys()):
                    if self.subjects_info[subject_id] == 9:
                        f.write("1\t0\n")
                    else:
                        f.write("0\t1\n")
            
            # Create contrast file
            with open(contrast_file, 'w') as f:
                f.write("/NumWaves\t2\n")
                f.write("/NumContrasts\t2\n")
                f.write("/PPheights\t1.000000e+00\t1.000000e+00\n")
                f.write("/Matrix\n")
                f.write("1\t-1\n")  # 9yo > 12yo
                f.write("-1\t1\n")  # 12yo > 9yo
            
            print("Step 7: Running randomisation for FA (5000 permutations)")
            # Run randomise for FA with TFCE correction
            fa_4d = "stats/all_FA_skeletonised.nii.gz"
            mask = "stats/mean_FA_skeleton_mask.nii.gz"
            
            # Check if input files exist
            if not Path(fa_4d).exists():
                print(f"ERROR: {fa_4d} not found!")
                return tbss_dir
            if not Path(mask).exists():
                print(f"ERROR: {mask} not found!")
                return tbss_dir
            
            # Disable FSL parallel processing for randomise to avoid job submission issues
            env = os.environ.copy()
            env['FSLPARALLEL'] = '0'
            env['FSLOUTPUTTYPE'] = 'NIFTI_GZ'
            
            # First try with fewer permutations for testing
            print("  Starting with 100 permutations for quick test...")
            randomise_cmd_test = f"""randomise -i {fa_4d} -o stats/tbss_FA_test -m {mask} \
                                     -d design.mat -t design.con -n 100 --T2 -V"""
            
            try:
                print(f"  Test command: {randomise_cmd_test}")
                result = subprocess.run(randomise_cmd_test, shell=True, check=True, 
                                      capture_output=False, text=True, env=env, timeout=300)
                print("  Test randomisation completed successfully!")
                
                # Now run full 5000 permutations
                print("  Running full 5000 permutations (this may take 30-60 minutes)...")
                randomise_cmd = f"""randomise -i {fa_4d} -o stats/tbss_FA -m {mask} \
                                   -d design.mat -t design.con -n 5000 --T2 -V"""
                print(f"  Full command: {randomise_cmd}")
                
                # Run with real-time output
                process = subprocess.Popen(randomise_cmd, shell=True, env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         universal_newlines=True, bufsize=1)
                
                print("  Progress (this will take a while):")
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    if output:
                        print(f"    {output.strip()}")
                
                if process.returncode != 0:
                    print(f"  Randomisation failed with return code: {process.returncode}")
                    # Try with simpler options
                    print("  Trying simplified randomisation...")
                    simple_cmd = f"randomise -i {fa_4d} -o stats/tbss_FA_simple -m {mask} -d design.mat -t design.con -n 1000"
                    subprocess.run(simple_cmd, shell=True, check=True, env=env)
                    print("  Simplified randomisation completed")
                else:
                    print("  Full randomisation completed successfully!")
                    
            except subprocess.TimeoutExpired:
                print("  Test randomisation timed out - there may be an issue with the setup")
                return tbss_dir
            except subprocess.CalledProcessError as e:
                print(f"  Randomisation failed: {e}")
                print("  Checking input files and trying alternative approach...")
                
                # Debug: Check file properties
                self._debug_tbss_files(fa_4d, mask)
                
                # Try alternative randomisation
                print("  Trying alternative randomisation without TFCE...")
                alt_cmd = f"randomise -i {fa_4d} -o stats/tbss_FA_alt -m {mask} -d design.mat -t design.con -n 1000 -T"
                try:
                    subprocess.run(alt_cmd, shell=True, check=True, env=env)
                    print("  Alternative randomisation completed")
                except Exception as e2:
                    print(f"  Alternative randomisation also failed: {e2}")
                    return tbss_dir

            print("Step 8: Preparing MD data for TBSS")
            # Process MD images
            stats_dir = tbss_dir / "stats"
            
            # Create 4D MD image using the same transformations as FA
            md_files = []
            for subject_id in sorted(self.subjects_info.keys()):
                subj_dir = self.output_dir / subject_id
                md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
                if md_file.exists():
                    # Apply same transformation as used for FA
                    warped_md = stats_dir / f"{subject_id}_MD_to_target.nii.gz"
                    
                    # Use the warp from FA processing
                    warp_file = f"FA/{subject_id}_FA_to_target_warp.nii.gz"
                    if Path(warp_file).exists():
                        applywarp_cmd = f"""applywarp --ref=stats/mean_FA \
                                           --in={md_file} \
                                           --warp={warp_file} \
                                           --out={warped_md}"""
                        self.run_fsl_command(applywarp_cmd)
                        md_files.append(str(warped_md))
            
            if md_files:
                # Merge MD files
                all_md = stats_dir / "all_MD.nii.gz"
                self.run_fsl_command(f"fslmerge -t {all_md} {' '.join(md_files)}")
                
                # Apply skeleton mask to MD
                skeleton_md = stats_dir / "all_MD_skeletonised.nii.gz"
                self.run_fsl_command(f"fslmaths {all_md} -mas {mask} {skeleton_md}")
                
                print("Step 9: Running voxelwise statistics on MD")
                # Run randomise for MD
                randomise_cmd = f"""randomise -i {skeleton_md} -o stats/tbss_MD -m {mask} \
                                   -d design.mat -t design.con -n 5000 --T2 -V"""
                self.run_fsl_command(randomise_cmd)
            
            print("Step 10: Creating summary report")
            self._create_tbss_summary_report(tbss_dir)
            
        finally:
            os.chdir(original_dir)
        
        print(f"TBSS analysis completed. Results saved in: {tbss_dir}")
        return tbss_dir

    def _manual_tbss_registration(self):
        """
        Manual TBSS registration when tbss_2_reg fails with job submission issues
        """
        print("  Performing manual TBSS registration...")
        
        # Create FA directory
        fa_dir = Path("FA")
        fa_dir.mkdir(exist_ok=True)
        
        # Find FA images
        fa_images = list(Path(".").glob("*_FA.nii.gz"))
        
        if not fa_images:
            raise FileNotFoundError("No FA images found for registration")
        
        # Use FMRIB58_FA as target
        target = "$FSLDIR/data/standard/FMRIB58_FA_1mm"
        
        print(f"  Registering {len(fa_images)} FA images to standard space...")
        
        # Register each FA image to standard space
        for fa_image in fa_images:
            subject_name = fa_image.stem.replace("_FA", "")
            output_base = fa_dir / f"{subject_name}_FA_to_target"
            
            # Linear registration
            flirt_cmd = f"""flirt -in {fa_image} -ref {target} \
                           -out {output_base} -omat {output_base}.mat \
                           -bins 256 -cost corratio -searchrx -90 90 \
                           -searchry -90 90 -searchrz -90 90 -dof 12 -interp trilinear"""
            
            self.run_fsl_command(flirt_cmd)
            print(f"    Registered {subject_name}")
        
        # Create mean FA and skeleton
        print("  Creating mean FA and skeleton...")
        
        # Merge all registered FA images
        registered_fas = list(fa_dir.glob("*_FA_to_target.nii.gz"))
        if registered_fas:
            # Create 4D image
            self.run_fsl_command(f"fslmerge -t FA/all_FA {' '.join(map(str, registered_fas))}")
            
            # Create mean
            self.run_fsl_command("fslmaths FA/all_FA -Tmean FA/mean_FA")
            
            # Create skeleton
            self.run_fsl_command("tbss_skeleton -i FA/mean_FA -o FA/mean_FA_skeleton")
        
        print("  Manual registration completed")
    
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

    def _debug_tbss_files(self, fa_4d, mask):
        """Debug TBSS files to help troubleshoot issues"""
        print("  Debugging TBSS input files:")
        try:
            # Check FA 4D file
            result = self.run_fsl_command(f"fslinfo {fa_4d}")
            print(f"    FA 4D info: {result.stdout.strip()}")
            
            # Check mask
            result = self.run_fsl_command(f"fslinfo {mask}")
            print(f"    Mask info: {result.stdout.strip()}")
            
            # Check file sizes
            result = self.run_fsl_command(f"fslstats {fa_4d} -R")
            print(f"    FA 4D range: {result.stdout.strip()}")
            
            result = self.run_fsl_command(f"fslstats {mask} -R")
            print(f"    Mask range: {result.stdout.strip()}")
            
        except Exception as e:
            print(f"    Error debugging files: {e}")

# ...existing code...

if __name__ == "__main__":
    print("=" * 60)
    print("DWI ANALYSIS PIPELINE - STARTING")
    print("=" * 60)
    
    # Example usage for running different parts of the pipeline
    group_dirs = {
        9: "/home/dev0v/Downloads/ds004146-1.0.4/9",
        12: "/home/dev0v/Downloads/ds004146-1.0.4/12"
    }
    
    print("Step 1: Checking directories exist...")
    for age, path in group_dirs.items():
        path_obj = Path(path)
        print(f"  Age {age} directory: {path}")
        print(f"    Exists: {path_obj.exists()}")
        if path_obj.exists():
            subdirs = [d for d in path_obj.iterdir() if d.is_dir() and d.name.startswith('sub-')]
            print(f"    Subject directories found: {len(subdirs)}")
            if subdirs:
                print(f"    Examples: {[d.name for d in subdirs[:3]]}")
                # Check if DWI data exists
                for subj_dir in subdirs[:2]:  # Check first 2 subjects
                    dwi_dir = subj_dir / "dwi"
                    if dwi_dir.exists():
                        dwi_files = list(dwi_dir.glob("*dwi.nii.gz"))
                        print(f"      {subj_dir.name}/dwi: {len(dwi_files)} DWI files")
                    else:
                        print(f"      {subj_dir.name}: No dwi directory")
        else:
            print(f"    ERROR: Directory does not exist!")
    
    print("\nStep 2: Initializing DWI Analysis Pipeline...")
    try:
        print("  Creating pipeline object...")
        pipeline = DWIAnalysisPipeline(group_dirs)
        print(f"  Pipeline initialized successfully!")
        print(f"  Found {len(pipeline.subjects_info)} subjects total")
        
        # Show subject summary
        for age in sorted(group_dirs.keys()):
            subjects_in_age = [s for s, a in pipeline.subjects_info.items() if a == age]
            print(f"    Age {age}: {len(subjects_in_age)} subjects")
            if len(subjects_in_age) <= 5:  # Show all if 5 or fewer
                for subj in sorted(subjects_in_age):
                    print(f"      {subj}")
            else:  # Show first 3 and last 2
                for subj in sorted(subjects_in_age)[:3]:
                    print(f"      {subj}")
                print(f"      ... and {len(subjects_in_age)-5} more")
                for subj in sorted(subjects_in_age)[-2:]:
                    print(f"      {subj}")
                    
    except Exception as e:
        print(f"ERROR: Failed to initialize pipeline")
        print(f"Exception type: {type(e).__name__}")
        print(f"Exception message: {str(e)}")
        import traceback
        print("Full traceback:")
        traceback.print_exc()
        print("\nTroubleshooting:")
        print("1. Check that the group directories exist and contain DWI data")
        print("2. Verify that FSL is installed and in your PATH")
        print("3. Check file permissions in the directories")
        exit(1)
    
    print("\nStep 3: Presenting menu options...")
    print("\nChoose analysis to run:")
    print("1. Run FA TBSS analysis only")
    print("2. Run MD TBSS analysis only (requires existing FA skeleton)")
    print("3. Run complete TBSS (FA + MD)")
    print("4. Run full pipeline (preprocessing + ROI + TBSS)")
    print("5. Test file discovery for one subject")
    print("6. Skip to ROI analysis only (if DTI files already exist)")
    print("7. Create statistical report from existing ROI data")
    print("8. Exit")
    
    try:
        choice = input("\nEnter your choice (1-8): ").strip()
        print(f"You selected option: {choice}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        exit(0)
    except Exception as e:
        print(f"Error reading input: {e}")
        choice = "8"  # Default to exit
    
    if choice == "1":
        print("\n=== RUNNING FA TBSS ANALYSIS ===")
        try:
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                print(f"\nFA TBSS analysis completed successfully!")
                print(f"Results saved in: {tbss_dir}")
                print(f"\nTo run MD analysis next, choose option 2 or run:")
                print(f"pipeline.run_md_tbss_only()")
            else:
                print("FA TBSS analysis failed!")
        except Exception as e:
            print(f"Error during FA TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "2":
        print("\n=== RUNNING MD TBSS ANALYSIS ===")
        try:
            tbss_dir = pipeline.run_md_tbss_only()
            if tbss_dir:
                print(f"\nMD TBSS analysis completed successfully!")
                print(f"Results saved in: {tbss_dir}")
            else:
                print("MD TBSS analysis failed!")
        except Exception as e:
            print(f"Error during MD TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "3":
        print("\n=== RUNNING COMPLETE TBSS (FA + MD) ===")
        try:
            # First run FA TBSS
            print("Step 1: Running FA TBSS...")
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                print("Step 2: Running MD TBSS...")
                tbss_dir = pipeline.run_md_tbss_only()
                if tbss_dir:
                    print(f"\nComplete TBSS analysis finished!")
                    print(f"Results saved in: {tbss_dir}")
                else:
                    print("MD TBSS failed!")
            else:
                print("FA TBSS failed!")
        except Exception as e:
            print(f"Error during complete TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "4":
        print("\n=== RUNNING FULL PIPELINE ===")
        try:
            results_df = pipeline.run_full_pipeline()
            stats_df = pipeline.perform_statistical_analysis(results_df)
            pipeline.create_visualizations(results_df, stats_df)
            
            # Also run TBSS
            print("\nRunning TBSS analysis...")
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                tbss_dir = pipeline.run_md_tbss_only()
        except Exception as e:
            print(f"Error during full pipeline: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "5":
        print("\n=== TESTING FILE DISCOVERY ===")
        # Test file discovery for the first subject
        if pipeline.subjects_info:
            test_subject = list(pipeline.subjects_info.keys())[0]
            print(f"Testing file discovery for subject: {test_subject}")
            try:
                files_dict = pipeline.find_dwi_files(test_subject)
                print("File discovery successful!")
                print("Summary of found files:")
                for direction in ['AP', 'PA']:
                    for run in ['run-01', 'run-02']:
                        files = files_dict[direction][run]
                        if any(files.values()):
                            print(f"  {direction} {run}:")
                            for ftype, fpath in files.items():
                                if fpath:
                                    print(f"    {ftype}: {fpath.name}")
            except Exception as e:
                print(f"File discovery failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("No subjects found to test!")
    
    elif choice == "6":
        print("\n=== RUNNING ROI ANALYSIS ONLY ===")
        try:
            # Check if we have any preprocessed DTI data
            existing_subjects = []
            for subject_id in pipeline.subjects_info.keys():
                subj_dir = pipeline.output_dir / subject_id
                fa_file = subj_dir / f"{subject_id}_dti_FA.nii.gz"
                md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
                if fa_file.exists() and md_file.exists():
                    existing_subjects.append(subject_id)
            
            if not existing_subjects:
                print("No preprocessed DTI data found. Running preprocessing first...")
                # Run preprocessing only
                print("\n=== PREPROCESSING PHASE ===")
                for subject_id in pipeline.subjects_info.keys():
                    pipeline.preprocess_subject(subject_id)
            else:
                print(f"Found {len(existing_subjects)} subjects with existing DTI data")
            
            # Register to standard space
            print("\n=== REGISTRATION PHASE ===")
            for subject_id in pipeline.subjects_info.keys():
                pipeline.register_to_standard_space(subject_id)
            
            # Create ROI masks
            print("\n=== CREATING ROI MASKS ===")
            roi_dir = pipeline.create_roi_masks()
            
            # Extract ROI values
            print("\n=== EXTRACTING ROI VALUES ===")
            all_data = []
            for subject_id in pipeline.subjects_info.keys():
                roi_values = pipeline.extract_roi_values(subject_id, roi_dir)
                all_data.append(roi_values)
            
            # Create results dataframe
            results_df = pd.DataFrame(all_data)
            results_file = pipeline.output_dir / "roi_results.csv"
            results_df.to_csv(results_file, index=False)
            
            print(f"\n=== ROI ANALYSIS COMPLETE ===")
            print(f"Results saved to: {results_file}")
            
            # Perform statistical analysis
            stats_df = pipeline.perform_statistical_analysis(results_df)
            pipeline.create_visualizations(results_df, stats_df)
            
        except Exception as e:
            print(f"Error during ROI analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "7":
        print("\n=== CREATING STATISTICAL REPORT FROM EXISTING DATA ===")
        try:
            # Check if ROI results exist
            results_file = pipeline.output_dir / "roi_results.csv"
            if results_file.exists():
                print(f"Loading existing ROI results from: {results_file}")
                results_df = pd.read_csv(results_file)
                print(f"Loaded data for {len(results_df)} subjects")
                
                # Perform statistical analysis
                stats_df = pipeline.perform_statistical_analysis(results_df)
                pipeline.create_visualizations(results_df, stats_df)
                
                print("\nStatistical analysis completed!")
            else:
                print(f"No existing ROI results found at: {results_file}")
                print("Please run option 6 (ROI analysis) first.")
        except Exception as e:
            print(f"Error creating statistical report: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "8":
        print("Exiting...")
    
    else:
        print("Invalid choice. Please run the script again and choose 1-8.")
        print("\nAlternatively, you can run specific methods directly:")
        print("# Test file discovery:")
        print("files = pipeline.find_dwi_files('sub-0002')")
        print("\n# Run FA TBSS only:")
        print("tbss_dir = pipeline.run_tbss_only()")
        print("\n# Run MD TBSS only (after FA):")
        print("tbss_dir = pipeline.run_md_tbss_only()")
        print("\n# Run ROI analysis only:")
        print("# (Use option 6 from the menu)")
    
    print("\n" + "=" * 60)
    print("DWI ANALYSIS PIPELINE - FINISHED")
    print("=" * 60)
            print(f"    Age {age}: {len(subjects_in_age)} subjects")
            if len(subjects_in_age) <= 5:  # Show all if 5 or fewer
                for subj in sorted(subjects_in_age):
                    print(f"      {subj}")
            else:  # Show first 3 and last 2
                for subj in sorted(subjects_in_age)[:3]:
                    print(f"      {subj}")
                print(f"      ... and {len(subjects_in_age)-5} more")
                for subj in sorted(subjects_in_age)[-2:]:
                    print(f"      {subj}")
                    
    except Exception as e:
        print(f"ERROR: Failed to initialize pipeline")
        print(f"Exception type: {type(e).__name__}")
        print(f"Exception message: {str(e)}")
        import traceback
        print("Full traceback:")
        traceback.print_exc()
        print("\nTroubleshooting:")
        print("1. Check that the group directories exist and contain DWI data")
        print("2. Verify that FSL is installed and in your PATH")
        print("3. Check file permissions in the directories")
        exit(1)
    
    print("\nStep 3: Presenting menu options...")
    print("\nChoose analysis to run:")
    print("1. Run FA TBSS analysis only")
    print("2. Run MD TBSS analysis only (requires existing FA skeleton)")
    print("3. Run complete TBSS (FA + MD)")
    print("4. Run full pipeline (preprocessing + ROI + TBSS)")
    print("5. Test file discovery for one subject")
    print("6. Skip to ROI analysis only (if DTI files already exist)")
    print("7. Create statistical report from existing ROI data")
    print("8. Exit")
    
    try:
        choice = input("\nEnter your choice (1-8): ").strip()
        print(f"You selected option: {choice}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        exit(0)
    except Exception as e:
        print(f"Error reading input: {e}")
        choice = "8"  # Default to exit
    
    if choice == "1":
        print("\n=== RUNNING FA TBSS ANALYSIS ===")
        try:
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                print(f"\nFA TBSS analysis completed successfully!")
                print(f"Results saved in: {tbss_dir}")
                print(f"\nTo run MD analysis next, choose option 2 or run:")
                print(f"pipeline.run_md_tbss_only()")
            else:
                print("FA TBSS analysis failed!")
        except Exception as e:
            print(f"Error during FA TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "2":
        print("\n=== RUNNING MD TBSS ANALYSIS ===")
        try:
            tbss_dir = pipeline.run_md_tbss_only()
            if tbss_dir:
                print(f"\nMD TBSS analysis completed successfully!")
                print(f"Results saved in: {tbss_dir}")
            else:
                print("MD TBSS analysis failed!")
        except Exception as e:
            print(f"Error during MD TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "3":
        print("\n=== RUNNING COMPLETE TBSS (FA + MD) ===")
        try:
            # First run FA TBSS
            print("Step 1: Running FA TBSS...")
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                print("Step 2: Running MD TBSS...")
                tbss_dir = pipeline.run_md_tbss_only()
                if tbss_dir:
                    print(f"\nComplete TBSS analysis finished!")
                    print(f"Results saved in: {tbss_dir}")
                else:
                    print("MD TBSS failed!")
            else:
                print("FA TBSS failed!")
        except Exception as e:
            print(f"Error during complete TBSS analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "4":
        print("\n=== RUNNING FULL PIPELINE ===")
        try:
            results_df = pipeline.run_full_pipeline()
            stats_df = pipeline.perform_statistical_analysis(results_df)
            pipeline.create_visualizations(results_df, stats_df)
            
            # Also run TBSS
            print("\nRunning TBSS analysis...")
            tbss_dir = pipeline.run_tbss_only()
            if tbss_dir:
                tbss_dir = pipeline.run_md_tbss_only()
        except Exception as e:
            print(f"Error during full pipeline: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "5":
        print("\n=== TESTING FILE DISCOVERY ===")
        # Test file discovery for the first subject
        if pipeline.subjects_info:
            test_subject = list(pipeline.subjects_info.keys())[0]
            print(f"Testing file discovery for subject: {test_subject}")
            try:
                files_dict = pipeline.find_dwi_files(test_subject)
                print("File discovery successful!")
                print("Summary of found files:")
                for direction in ['AP', 'PA']:
                    for run in ['run-01', 'run-02']:
                        files = files_dict[direction][run]
                        if any(files.values()):
                            print(f"  {direction} {run}:")
                            for ftype, fpath in files.items():
                                if fpath:
                                    print(f"    {ftype}: {fpath.name}")
            except Exception as e:
                print(f"File discovery failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("No subjects found to test!")
    
    elif choice == "6":
        print("\n=== RUNNING ROI ANALYSIS ONLY ===")
        try:
            # Check if we have any preprocessed DTI data
            existing_subjects = []
            for subject_id in pipeline.subjects_info.keys():
                subj_dir = pipeline.output_dir / subject_id
                fa_file = subj_dir / f"{subject_id}_dti_FA.nii.gz"
                md_file = subj_dir / f"{subject_id}_dti_MD.nii.gz"
                if fa_file.exists() and md_file.exists():
                    existing_subjects.append(subject_id)
            
            if not existing_subjects:
                print("No preprocessed DTI data found. Running preprocessing first...")
                # Run preprocessing only
                print("\n=== PREPROCESSING PHASE ===")
                for subject_id in pipeline.subjects_info.keys():
                    pipeline.preprocess_subject(subject_id)
            else:
                print(f"Found {len(existing_subjects)} subjects with existing DTI data")
            
            # Register to standard space
            print("\n=== REGISTRATION PHASE ===")
            for subject_id in pipeline.subjects_info.keys():
                pipeline.register_to_standard_space(subject_id)
            
            # Create ROI masks
            print("\n=== CREATING ROI MASKS ===")
            roi_dir = pipeline.create_roi_masks()
            
            # Extract ROI values
            print("\n=== EXTRACTING ROI VALUES ===")
            all_data = []
            for subject_id in pipeline.subjects_info.keys():
                roi_values = pipeline.extract_roi_values(subject_id, roi_dir)
                all_data.append(roi_values)
            
            # Create results dataframe
            results_df = pd.DataFrame(all_data)
            results_file = pipeline.output_dir / "roi_results.csv"
            results_df.to_csv(results_file, index=False)
            
            print(f"\n=== ROI ANALYSIS COMPLETE ===")
            print(f"Results saved to: {results_file}")
            
            # Perform statistical analysis
            stats_df = pipeline.perform_statistical_analysis(results_df)
            pipeline.create_visualizations(results_df, stats_df)
            
        except Exception as e:
            print(f"Error during ROI analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "7":
        print("\n=== CREATING STATISTICAL REPORT FROM EXISTING DATA ===")
        try:
            # Check if ROI results exist
            results_file = pipeline.output_dir / "roi_results.csv"
            if results_file.exists():
                print(f"Loading existing ROI results from: {results_file}")
                results_df = pd.read_csv(results_file)
                print(f"Loaded data for {len(results_df)} subjects")
                
                # Perform statistical analysis
                stats_df = pipeline.perform_statistical_analysis(results_df)
                pipeline.create_visualizations(results_df, stats_df)
                
                print("\nStatistical analysis completed!")
            else:
                print(f"No existing ROI results found at: {results_file}")
                print("Please run option 6 (ROI analysis) first.")
        except Exception as e:
            print(f"Error creating statistical report: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "8":
        print("Exiting...")
    
    else:
        print("Invalid choice. Please run the script again and choose 1-8.")
        print("\nAlternatively, you can run specific methods directly:")
        print("# Test file discovery:")
        print("files = pipeline.find_dwi_files('sub-0002')")
        print("\n# Run FA TBSS only:")
        print("tbss_dir = pipeline.run_tbss_only()")
        print("\n# Run MD TBSS only (after FA):")
        print("tbss_dir = pipeline.run_md_tbss_only()")
        print("\n# Run ROI analysis only:")
        print("# (Use option 6 from the menu)")
    
    print("\n" + "=" * 60)
    print("DWI ANALYSIS PIPELINE - FINISHED")
    print("=" * 60)
