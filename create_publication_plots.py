"""
Publication-Quality Plotting Script for DWI Analysis Results

This script creates publication-ready violin plots and Excel reports from existing DWI analysis results.
Run this after your DWI pipeline has completed to generate better visualizations.

Usage:
    python create_publication_plots.py

Requirements:
    - Existing roi_results.csv file from DWI analysis
    - Python packages: pandas, numpy, matplotlib, seaborn, openpyxl, scipy
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats as scipy_stats
import argparse

class PublicationPlotter:
    def __init__(self, results_file_path, output_dir=None):
        """
        Initialize the publication plotter
        
        Args:
            results_file_path: Path to roi_results.csv file
            output_dir: Output directory for plots (defaults to LATAM analysis output folder)
        """
        self.results_file = Path(results_file_path)
        
        # Set output directory to LATAM folder if not specified
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            self.output_dir = Path("/home/dev0v/Videos/LATAM_DATA_MRI/analysis_output/")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load results
        print(f"Loading results from: {self.results_file}")
        print(f"Output will be saved to: {self.output_dir}")
        self.results_df = pd.read_csv(self.results_file)
        print(f"Loaded data for {len(self.results_df)} subjects")
        
        # Extract ROI names from columns
        self.roi_names = self._extract_roi_names()
        print(f"Found ROI data for: {self.roi_names}")
        
        # Detect groups (age groups or disease groups)
        self.group_column = self._detect_group_column()
        self.groups = sorted(self.results_df[self.group_column].unique())
        print(f"Groups found: {self.groups} (column: {self.group_column})")

    def _extract_roi_names(self):
        """Extract ROI names from DataFrame columns"""
        roi_names = set()
        for col in self.results_df.columns:
            if col.endswith('_FA') or col.endswith('_MD'):
                roi_name = col.replace('_FA', '').replace('_MD', '')
                roi_names.add(roi_name)
        return sorted(list(roi_names))

    def _detect_group_column(self):
        """Detect the group column (age_group, group, etc.)"""
        possible_group_cols = ['age_group', 'group', 'diagnosis', 'condition']
        for col in possible_group_cols:
            if col in self.results_df.columns:
                return col
        
        # If none found, look for numeric columns that could be groups
        for col in self.results_df.columns:
            if self.results_df[col].dtype in ['int64', 'object']:
                unique_vals = self.results_df[col].unique()
                if len(unique_vals) == 2:  # Assuming 2-group comparison
                    return col
        
        raise ValueError("Could not detect group column. Please specify manually.")

    def perform_statistical_analysis(self):
        """
        Perform statistical comparisons between groups
        """
        print("\n=== PERFORMING STATISTICAL ANALYSIS ===")
        
        # Separate groups
        if len(self.groups) != 2:
            raise ValueError(f"Expected 2 groups, found {len(self.groups)}: {self.groups}")
        
        group1_data = self.results_df[self.results_df[self.group_column] == self.groups[0]]
        group2_data = self.results_df[self.results_df[self.group_column] == self.groups[1]]
        
        print(f"Group 1 ({self.groups[0]}): {len(group1_data)} subjects")
        print(f"Group 2 ({self.groups[1]}): {len(group2_data)} subjects")
        
        statistical_results = []
        
        # Determine comparison type and labels
        if self.group_column == 'age_group':
            comparison_name = f'{self.groups[0]}-year-olds vs {self.groups[1]}-year-olds'
            group1_label = f'{self.groups[0]}yo'
            group2_label = f'{self.groups[1]}yo'
        else:
            comparison_name = f'{self.groups[0]} vs {self.groups[1]}'
            group1_label = str(self.groups[0])
            group2_label = str(self.groups[1])
        
        # ROI atlas info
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
                
                if column_name not in self.results_df.columns:
                    print(f"Warning: Column {column_name} not found")
                    continue
                
                # Get values for each group
                values_1 = group1_data[column_name].values
                values_2 = group2_data[column_name].values
                
                # Remove any NaN values
                values_1 = values_1[~np.isnan(values_1)]
                values_2 = values_2[~np.isnan(values_2)]
                
                if len(values_1) == 0 or len(values_2) == 0:
                    print(f"Warning: No valid data for {roi_name} {metric}")
                    continue
                
                # Sample sizes
                n_1 = len(values_1)
                n_2 = len(values_2)
                
                # Means and standard deviations
                mean_1 = np.mean(values_1)
                mean_2 = np.mean(values_2)
                std_1 = np.std(values_1, ddof=1)
                std_2 = np.std(values_2, ddof=1)
                
                # Perform independent samples t-test
                t_stat, p_value = scipy_stats.ttest_ind(values_1, values_2)
                
                # Degrees of freedom
                df = n_1 + n_2 - 2
                
                # Calculate pooled standard error for confidence intervals
                pooled_var = ((n_1 - 1) * std_1**2 + (n_2 - 1) * std_2**2) / df
                pooled_se = np.sqrt(pooled_var * (1/n_1 + 1/n_2))
                
                # 95% Confidence interval for the difference between means
                mean_diff = mean_2 - mean_1
                t_critical = scipy_stats.t.ppf(0.975, df)
                ci_lower = mean_diff - t_critical * pooled_se
                ci_upper = mean_diff + t_critical * pooled_se
                
                # Individual group 95% confidence intervals
                se_1 = std_1 / np.sqrt(n_1)
                se_2 = std_2 / np.sqrt(n_2)
                
                ci_1_lower = mean_1 - scipy_stats.t.ppf(0.975, n_1-1) * se_1
                ci_1_upper = mean_1 + scipy_stats.t.ppf(0.975, n_1-1) * se_1
                
                ci_2_lower = mean_2 - scipy_stats.t.ppf(0.975, n_2-1) * se_2
                ci_2_upper = mean_2 + scipy_stats.t.ppf(0.975, n_2-1) * se_2
                
                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt(pooled_var)
                cohens_d = mean_diff / pooled_std
                
                # Format ROI name for display
                roi_display = roi_name.replace('_', ' ').title()
                
                # Metric units
                metric_unit = "unitless" if metric == "FA" else "mm²/s × 10⁻³"
                
                # Get atlas info or use generic
                atlas_info = roi_atlas_info.get(roi_name, {
                    'atlas': 'White Matter Atlas',
                    'roi_labels': f'{roi_display} region',
                    'coordinates': 'Standard space'
                })
                
                # Create Excel-compatible format
                statistical_results.append({
                    # Excel columns as requested
                    'Comparison Groups': comparison_name,
                    'Region of Interest': f'{roi_display} - {metric}',
                    'Atlas Used, ROI Name or Coordinates': f"{atlas_info['atlas']} | {atlas_info['roi_labels']} | {atlas_info['coordinates']}",
                    'Statistical Test': 'Independent samples t-test (two-tailed)',
                    'Sample Size Per Group': f'Group 1 ({group1_label}): n={n_1}; Group 2 ({group2_label}): n={n_2}',
                    't-value': round(t_stat, 4),
                    'df': df,
                    'Mean of Each Group': f'{group1_label}: {mean_1:.4f} ± {std_1:.4f}; {group2_label}: {mean_2:.4f} ± {std_2:.4f}',
                    '95% Confidence Intervals': f'{group1_label}: [{ci_1_lower:.4f}, {ci_1_upper:.4f}]; {group2_label}: [{ci_2_lower:.4f}, {ci_2_upper:.4f}]; Difference: [{ci_lower:.4f}, {ci_upper:.4f}]',
                    'p-value': f'{p_value:.6f}' if p_value >= 0.001 else '< 0.001',
                    'Effect Size': f"Cohen's d = {cohens_d:.4f} ({self._interpret_effect_size(abs(cohens_d))})",
                    
                    # Additional columns for internal use
                    'p_value_numeric': p_value,
                    'effect_size_cohens_d': cohens_d,
                    'significant_at_05': 'Yes' if p_value < 0.05 else 'No',
                    'metric_units': metric_unit,
                    'mean_group1': mean_1,
                    'mean_group2': mean_2,
                    'std_group1': std_1,
                    'std_group2': std_2
                })
        
        # Create comprehensive dataframe
        self.stats_df = pd.DataFrame(statistical_results)
        
        # Save Excel file
        self._save_excel_results()
        
        # Print summary
        self._print_statistical_summary()
        
        return self.stats_df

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

    def _save_excel_results(self):
        """Save results to Excel file with formatting"""
        excel_file = self.output_dir / "publication_statistical_results.xlsx"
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
        
        excel_df = self.stats_df[excel_columns].copy()
        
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
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
                
                # Format header row
                try:
                    from openpyxl.styles import Font, PatternFill, Alignment
                    header_font = Font(bold=True, color="FFFFFF")
                    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    
                    for cell in worksheet[1]:
                        cell.font = header_font
                        cell.fill = header_fill
                        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                except ImportError:
                    print("  Note: openpyxl.styles not available for advanced formatting")
                
            print(f"Excel file saved: {excel_file}")
            
        except Exception as e:
            print(f"Warning: Could not create Excel file with formatting: {e}")
            # Fallback: save as simple Excel file
            excel_df.to_excel(excel_file, index=False)
            print(f"Excel file saved (basic format): {excel_file}")

    def _print_statistical_summary(self):
        """Print summary of statistical results"""
        print("\nSTATISTICAL SUMMARY:")
        significant_results = self.stats_df[self.stats_df['significant_at_05'] == 'Yes']
        
        total = len(self.stats_df)
        sig_count = len(significant_results)
        
        print(f"Total comparisons: {total}")
        print(f"Significant results (p < 0.05): {sig_count} ({100*sig_count/total:.1f}%)")
        
        if len(significant_results) > 0:
            print("\nSignificant differences:")
            for _, row in significant_results.iterrows():
                print(f"  {row['Region of Interest']}: t({row['df']}) = {row['t-value']}, "
                      f"p = {row['p-value']}, {row['Effect Size']}")
        else:
            print("No significant differences found at α = 0.05")

    def create_publication_violin_plots(self):
        """
        Create publication-quality violin plots with improved layout and styling
        """
        print("\n=== CREATING PUBLICATION-QUALITY VIOLIN PLOTS ===")
        
        # Set publication style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Enhanced publication parameters
        plt.rcParams.update({
            'font.size': 11,
            'font.family': ['DejaVu Sans', 'Arial', 'sans-serif'],
            'axes.linewidth': 1.2,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.spines.left': True,
            'axes.spines.bottom': True,
            'xtick.major.size': 5,
            'ytick.major.size': 5,
            'xtick.major.width': 1.2,
            'ytick.major.width': 1.2,
            'legend.frameon': True,
            'legend.fancybox': True,
            'legend.shadow': True,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.facecolor': 'white'
        })
        
        # Calculate optimal layout
        n_rois = len(self.roi_names)
        if n_rois <= 3:
            ncols = n_rois
            fig_width = 5 * ncols
        elif n_rois <= 6:
            ncols = 3
            fig_width = 15
        else:
            # Create multiple figures for better readability
            self._create_multiple_violin_figures()
            return
        
        nrows = 2  # FA and MD
        fig_height = 10
        
        # Create figure with proper spacing - NO MAIN TITLE
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
        
        # Handle single column case
        if ncols == 1:
            axes = axes.reshape(2, 1)
        elif n_rois == 1:
            axes = axes.reshape(2, 1)
        
        # Determine group labels
        if self.group_column == 'age_group':
            group_labels = [f'{g} years' for g in self.groups]
        else:
            group_labels = [str(g) for g in self.groups]
        
        # Professional color palette - distinct and colorblind-friendly
        colors = ['#1f77b4', '#d62728']  # Blue and Red
        
        # Process each ROI
        for i, roi_name in enumerate(self.roi_names):
            if i >= ncols:
                break
                
            roi_display_name = roi_name.replace("_", " ").title()
            
            # Get axes for this ROI
            col_idx = i
            ax_fa = axes[0, col_idx] if ncols > 1 else axes[0]
            ax_md = axes[1, col_idx] if ncols > 1 else axes[1]
            
            # Create FA violin plot
            self._create_enhanced_violin_subplot(ax_fa, roi_name, 'FA', roi_display_name, 
                                               group_labels, colors, is_top_row=True)
            
            # Create MD violin plot
            self._create_enhanced_violin_subplot(ax_md, roi_name, 'MD', roi_display_name, 
                                               group_labels, colors, is_top_row=False)
        
        # Hide extra subplots if any
        for i in range(len(self.roi_names), ncols):
            if ncols > 1:
                axes[0, i].set_visible(False)
                axes[1, i].set_visible(False)
        
        # Add enhanced legend with better positioning to avoid overlap
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[0], alpha=0.7, 
                         edgecolor='black', linewidth=1, label=group_labels[0]),
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[1], alpha=0.7, 
                         edgecolor='black', linewidth=1, label=group_labels[1])
        ]
        
        # Position legend in the center-right to avoid overlap with corner annotations
        legend = fig.legend(handles=legend_elements, loc='center right', 
                           bbox_to_anchor=(0.98, 0.5), frameon=True, 
                           fancybox=True, shadow=True, fontsize=12)
        
        # Set legend title manually for compatibility
        legend.set_title('Groups', prop={'size': 13, 'weight': 'bold'})
        
        # Add comprehensive statistical notation - moved up since no main title
        notation_text = (
            "Statistical significance: *** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant\n"
            "Violin plots show data distribution; individual points are overlaid.\n"
            "FA = Fractional Anisotropy (unitless); MD = Mean Diffusivity (×10⁻³ mm²/s)"
        )
        fig.text(0.02, 0.02, notation_text, fontsize=9, style='italic', 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        # Adjust layout - more space since no main title and better legend positioning
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, bottom=0.15, left=0.08, right=0.88, 
                           hspace=0.25, wspace=0.20)
        
        # Save publication-quality figures
        self._save_violin_plots(fig, "publication_violin_plots_enhanced")
        
        plt.show()

    def _create_enhanced_violin_subplot(self, ax, roi_name, metric, roi_display_name, 
                                       group_labels, colors, is_top_row=True):
        """Create an enhanced violin subplot with better styling"""
        column_name = f"{roi_name}_{metric}"
        
        if column_name not in self.results_df.columns:
            ax.text(0.5, 0.5, f'No {metric} data\navailable', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12, style='italic')
            ax.set_title(f'{roi_display_name}', fontweight='bold', fontsize=13)
            return
        
        # Prepare data for plotting
        plot_data = []
        plot_labels = []
        group_stats = {}
        
        for j, group in enumerate(self.groups):
            group_data = self.results_df[self.results_df[self.group_column] == group]
            values = group_data[column_name].values
            values = values[~np.isnan(values)]  # Remove NaN
            
            if len(values) > 0:
                plot_data.extend(values)
                plot_labels.extend([group_labels[j]] * len(values))
                group_stats[group_labels[j]] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'n': len(values)
                }
        
        if not plot_data:
            ax.text(0.5, 0.5, f'No valid {metric} data', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12)
            return
        
        plot_df = pd.DataFrame({metric: plot_data, 'Group': plot_labels})
        
        # Create violin plot with enhanced styling
        violin_parts = ax.violinplot([plot_df[plot_df['Group'] == label][metric].values 
                                     for label in group_labels], 
                                    positions=[0, 1], widths=0.6, showmeans=True, 
                                    showextrema=True, showmedians=True)
        
        # Style violin parts
        for i, pc in enumerate(violin_parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1.2)
        
        # Style statistical indicators
        violin_parts['cmeans'].set_color('red')
        violin_parts['cmeans'].set_linewidth(2)
        violin_parts['cmedians'].set_color('black')
        violin_parts['cmedians'].set_linewidth(2)
        violin_parts['cmaxes'].set_color('black')
        violin_parts['cmins'].set_color('black')
        violin_parts['cbars'].set_color('black')
        
        # Add individual data points with jitter
        for j, group_label in enumerate(group_labels):
            group_data = plot_df[plot_df['Group'] == group_label][metric].values
            if len(group_data) > 0:
                # Add jitter to x-coordinates
                x_jitter = np.random.normal(j, 0.05, len(group_data))
                ax.scatter(x_jitter, group_data, alpha=0.6, s=20, 
                          color='darkblue', edgecolors='black', linewidth=0.5, zorder=3)
        
        # Customize plot appearance
        ax.set_xticks([0, 1])
        ax.set_xticklabels(group_labels, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)
        
        # Set title only for top row
        if is_top_row:
            ax.set_title(f'{roi_display_name}', fontweight='bold', fontsize=13, pad=15)
        
        # Set y-label with proper formatting
        if metric == 'FA':
            ylabel = 'Fractional Anisotropy'
            ax.set_ylabel(ylabel, fontweight='bold', fontsize=11)
        else:
            ylabel = 'Mean Diffusivity\n(×10⁻³ mm²/s)'
            ax.set_ylabel(ylabel, fontweight='bold', fontsize=11)
        
        # Set x-label only for bottom row
        if not is_top_row:
            ax.set_xlabel('Group', fontweight='bold', fontsize=11)
        
        # Add statistical annotation
        self._add_enhanced_significance_annotation(ax, roi_display_name, metric, group_stats)
        
        # Improve y-axis formatting
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.3f}'))
        
        # Add subtle background
        ax.set_facecolor('#fafafa')

    def _add_enhanced_significance_annotation(self, ax, roi_display_name, metric, group_stats):
        """Add enhanced significance annotation with better positioning to avoid legend overlap"""
        if not hasattr(self, 'stats_df'):
            return
            
        # Find corresponding statistical result
        stats_row = self.stats_df[
            (self.stats_df['Region of Interest'].str.contains(roi_display_name)) & 
            (self.stats_df['Region of Interest'].str.contains(metric))
        ]
        
        if stats_row.empty:
            return
        
        p_val = stats_row.iloc[0]['p_value_numeric']
        effect_size = stats_row.iloc[0]['effect_size_cohens_d']
        
        # Get plot limits
        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min
        
        # Position significance annotation
        y_sig = y_max - 0.05 * y_range
        y_line = y_max - 0.08 * y_range
        
        # Draw significance bracket
        bracket_props = dict(color='black', linewidth=1.5)
        ax.plot([0, 1], [y_line, y_line], **bracket_props)
        ax.plot([0, 0], [y_line - 0.01 * y_range, y_line], **bracket_props)
        ax.plot([1, 1], [y_line - 0.01 * y_range, y_line], **bracket_props)
        
        # Add significance symbol with color coding
        if p_val < 0.001:
            sig_symbol = '***'
            sig_color = '#d62728'  # Red
        elif p_val < 0.01:
            sig_symbol = '**'
            sig_color = '#ff7f0e'  # Orange
        elif p_val < 0.05:
            sig_symbol = '*'
            sig_color = '#2ca02c'  # Green
        else:
            sig_symbol = 'ns'
            sig_color = '#7f7f7f'  # Gray
        
        ax.text(0.5, y_sig, sig_symbol, ha='center', va='bottom',
               fontweight='bold', fontsize=14, color=sig_color)
        
        # Add detailed p-value and effect size in corner - positioned to avoid legend overlap
        if p_val < 0.001:
            p_text = "p < 0.001"
        elif p_val < 0.01:
            p_text = f"p = {p_val:.3f}"
        else:
            p_text = f"p = {p_val:.3f}"
        
        effect_text = f"d = {effect_size:.2f}"
        info_text = f"{p_text}\n{effect_text}"
        
        # Color based on significance and metric
        if p_val < 0.05:
            box_color = 'lightcoral' if metric == 'FA' else 'lightblue'
            text_weight = 'bold'
        else:
            box_color = 'lightgray'
            text_weight = 'normal'
        
        # Position in upper left corner instead of upper right to avoid legend overlap
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=9, fontweight=text_weight, ha='left', va='top',
               bbox=dict(boxstyle="round,pad=0.3", facecolor=box_color, 
                        alpha=0.8, edgecolor='black', linewidth=0.5))

    def _create_multiple_violin_figures(self):
        """Create multiple figures for many ROIs with improved layout"""
        print("Creating multiple figures for comprehensive ROI analysis...")
        
        rois_per_figure = 3  # Reduced for better readability
        n_figures = (len(self.roi_names) + rois_per_figure - 1) // rois_per_figure
        
        for fig_idx in range(n_figures):
            start_idx = fig_idx * rois_per_figure
            end_idx = min(start_idx + rois_per_figure, len(self.roi_names))
            roi_subset = self.roi_names[start_idx:end_idx]
            
            self._create_single_enhanced_violin_figure(roi_subset, fig_idx + 1, n_figures)

    def _create_single_enhanced_violin_figure(self, roi_subset, fig_number, total_figures):
        """Create a single enhanced violin plot figure for a subset of ROIs"""
        ncols = len(roi_subset)
        nrows = 2
        fig_width = 5 * ncols
        fig_height = 10
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
        if ncols == 1:
            axes = axes.reshape(2, 1)
        
        # NO MAIN TITLE - cleaner look
        
        # Determine group labels
        if self.group_column == 'age_group':
            group_labels = [f'{g} years' for g in self.groups]
        else:
            group_labels = [str(g) for g in self.groups]
        
        colors = ['#1f77b4', '#d62728']  # Blue and Red
        
        for i, roi_name in enumerate(roi_subset):
            roi_display_name = roi_name.replace("_", " ").title()
            
            # FA plot
            ax_fa = axes[0, i] if ncols > 1 else axes[0]
            self._create_enhanced_violin_subplot(ax_fa, roi_name, 'FA', roi_display_name, 
                                               group_labels, colors, is_top_row=True)
            
            # MD plot
            ax_md = axes[1, i] if ncols > 1 else axes[1]
            self._create_enhanced_violin_subplot(ax_md, roi_name, 'MD', roi_display_name, 
                                               group_labels, colors, is_top_row=False)
        
        # Add legend with better positioning to avoid overlap
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[0], alpha=0.7, 
                         edgecolor='black', linewidth=1, label=group_labels[0]),
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[1], alpha=0.7, 
                         edgecolor='black', linewidth=1, label=group_labels[1])
        ]
        
        # Position legend in center-right to avoid overlap with annotations
        legend = fig.legend(handles=legend_elements, loc='center right', 
                           bbox_to_anchor=(0.98, 0.5), frameon=True,
                           fancybox=True, shadow=True, fontsize=12)
        
        # Set legend title manually for compatibility
        legend.set_title('Groups', prop={'size': 13, 'weight': 'bold'})
        
        # Add notation - moved up
        notation_text = (
            "Statistical significance: *** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant\n"
            "d = Cohen's d effect size; FA = Fractional Anisotropy; MD = Mean Diffusivity (×10⁻³ mm²/s)"
        )
        fig.text(0.02, 0.02, notation_text, fontsize=9, style='italic',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, bottom=0.15, left=0.08, right=0.88, 
                           hspace=0.25, wspace=0.20)
        
        # Save figure
        self._save_violin_plots(fig, f"publication_violin_plots_enhanced_part{fig_number}")
        
        plt.show()

    def _save_violin_plots(self, fig, filename_base):
        """Save violin plots in multiple formats"""
        formats = ['png', 'pdf', 'svg']
        saved_files = []
        
        for fmt in formats:
            file_path = self.output_dir / f"{filename_base}.{fmt}"
            try:
                fig.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
                saved_files.append(file_path)
            except Exception as e:
                print(f"Warning: Could not save {fmt} format: {e}")
        
        print(f"Violin plots saved:")
        for file_path in saved_files:
            print(f"  {file_path}")

    def create_summary_statistics_plot(self):
        """Create an additional summary statistics visualization"""
        if not hasattr(self, 'stats_df'):
            print("No statistical results available. Run perform_statistical_analysis() first.")
            return
        
        print("\n=== CREATING SUMMARY STATISTICS PLOT ===")
        
        # Create figure for summary statistics
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Statistical Summary: Effect Sizes and Significance', 
                     fontsize=16, fontweight='bold')
        
        # Extract data for plotting
        roi_names_display = []
        fa_effects = []
        md_effects = []
        fa_pvals = []
        md_pvals = []
        
        for roi_name in self.roi_names:
            roi_display = roi_name.replace('_', ' ').title()
            roi_names_display.append(roi_display)
            
            # FA statistics
            fa_stats = self.stats_df[
                (self.stats_df['Region of Interest'].str.contains(roi_display)) & 
                (self.stats_df['Region of Interest'].str.contains('FA'))
            ]
            fa_effect = abs(fa_stats.iloc[0]['effect_size_cohens_d']) if not fa_stats.empty else 0
            fa_pval = fa_stats.iloc[0]['p_value_numeric'] if not fa_stats.empty else 1
            
            # MD statistics
            md_stats = self.stats_df[
                (self.stats_df['Region of Interest'].str.contains(roi_display)) & 
                (self.stats_df['Region of Interest'].str.contains('MD'))
            ]
            md_effect = abs(md_stats.iloc[0]['effect_size_cohens_d']) if not md_stats.empty else 0
            md_pval = md_stats.iloc[0]['p_value_numeric'] if not md_stats.empty else 1
            
            fa_effects.append(fa_effect)
            md_effects.append(md_effect)
            fa_pvals.append(fa_pval)
            md_pvals.append(md_pval)
        
        # Plot 1: Effect sizes
        x = np.arange(len(roi_names_display))
        width = 0.35
        
        fa_colors = ['#d62728' if p < 0.05 else '#ffcccc' for p in fa_pvals]
        md_colors = ['#1f77b4' if p < 0.05 else '#ccddff' for p in md_pvals]
        
        bars1 = ax1.bar(x - width/2, fa_effects, width, label='FA', color=fa_colors, 
                       alpha=0.8, edgecolor='black')
        bars2 = ax1.bar(x + width/2, md_effects, width, label='MD', color=md_colors, 
                       alpha=0.8, edgecolor='black')
        
        ax1.set_xlabel('White Matter Regions', fontweight='bold')
        ax1.set_ylabel('Effect Size (|Cohen\'s d|)', fontweight='bold')
        ax1.set_title('Effect Sizes by Region and Metric', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(roi_names_display, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add effect size thresholds
        ax1.axhline(y=0.2, color='gray', linestyle='--', alpha=0.5, label='Small')
        ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Medium')
        ax1.axhline(y=0.8, color='gray', linestyle='--', alpha=0.9, label='Large')
        
        # Plot 2: P-values (log scale)
        fa_log_p = [-np.log10(max(p, 1e-10)) for p in fa_pvals]
        md_log_p = [-np.log10(max(p, 1e-10)) for p in md_pvals]
        
        bars3 = ax2.bar(x - width/2, fa_log_p, width, label='FA', color=fa_colors, 
                       alpha=0.8, edgecolor='black')
        bars4 = ax2.bar(x + width/2, md_log_p, width, label='MD', color=md_colors, 
                       alpha=0.8, edgecolor='black')
        
        ax2.set_xlabel('White Matter Regions', fontweight='bold')
        ax2.set_ylabel('-log₁₀(p-value)', fontweight='bold')
        ax2.set_title('Statistical Significance by Region', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(roi_names_display, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add significance thresholds
        ax2.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        ax2.axhline(y=-np.log10(0.01), color='red', linestyle='--', alpha=0.9, label='p = 0.01')
        
        # Plot 3: Summary table
        ax3.axis('tight')
        ax3.axis('off')
        
        # Create summary table data
        table_data = []
        for i, roi_display in enumerate(roi_names_display):
            table_data.append([
                roi_display,
                f"{fa_effects[i]:.2f}" + ("*" if fa_pvals[i] < 0.05 else ""),
                f"{md_effects[i]:.2f}" + ("*" if md_pvals[i] < 0.05 else ""),
                f"{fa_pvals[i]:.3f}" if fa_pvals[i] >= 0.001 else "< 0.001",
                f"{md_pvals[i]:.3f}" if md_pvals[i] >= 0.001 else "< 0.001"
            ])
        
        table = ax3.table(cellText=table_data,
                         colLabels=['Region', 'FA Effect Size', 'MD Effect Size', 
                                   'FA p-value', 'MD p-value'],
                         cellLoc='center',
                         loc='center',
                         colWidths=[0.3, 0.175, 0.175, 0.175, 0.175])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style table
        for i in range(len(roi_names_display) + 1):
            for j in range(5):
                cell = table[(i, j)]
                if i == 0:  # Header row
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    if j == 1 and fa_pvals[i-1] < 0.05:  # FA significant
                        cell.set_facecolor('#ffcccc')
                    elif j == 2 and md_pvals[i-1] < 0.05:  # MD significant
                        cell.set_facecolor('#ccddff')
                    else:
                        cell.set_facecolor('#f0f0f0')
        
        ax3.set_title('Statistical Summary Table\n(* indicates p < 0.05)', 
                      fontweight='bold', pad=20)
        
        # Plot 4: Overall summary
        ax4.axis('off')
        
        # Calculate overall statistics
        total_comparisons = len(self.stats_df)
        sig_05 = len(self.stats_df[self.stats_df['significant_at_05'] == 'Yes'])
        sig_01 = len(self.stats_df[self.stats_df['p_value_numeric'] < 0.01])
        sig_001 = len(self.stats_df[self.stats_df['p_value_numeric'] < 0.001])
        
        # Effect size distribution
        large_effects = len(self.stats_df[abs(self.stats_df['effect_size_cohens_d']) >= 0.8])
        medium_effects = len(self.stats_df[
            (abs(self.stats_df['effect_size_cohens_d']) >= 0.5) & 
            (abs(self.stats_df['effect_size_cohens_d']) < 0.8)
        ])
        small_effects = len(self.stats_df[
            (abs(self.stats_df['effect_size_cohens_d']) >= 0.2) & 
            (abs(self.stats_df['effect_size_cohens_d']) < 0.5)
        ])
        
        summary_text = f"""
ANALYSIS SUMMARY

Total Comparisons: {total_comparisons}
Significant Results:
  • p < 0.05: {sig_05} ({100*sig_05/total_comparisons:.0f}%)
  • p < 0.01: {sig_01} ({100*sig_01/total_comparisons:.0f}%)
  • p < 0.001: {sig_001} ({100*sig_001/total_comparisons:.0f}%)

Effect Size Distribution:
  • Large (d ≥ 0.8): {large_effects} ({100*large_effects/total_comparisons:.0f}%)
  • Medium (0.5 ≤ d < 0.8): {medium_effects} ({100*medium_effects/total_comparisons:.0f}%)
  • Small (0.2 ≤ d < 0.5): {small_effects} ({100*small_effects/total_comparisons:.0f}%)

Groups Compared: {self.groups[0]} vs {self.groups[1]}
ROI Atlas: JHU White Matter Tractography Atlas
        """
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        ax4.set_title('Overall Analysis Summary', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        
        # Save summary plot
        summary_file = self.output_dir / "statistical_summary_enhanced"
        for fmt in ['png', 'pdf']:
            plt.savefig(f"{summary_file}.{fmt}", dpi=300, bbox_inches='tight', 
                       facecolor='white')
        
        print(f"Summary statistics plot saved: {summary_file}.png/.pdf")
        plt.show()

    def run_complete_analysis(self):
        """Run complete enhanced analysis and generate all plots"""
        print("=== RUNNING COMPLETE ENHANCED PUBLICATION ANALYSIS ===")
        
        # Perform statistical analysis
        self.perform_statistical_analysis()
        
        # Create enhanced violin plots
        self.create_publication_violin_plots()
        
        # Create summary statistics plot
        self.create_summary_statistics_plot()
        
        print(f"\n=== ENHANCED ANALYSIS COMPLETE ===")
        print(f"All results saved to: {self.output_dir}")
        print("Generated files:")
        print("  - publication_violin_plots_enhanced.png/.pdf/.svg")
        print("  - statistical_summary_enhanced.png/.pdf")
        print("  - publication_statistical_results.xlsx")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Create publication-quality plots from DWI analysis results')
    parser.add_argument('results_file', nargs='?', 
                       help='Path to roi_results.csv file (default: search for it)')
    parser.add_argument('--output-dir', '-o', 
                       help='Output directory for plots (default: /home/dev0v/Videos/LATAM_DATA_MRI/analysis_output/)')
    parser.add_argument('--group-column', '-g', 
                       help='Column name containing group information (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    # Find results file if not specified
    if args.results_file is None:
        # Look for roi_results.csv in common locations
        search_paths = [
            Path("/home/dev0v/Videos/LATAM_DATA_MRI/analysis_output/latam_roi_results.csv"),
            Path.cwd() / "roi_results.csv",
            Path.cwd() / "analysis_output" / "roi_results.csv",
            Path("/home/dev0v/Downloads/ds004146-1.0.4/9/analysis_output/roi_results.csv"),
            Path("/home/dev0v/Documents/Synthetic_CT/3D_U-Net_GAN/3D_GAN/DWI/analysis_output/roi_results.csv")
        ]
        
        results_file = None
        for path in search_paths:
            if path.exists():
                results_file = path
                break
        
        if results_file is None:
            print("ERROR: Could not find roi_results.csv file.")
            print("Please specify the path to your results file:")
            print("python create_publication_plots.py /path/to/roi_results.csv")
            return
    else:
        results_file = Path(args.results_file)
        if not results_file.exists():
            print(f"ERROR: Results file not found: {results_file}")
            return
    
    print(f"Using results file: {results_file}")
    
    # Create plotter and run analysis
    try:
        plotter = PublicationPlotter(results_file, args.output_dir)
        
        # Override group column if specified
        if args.group_column:
            if args.group_column in plotter.results_df.columns:
                plotter.group_column = args.group_column
                plotter.groups = sorted(plotter.results_df[plotter.group_column].unique())
                print(f"Using specified group column: {args.group_column}")
            else:
                print(f"Warning: Specified group column '{args.group_column}' not found in data")
        
        plotter.run_complete_analysis()
        
    except Exception as e:
        print(f"ERROR: Analysis failed")
        print(f"Exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


