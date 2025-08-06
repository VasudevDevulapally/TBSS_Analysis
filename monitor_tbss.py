#!/usr/bin/env python3
"""
Monitor TBSS randomisation progress
"""

import time
import subprocess
import os
from pathlib import Path

def monitor_randomise():
    """
    Monitor randomise progress in real-time
    """
    print("TBSS Randomisation Monitor")
    print("=" * 40)
    print("Press Ctrl+C to stop monitoring\n")
    
    start_time = time.time()
    
    try:
        while True:
            current_time = time.time()
            elapsed = current_time - start_time
            
            print(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} (Elapsed: {elapsed/60:.1f} min) ---")
            
            # Check for randomise processes
            try:
                result = subprocess.run(['pgrep', '-f', 'randomise'], 
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    pids = result.stdout.strip().split('\n')
                    print(f"✓ Randomise running (PID: {', '.join(pids)})")
                else:
                    print("✗ No randomise process found")
            except:
                print("? Could not check randomise process")
            
            # Check for output files
            stats_dir = Path("stats")
            if stats_dir.exists():
                fa_files = list(stats_dir.glob("tbss_FA*"))
                md_files = list(stats_dir.glob("tbss_MD*"))
                
                print(f"FA output files: {len(fa_files)}")
                print(f"MD output files: {len(md_files)}")
                
                # Show latest files
                for pattern in ["tbss_FA_tfce_corrp_tstat*.nii.gz", "tbss_MD_tfce_corrp_tstat*.nii.gz"]:
                    files = list(stats_dir.glob(pattern))
                    if files:
                        latest = max(files, key=lambda x: x.stat().st_mtime)
                        size_mb = latest.stat().st_size / (1024*1024)
                        print(f"  Latest: {latest.name} ({size_mb:.1f} MB)")
            else:
                print("✗ No stats directory found")
            
            # Check system resources
            try:
                result = subprocess.run(['uptime'], capture_output=True, text=True)
                print(f"System: {result.stdout.strip()}")
            except:
                pass
            
            # Check disk space
            try:
                result = subprocess.run(['df', '-h', '.'], capture_output=True, text=True)
                lines = result.stdout.strip().split('\n')
                if len(lines) > 1:
                    print(f"Disk: {lines[1]}")
            except:
                pass
            
            print("-" * 40)
            time.sleep(60)  # Check every minute
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    monitor_randomise()
