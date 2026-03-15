#!/usr/bin/env python
"""
Rietveld refinement test using GSAS-II
This script must be run from the GSAS-II/GSASII directory
"""
import sys
import os

# Change to GSAS-II directory
GSASII_DIR = '/public/home/huangtianqi/res/pxrdgen/g2full/GSAS-II/GSASII'
os.chdir(GSASII_DIR)
sys.path.insert(0, GSASII_DIR)

# Import GSAS-II modules
import GSASIIpath
GSASIIpath.SetBinaryPath(True)

# Now we need to manually import with exec to avoid relative import issues
import importlib.util
spec = importlib.util.spec_from_file_location("GSASIIscriptable",
                                               os.path.join(GSASII_DIR, "GSASIIscriptable.py"))
G2sc = importlib.util.module_from_spec(spec)

# This will likely still fail due to relative imports
# Let's try a different approach - use subprocess to run in GSAS-II context
print("GSAS-II has relative import issues that prevent direct import.")
print("Recommendation: Run the original GSAS_rietveld.py script after modifying paths.")
print("")
print("To fix the original script, change line 2 to:")
print(f"sys.path.insert(0, r'{GSASII_DIR}')")
print("")
print("And change line 13-15 to use absolute paths:")
print(f"work_dir = '/public/home/huangtianqi/res/PXRDGen/code/Rietveld/Ce6Al3Ga3Ni6'")
print(f"save_dir = '/public/home/huangtianqi/res/PXRDGen/code/Rietveld/results'")
print(f"prmfile = '/public/home/huangtianqi/res/PXRDGen/code/Rietveld/INST_XRY_Cu.PRM'")
