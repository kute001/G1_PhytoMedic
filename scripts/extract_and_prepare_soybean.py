"""
PhytoMedic Soybean Dataset Extraction Runner Wrapper
====================================================
Forwards execution to training.soybean.dataset_prep.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.soybean.dataset_prep import main

if __name__ == "__main__":
    main()
