"""
PhytoMedic Soybean Pipeline Runner Wrapper
==========================================
Forwards execution to training.soybean.train.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.soybean.train import main

if __name__ == "__main__":
    main()
