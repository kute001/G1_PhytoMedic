"""
PhytoMedic Sugarcane Training & Evaluation Main CLI Wrapper
===========================================================
Provides backward-compatible CLI execution forwarding to training.sugarcane.main.
"""

from training.sugarcane.main import main, parse_args, set_seed

if __name__ == "__main__":
    main()
