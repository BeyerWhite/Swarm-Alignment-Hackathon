"""Queue 6 (M-A9) entry point for the G1 measurement stages: couzin_followup.py unchanged, with the retired-model stop
(couzin_guard404) installed first. Usage (through chase_paced.py): couzin_g2d_fu <couzin_followup args>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import couzin_guard404      # noqa: F401  (installs the stop)
import couzin_followup


def main():
    couzin_followup.main()


if __name__ == "__main__":
    main()
