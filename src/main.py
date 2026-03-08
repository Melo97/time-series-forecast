"""
Pipeline entry point.
Run: python src/main.py
"""

from ingestion.eia_client import run_ingestion

if __name__ == "__main__":
    run_ingestion()
