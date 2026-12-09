import sys
from pathlib import Path

# Project root add korlam jate `from src...` import kaj kore
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
