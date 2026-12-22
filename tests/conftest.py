import os
import sys
from pathlib import Path

# Make imports such as `from model import PlantCNN` work with the README layout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("GROQ_API_KEY", "test-key-not-used-for-network-calls")
