"""Code-as-policy entry point: a digital twin of the scene, posed from the cameras, driven by a behaviour tree."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "cap_vendor")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from classical.serve import main  # noqa: E402

if __name__ == "__main__":
    main()
