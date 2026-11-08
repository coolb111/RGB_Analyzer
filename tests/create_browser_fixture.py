"""Write synthetic browser-test files to the directory supplied on the CLI."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_automatic import fixture, image_bytes

directory = Path(sys.argv[1]).resolve()
directory.mkdir(parents=True, exist_ok=True)
(directory/'synthetic.zip').write_bytes(fixture())
(directory/'no-scores.zip').write_bytes(fixture(with_csv=False))
(directory/'image.png').write_bytes(image_bytes(5))
print(directory)
