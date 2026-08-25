from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[3]
def load_yaml(path):
    p=Path(path); p=p if p.is_absolute() else ROOT/p
    with p.open() as f:return yaml.safe_load(f)
