import subprocess, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def test_cli_audit():
    env = {**os.environ, 'PYTHONPATH': str(ROOT/'src')}
    r = subprocess.run([sys.executable, 'main.py', 'audit'], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0
    assert 'RECORDED' in r.stdout


def test_full_run_cleanup_removes_previous_outputs(tmp_path, monkeypatch):
    import nexreg.interfaces.cli as cli
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    (tmp_path/'outputs'/'runs').mkdir(parents=True)
    (tmp_path/'outputs'/'runs'/'old.csv').write_text('old')
    (tmp_path/'src'/'outputs'/'runs').mkdir(parents=True)
    (tmp_path/'src'/'outputs'/'runs'/'legacy.csv').write_text('legacy')
    cli._reset_study_outputs()
    assert (tmp_path/'outputs').is_dir()
    assert not (tmp_path/'outputs'/'runs'/'old.csv').exists()
    assert not (tmp_path/'src'/'outputs'/'runs'/'legacy.csv').exists()
