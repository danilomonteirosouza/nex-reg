from __future__ import annotations
import argparse, json, sys, shutil, os, stat, time
from pathlib import Path
from nexreg.application.study import run_bike_combo, run_bike_benchmark, ROOT
from nexreg.protocols.granite.auxiliary import run_kin8nm_auxiliary, run_diabetes_auxiliary
from nexreg.protocols.granite.scalability import run_scalability
from nexreg.application.synthetic_study import run_synthetic_controls
from nexreg.application.reporting import generate_statistics, generate_tables, generate_figures
from nexreg.audit.checks import architecture_audit, write_json
from nexreg.protocols.granite.constants import PAPER_ALPHA, CODE_ALPHA
from nexreg.infrastructure.progress import progress, format_duration


def _validation_matrix():
    # Coverage matrix: every model and pair is exercised without calling the research full profile.
    cases = [("gbt", "PDP_vs_ICE"), ("rf", "PureRisk_vs_FullRisk"), ("mlp", "PDP_vs_Mplot"), ("gbt", "PFI_vs_CFI")]
    frames = []
    for i, (m, p) in enumerate(cases):
        frames.append(run_bike_combo(m, i % 2, p, PAPER_ALPHA, tune=False, validation=True, train_bg_size=70, test_bg_size=80))
    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    out = ROOT / "outputs/validation/matrix.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def _remove_readonly(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except Exception:
        pass


def _clear_directory_contents(target: Path):
    """Best-effort cleanup for Windows/OneDrive.

    Files from prior runs must be removed. Empty directories may remain if a
    sync client blocks their deletion; this is harmless because the new run
    recreates the directory structure and writes fresh artifacts.
    """
    if not target.exists():
        return
    for child in list(target.iterdir()):
        if child.is_symlink() or child.is_file():
            try:
                os.chmod(child, stat.S_IWRITE | stat.S_IREAD)
            except Exception:
                pass
            last_err = None
            for _ in range(3):
                try:
                    child.unlink()
                    last_err = None
                    break
                except FileNotFoundError:
                    last_err = None
                    break
                except PermissionError as e:
                    last_err = e
                    time.sleep(0.25)
            if last_err is not None:
                raise last_err
        elif child.is_dir():
            try:
                shutil.rmtree(child, onerror=_remove_readonly)
            except PermissionError:
                # Recursively clear files first; if an empty directory itself is locked,
                # we tolerate it so long as stale result files are gone.
                _clear_directory_contents(child)
                try:
                    child.rmdir()
                except PermissionError:
                    pass


def _reset_study_outputs():
    outputs = ROOT / "outputs"
    legacy = ROOT / "src" / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    _clear_directory_contents(outputs)
    if legacy.exists():
        _clear_directory_contents(legacy)
        try:
            shutil.rmtree(legacy, onerror=_remove_readonly)
        except PermissionError:
            pass


def cmd_run(args):
    started = time.perf_counter()
    _reset_study_outputs()
    progress("previous outputs cleared", tag="STUDY")
    progress("FULL STUDY START", tag="STUDY")
    progress("[1/8] Bike/Table-5 benchmark", tag="STUDY")
    df = run_bike_benchmark(alpha=PAPER_ALPHA, tune=True, isolate=True)
    progress("[2/8] Kin8nm auxiliary experiment", tag="STUDY")
    run_kin8nm_auxiliary(False)
    progress("[3/8] Diabetes auxiliary experiment", tag="STUDY")
    run_diabetes_auxiliary(False)
    progress("[4/8] Synthetic controls", tag="STUDY")
    run_synthetic_controls(False)
    progress("[5/8] Scalability track", tag="STUDY")
    run_scalability(False)
    progress("[6/8] Paired statistics", tag="STUDY")
    generate_statistics()
    progress("[7/8] Tables and figures", tag="STUDY")
    generate_tables(); generate_figures()
    progress("[8/8] Audits", tag="STUDY")
    cmd_audit(args)
    progress(f"FULL STUDY DONE | Table-5 rows={len(df)} | elapsed={format_duration(time.perf_counter()-started)}", tag="STUDY")


def cmd_audit(args):
    result = {"architecture": architecture_audit(ROOT), "paper_code_mismatch": {"paper_alpha": PAPER_ALPHA, "official_script_alpha": CODE_ALPHA, "status": "RECORDED"}}
    write_json(result, ROOT / "outputs/audits/audit.json")
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(prog="nexreg")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("compare")
    sub.add_parser("reproduce-granite")
    sub.add_parser("run-nexreg")
    sub.add_parser("statistics"); sub.add_parser("tables"); sub.add_parser("figures"); sub.add_parser("audit")
    sub.add_parser("scalability"); sub.add_parser("validate"); sub.add_parser("validate-matrix")
    w = sub.add_parser("worker")
    w.add_argument("--model", required=True); w.add_argument("--seed", type=int, required=True); w.add_argument("--pair", required=True)
    w.add_argument("--alpha", type=float, default=PAPER_ALPHA); w.add_argument("--method", default="both", choices=["both", "GRANITE", "NEX-REG"])
    w.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "worker":
        run_bike_combo(a.model, a.seed, a.pair, a.alpha, True, False, out_file=a.out, method_filter=a.method); return
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd in ("compare", "reproduce-granite", "run-nexreg"):
        method = {"compare": "both", "reproduce-granite": "GRANITE", "run-nexreg": "NEX-REG"}[a.cmd]
        df = run_bike_benchmark(method_filter=method, alpha=PAPER_ALPHA, tune=True, isolate=True)
        print(df.to_string(index=False)); return
    if a.cmd == "statistics":
        print(generate_statistics().to_string(index=False)); return
    if a.cmd == "tables":
        print(generate_tables().to_string(index=False)); return
    if a.cmd == "figures":
        print(generate_figures()); return
    if a.cmd == "audit":
        cmd_audit(a); return
    if a.cmd == "scalability":
        print(run_scalability(False).to_string(index=False)); return
    if a.cmd == "validate":
        df = run_bike_combo("gbt", 0, "PDP_vs_ICE", PAPER_ALPHA, False, True, 70, 80, ROOT / "outputs/validation/smoke.csv")
        print(df.to_string(index=False)); return
    if a.cmd == "validate-matrix":
        print(_validation_matrix().to_string(index=False)); return


if __name__ == "__main__":
    main()
