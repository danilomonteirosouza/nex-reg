import subprocess,sys
mapping={
"run_full_study":"run","reproduce_granite":"reproduce-granite","run_nexreg":"run-nexreg","compare_granite_nexreg":"compare",
"run_statistics":"statistics","generate_tables":"tables","generate_figures":"figures","run_audits":"audit"}
subprocess.run([sys.executable,"main.py",mapping["compare_granite_nexreg"]],check=True)
