"""Reproduce the frozen verification benchmark in an isolated output directory."""
from pathlib import Path
import argparse, shutil, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
FILES=['astroscout/ato.py','astroscout/ato_v2.py','astroscout/apes.py','scripts/replay_ato_v2.py','scripts/replay_trace.py','scripts/macro_revision.py','scripts/revision_experiments.py','scripts/benchmark_apes.py','scripts/replay_ato.py']
def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();dst=a.output.resolve()
 if dst.exists() and any(dst.iterdir()):p.error('choose an empty output directory')
 for name in FILES:
  out=dst/'code'/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,out)
 shutil.copytree(ROOT/'research/verification-replay/trace_rest',dst/'results/trace_rest')
 for phase in ('dev','eval'):
  subprocess.run([sys.executable,'-m','scripts.revision_experiments',phase],cwd=dst/'code',check=True)
 print(dst/'results/revision')
if __name__=='__main__':main()
