"""Redraw every figure of the paper into figures/output/.

    python figures/make_all.py            # all figures
    python figures/make_all.py 3 11       # only Figs. 3 and 11

Each figure script reads only the processed results in data/.  Fig. 7 (a TikZ drawing) is compiled with pdflatex if it is
installed and skipped otherwise.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'


def figure_files(numbers=None):
    files = sorted(HERE.glob('fig[0-9][0-9]_*.py')) + sorted(HERE.glob('fig[0-9][0-9]_*.tex'))
    files.sort(key=lambda f: f.name)
    if numbers:
        files = [f for f in files if int(f.name[3:5]) in numbers]
    return files


def main():
    numbers = {int(a) for a in sys.argv[1:]}
    OUT.mkdir(exist_ok=True)
    failed = []
    for f in figure_files(numbers):
        t0 = time.time()
        if f.suffix == '.tex':
            if shutil.which('pdflatex') is None:
                print(f'{f.name}: skipped (pdflatex not found)')
                continue
            cmd = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-output-directory', str(OUT), str(f)]
        else:
            cmd = [sys.executable, str(f)]
        r = subprocess.run(cmd, cwd=HERE.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        status = 'ok' if r.returncode == 0 else 'FAILED'
        print(f'{f.name}: {status} ({time.time() - t0:.0f} s)')
        if r.returncode != 0:
            failed.append(f.name)
            print(r.stdout[-2000:])
    for ext in ('aux', 'log'):                       # LaTeX by-products of Fig. 7
        for p in OUT.glob(f'*.{ext}'):
            p.unlink()
    if failed:
        sys.exit(f'failed: {", ".join(failed)}')


if __name__ == '__main__':
    main()
