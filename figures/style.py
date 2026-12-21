"""Typesetting and common helpers of the paper figures.

All text in the figures is set by LaTeX in the fonts of the paper (Computer Modern, with amsmath and amssymb).  Call ``apply()``
at the start of every figure script.  Without a LaTeX installation the figures fall back to matplotlib's own Computer Modern
mathtext, which looks very close.

Two details that make the LaTeX route work on small TeX installations:

* matplotlib's usetex preamble loads the package ``type1cm``; if it is missing, ``figures/tex/type1cm.sty`` stands in for it.
* if ``dvipng`` is missing, a figure saved as ``.png`` is written as a PDF first and rasterised with ``pdftoppm`` (poppler).
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.axes      # noqa: E402
import matplotlib.figure    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'                         # the processed results shipped with the repository
OUT = ROOT / 'figures' / 'output'            # where the figure scripts write their PDFs
TEX = Path(__file__).resolve().parent / 'tex'

# unicode characters that may appear in labels, set as in the paper
_UNICODE = {'2265': r'\geq', '2264': r'\leq', '2192': r'\to', '00D7': r'\times', '221E': r'\infty', '2248': r'\approx',
            '223C': r'\sim', '00B7': r'\cdot', '00B1': r'\pm', '221D': r'\propto', '03B1': r'\alpha', '03B2': r'\beta',
            '03B3': r'\gamma', '03BA': r'\kappa', '03BB': r'\lambda', '03C4': r'\tau', '03C9': r'\omega', '03C1': r'\rho'}
PREAMBLE = '\n'.join([r'\usepackage{amsmath}', r'\usepackage{amssymb}']
                     + [rf'\DeclareUnicodeCharacter{{{k}}}{{\ensuremath{{{v}}}}}' for k, v in _UNICODE.items()])
_orig_savefig = matplotlib.figure.Figure.savefig
_orig_text = matplotlib.axes.Axes.text


def _savefig(self, fname, *args, **kwargs):
    """Figure.savefig; with usetex on and no dvipng, a .png is rasterised from a PDF by pdftoppm."""
    is_png = isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith('.png')
    pdftoppm = shutil.which('pdftoppm')
    if not (is_png and matplotlib.rcParams['text.usetex'] and shutil.which('dvipng') is None and pdftoppm):
        return _orig_savefig(self, fname, *args, **kwargs)
    dpi = kwargs.pop('dpi', None) or matplotlib.rcParams['savefig.dpi']
    if dpi == 'figure':
        dpi = self.dpi
    kwargs.pop('format', None)
    with tempfile.TemporaryDirectory() as td:
        pdf = Path(td) / 'figure.pdf'
        _orig_savefig(self, pdf, *args, **kwargs)
        subprocess.run([pdftoppm, '-png', '-r', str(int(round(float(dpi)))), '-singlefile', str(pdf), str(fname)[:-4]], check=True)


def _text(self, x, y, s, *args, **kwargs):
    """Axes.text, with bold text (fontweight='bold', e.g. the panel labels) set as \\textbf: LaTeX ignores matplotlib's weight."""
    w = kwargs.get('fontweight', kwargs.get('weight'))
    if matplotlib.rcParams['text.usetex'] and w in ('bold', 'heavy', 700, 800, 900) and isinstance(s, str) and not s.startswith('\\textbf'):
        s = '\\textbf{' + s + '}'
    return _orig_text(self, x, y, s, *args, **kwargs)


def apply():
    """Switch matplotlib to the paper's typesetting (idempotent): LaTeX if available, else Computer Modern mathtext."""
    if shutil.which('latex'):
        tex = str(TEX)
        paths = os.environ.get('TEXINPUTS', '')
        if tex not in paths.split(os.pathsep):
            # the empty entry (the system tree) comes before the stand-in, so it is used only if type1cm is not installed
            os.environ['TEXINPUTS'] = paths + os.pathsep + os.pathsep + tex
        matplotlib.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['serif'],
                                    'font.sans-serif': ['helvetica'], 'font.monospace': ['courier'],
                                    'text.latex.preamble': PREAMBLE, 'axes.unicode_minus': True})
    else:
        matplotlib.rcParams.update({'text.usetex': False, 'mathtext.fontset': 'cm', 'font.family': 'serif',
                                    'font.serif': ['CMU Serif', 'DejaVu Serif'], 'axes.unicode_minus': True})
    matplotlib.figure.Figure.savefig = _savefig
    matplotlib.axes.Axes.text = _text


def panel(i):
    """Panel label of the paper: (a), (b), ..."""
    return f'({chr(ord("a") + i)})'


def save(fig, name, png=False):
    """Write figures/output/<name>.pdf (and .png if asked) and return the PDF's path."""
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f'{name}.pdf'
    fig.savefig(pdf)
    if png:
        fig.savefig(OUT / f'{name}.png', dpi=200)
    return pdf
