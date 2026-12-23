#!/usr/bin/env python
"""Turn the Overleaf paper (main.tex) into text blocks for its Google Doc tab.

Collaborators edit a Google Doc copy of the paper, so its text has to be made
from main.tex the same way every time: the text of a past commit is the common
ancestor when merging edits from the two sides.

  text      print the paper as plain text, one block per paragraph
  compare   show how the text of the Google Doc tab differs from the paper
  style     make the Google Docs requests that format freshly inserted text

The text itself is inserted with the Google Docs connector. compare and style
read the JSON that the connector's read_doc saves.

Section, figure and table numbers and citations are resolved from the .aux and
.bbl files of a LaTeX build (--build). Figures and tables become a
placeholder line and their caption. Italics (species names) are not carried over.

Typical usage:
    python scripts/paper_to_gdoc.py text --build BUILD > paper.txt
    python scripts/paper_to_gdoc.py compare --build BUILD --doc read_doc.json
"""
import difflib
import itertools
import json
import re
from pathlib import Path

import click

TAB = 't.gzr6c9z7hb3y'      # 'Observability paper (Overleaf mirror)'
PAPER = Path.home() / 'Documents/phenology-from-space'
SUBS = [(r'\sqm{}', ' m²'), (r'\sqm', ' m²'), (r'\copyright{}', '©'), (r'\copyright', '©'),
        (r'\times', '×'), (r'\le', '≤'), (r'\beta', 'β'), (r'\,', ' '), (r'\ ', ' '),
        (r'\%', '%'), (r'\_', '_'), (r'\&', '&'), (r'\#', '#'), ('10^{-4}', '10⁻⁴'),
        ('r^2', 'r²'), ('^2', '²'), ('_{50}', '50'), (r'\ge', '≥'), (r'\sim', '~'),
        (r'\linebreak', ' '), (r'\noindent', ''), (r'\centering', ''), (r'\par', ' ')]
NOTE = ('This tab holds the text of the Overleaf draft. Please edit and comment here; changes are carried '
        'over to Overleaf. Figures, tables and the reference list are in the Overleaf PDF. All detection '
        'results are provisional. Orange paragraphs are open tasks, and gray italic lines summarize a section.')
ACCENT = dict(zip('aeiou', 'áéíóú'))


def arg(s, i):
    """Text of the {...} group that starts at or after i, and the index after it."""
    i = s.index('{', i)
    depth = 0
    for j in range(i, len(s)):
        if s[j] in '{}' and s[j - 1] != '\\':
            depth += 1 if s[j] == '{' else -1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError(f'unclosed group: {s[i:i + 60]!r}')


class Converter:
    def __init__(self, paper, build):
        self.paper = Path(paper)
        src = (self.paper / 'main.tex').read_text()
        src = re.sub(r'(?<!\\)%.*', '', src)
        self.src = src
        aux = (Path(build) / 'main.aux').read_text()
        self.lab = {m[1]: m[2] for m in
                    re.finditer(r'\\newlabel\{([^}]*)\}\{\{(?:\\relax )?([^}]*)\}', aux)}
        self.cite = {}
        bbl = (Path(build) / 'main.bbl').read_text()
        for m in re.finditer(r'\\bibitem\[(.*?)\((\d{4}[a-z]?)\).*?\]\{([^}]*)\}', bbl, re.S):
            a = self.accents(m[1])
            a = re.sub(r'\\[a-zA-Z]+|[{}\\]', '', a).replace('~', ' ')
            self.cite[m[3]] = (re.sub(r'\s+', ' ', a).strip(), m[2])
        self.blocks = []
        self.n_todo = 0

    @staticmethod
    def accents(t):
        t = re.sub(r'\\~\{?n\}?', 'ñ', t)
        return re.sub(r"\\'\{?([aeiou])\}?", lambda m: ACCENT[m[1]], t)

    def clean(self, t):
        def cite(m):
            pre, post = [x or '' for x in (m[2], m[3])]
            if m[3] is None:            # one optional argument is a postnote
                pre, post = '', pre
            out = [self.cite[k.strip()] for k in m[4].split(',')]
            if m[1] == 'citet':
                return ' and '.join(f'{a} ({y})' for a, y in out)
            s = '; '.join(f'{a}, {y}' for a, y in out)
            s = (pre + ' ' if pre else '') + s + (', ' + post if post else '')
            return s if m[1] == 'citealp' else f'({s})'
        t = re.sub(r'\\(citep|citet|citealp)(?:\[([^\]]*)\])?(?:\[([^\]]*)\])?\{([^}]*)\}', cite, t)
        t = re.sub(r'\\ref\{([^}]*)\}', lambda m: self.lab[m[1]], t)
        t = re.sub(r'\\label\{[^}]*\}', '', t)
        t = re.sub(r'\\textsuperscript\{2\}', '²', t)
        t = self.accents(t)
        for _ in range(3):
            t = re.sub(r'\\(textit|emph|textbf|texttt|mathrm|text)\{([^{}]*)\}', r'\2', t)
        for a, b in SUBS:
            t = t.replace(a, b)
        t = t.replace('---', '—').replace('--', '–').replace('``', '“').replace("''", '”')
        t = t.replace('`', '‘').replace("'", '’').replace('~', ' ').replace('$', '')
        t = re.sub(r'(?<!\\)[{}]', '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        if '\\' in t:
            raise click.ClickException(f'unconverted LaTeX: {t[max(0, t.index(chr(92)) - 40):][:120]!r}')
        return t.replace(' m²', ' m²').replace('( m²', '(m²')

    def add(self, kind, text):
        if text:
            self.blocks.append((kind, text))

    def paragraphs(self, t, kind='body'):
        for p in re.split(r'\n\s*\n', t):
            self.add(kind, self.clean(p))

    def items(self, t, numbered=False):
        for it in re.split(r'\\item', t)[1:]:
            m = re.match(r'\s*\[(.*?)\]', it, re.S)
            head = self.clean(m[1]) + ' ' if m else ''
            self.add('number' if numbered else 'bullet',
                     head + self.clean(it[m.end():] if m else it))

    def figure(self, name, caption, label):
        self.add('figure', f'[Figure {self.lab[label]}: {name}.pdf, see the Overleaf PDF]')
        self.add('caption', f'Figure {self.lab[label]}. ' + self.clean(caption))

    def table(self, t):
        cap, _ = arg(t, t.index(r'\caption'))
        num = self.lab[re.search(r'\\label\{([^}]*)\}', t)[1]]
        self.add('caption', f'Table {num}. ' + self.clean(cap))
        self.add('figure', f'[Table {num}: see the Overleaf PDF]')

    def convert(self):
        s = self.src
        self.add('title', self.clean(arg(s, s.index(r'\title{'))[0]))
        names = re.findall(r'\\author(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}', s)
        self.add('body', ', '.join(self.clean(re.sub(r'\\(corref|fnref)\{[^}]*\}', '', a)) for a in names))
        self.add('gist', NOTE)
        env = lambda n: re.search(rf'\\begin\{{{n}\}}(.*?)\\end\{{{n}\}}', s, re.S)[1]
        self.add('h1', 'Abstract')
        self.paragraphs(env('abstract'))
        self.add('h1', 'Highlights')
        self.items(env('highlights'))
        self.add('body', 'Keywords: ' + self.clean(env('keyword').replace(r'\sep', ';')).replace(' ;', ';'))
        s = s[s.index(r'\section{Introduction}'):s.index(r'\end{document}')]
        s = re.sub(r'\\bibliography(style)?\{[^}]*\}|\\clearpage|\\setcounter\{[^}]*\}\{\d+\}', '', s)
        s = re.sub(r'\\renewcommand\{\\thefigure\}.*', '', s)
        i = s.find(r'\newcommand{\suppfig}')
        s = s[:i] + s[s.index(r'\end{figure}}', i) + len(r'\end{figure}}'):]
        sec, sub, app = 0, 0, False
        token = re.compile(r'\\(section\*?|subsection|gist|TODO|suppfig|appendix|begin)(?![a-zA-Z])')
        i = 0
        while True:
            m = token.search(s, i)
            self.paragraphs(s[i:m.start() if m else len(s)])
            if not m:
                return self.blocks
            c, i = m[1], m.end()
            if c == 'appendix':
                sec, app = 0, True
            elif c == 'section*':
                t, i = arg(s, i)
                self.add('h1', self.clean(t))
            elif c == 'section':
                t, i = arg(s, i)
                sec, sub = sec + 1, 0
                self.add('h1', (f'Appendix {chr(64 + sec)}. ' if app else f'{sec}. ') + self.clean(t))
            elif c == 'subsection':
                t, i = arg(s, i)
                sub += 1
                self.add('h2', f'{sec}.{sub}. ' + self.clean(t))
            elif c == 'gist':
                t, i = arg(s, i)
                self.add('gist', 'Summary: ' + self.clean(t))
            elif c == 'TODO':
                a, i = arg(s, i)
                b, i = arg(s, i)
                self.n_todo += 1
                self.add('todo', f'TODO {self.n_todo}: {self.clean(a)}. {self.clean(b)}')
            elif c == 'suppfig':
                a, i = arg(s, i)
                b, i = arg(s, i)
                l, i = arg(s, i)
                self.figure(a, b, l)
            else:
                name, i = arg(s, i)
                j = s.index(rf'\end{{{name}}}', i)
                t, i = s[i:j], j + len(rf'\end{{{name}}}')
                if name == 'figure':
                    f = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', t)[1]
                    self.figure(f, arg(t, t.index(r'\caption'))[0],
                                re.search(r'\\label\{(fig:[^}]*)\}', t)[1])
                elif name == 'table':
                    self.table(t)
                elif name in ('itemize', 'enumerate'):
                    self.items(t, name == 'enumerate')
                else:
                    raise click.ClickException(f'unknown environment {name}')


GRAY = {'color': {'rgbColor': {'red': 0.4, 'green': 0.4, 'blue': 0.4}}}
ORANGE = {'color': {'rgbColor': {'red': 1, 'green': 0.9, 'blue': 0.8}}}


def load_tab(path, tab):
    """Revision id and (start, end, text) of the paragraphs of a tab, from saved read_doc JSON."""
    d = json.loads(Path(path).read_text())
    d = d.get('content', d)

    def walk(tabs):
        for t in tabs:
            yield t
            yield from walk(t.get('childTabs', []))
    body = next(t for t in walk(d['tabs']) if t['tabProperties']['tabId'] == tab)
    pars = []
    for e in body['documentTab']['body']['content']:
        if 'paragraph' in e:
            t = ''.join(x.get('textRun', {}).get('content', '') for x in e['paragraph']['elements'])
            if t.strip():
                pars.append((e['startIndex'], e['endIndex'], t.rstrip('\n')))
    return d['revisionId'], pars


def style(kinds, pars, tab):
    """Requests that format the paragraphs of a tab by kind; neighbors of a kind share one."""
    rng = lambda a, b: {'startIndex': a, 'endIndex': b, 'tabId': tab}
    req = [{'updateParagraphStyle': {'range': rng(pars[0][0], pars[-1][1]), 'paragraphStyle': {
        'spaceBelow': {'magnitude': 8, 'unit': 'PT'}}, 'fields': 'spaceBelow'}}]
    for kind, run in itertools.groupby(zip(kinds, pars), key=lambda x: x[0]):
        run = [p for _, p in run]
        r = rng(run[0][0], run[-1][1])
        named = {'title': 'TITLE', 'h1': 'HEADING_1', 'h2': 'HEADING_2'}.get(kind)
        if named:
            req.append({'updateParagraphStyle': {'range': r, 'paragraphStyle': {
                'namedStyleType': named, 'keepWithNext': True},
                'fields': 'namedStyleType,keepWithNext'}})
        elif kind == 'gist':
            req.append({'updateTextStyle': {'range': r, 'textStyle': {
                'italic': True, 'foregroundColor': GRAY}, 'fields': 'italic,foregroundColor'}})
        elif kind == 'todo':
            req.append({'updateTextStyle': {'range': r, 'textStyle': {
                'backgroundColor': ORANGE}, 'fields': 'backgroundColor'}})
        elif kind in ('bullet', 'number'):
            req.append({'createParagraphBullets': {'range': r, 'bulletPreset':
                        'BULLET_DISC_CIRCLE_SQUARE' if kind == 'bullet'
                        else 'NUMBERED_DECIMAL_ALPHA_ROMAN'}})
    return req


@click.group()
def cli():
    pass


paper_opt = click.option('--paper', type=click.Path(exists=True, path_type=Path), default=PAPER,
                         show_default=True, help='Paper repository.')
build_opt = click.option('--build', type=click.Path(exists=True, path_type=Path), required=True,
                         help='Folder with main.aux and main.bbl.')


@cli.command()
@paper_opt
@build_opt
def text(paper, build):
    """Print the paper as plain text."""
    for kind, t in Converter(paper, build).convert():
        click.echo(t)


doc_opt = click.option('--doc', type=click.Path(exists=True, path_type=Path), required=True,
                       help='Saved read_doc JSON.')
tab_opt = click.option('--tab', default=TAB, show_default=True, help='Tab id.')


@cli.command()
@paper_opt
@build_opt
@doc_opt
@tab_opt
def compare(paper, build, doc, tab):
    """Show how the text of the tab (+) differs from the paper (-)."""
    a = [t for _, t in Converter(paper, build).convert()]
    b = [t for *_, t in load_tab(doc, tab)[1]]
    n = 0
    for line in difflib.unified_diff(a, b, 'paper', 'gdoc', lineterm='', n=0):
        click.echo(line)
        n += 1
    click.echo(f'{len(a)} paragraphs in the paper, {len(b)} in the tab, '
               + ('differences above' if n else 'identical'))


@cli.command('style')
@paper_opt
@build_opt
@doc_opt
@tab_opt
def style_cmd(paper, build, doc, tab):
    """Print the update_doc arguments that format the tab; its text must match the paper."""
    blocks = Converter(paper, build).convert()
    rev, pars = load_tab(doc, tab)
    if [t for _, t in blocks] != [t for *_, t in pars]:
        raise click.ClickException('the text differs; run compare')
    click.echo(json.dumps({'requests': style([k for k, _ in blocks], pars, tab),
                           'writeControl': {'requiredRevisionId': rev}}, separators=(',', ':')))


if __name__ == '__main__':
    cli()
