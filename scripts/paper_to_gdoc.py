#!/usr/bin/env python
"""Turn the Overleaf paper (main.tex) into text blocks for its Google Doc tab.

Collaborators edit a Google Doc copy of the paper, so its text has to be made
from main.tex the same way every time: the text of a past commit is the common
ancestor when merging edits from the two sides.

  text      print the paper as plain text, one block per paragraph
  compare   show how the text of the Google Doc tab differs from the paper
  update    make the Google Docs requests that bring the tab up to date

The requests are sent with the Google Docs connector's update_doc. compare and
update read the JSON that the connector's read_doc saves. update changes only
the words that differ, so comments keep their place; merge the collaborators'
edits into main.tex first, or it will undo them.

Section, figure and table numbers and citations are resolved from the .aux and
.bbl files of a LaTeX build (--build). A figure is an image and its caption, and
a table is a placeholder line and its caption. Italics (species names) are not
carried over. Google Docs fetches images from a URL: upload the PNGs in a private
Google Doc (a .docx made with pandoc), read that doc, and give update a JSON file
of figure name to contentUri (--images). The URLs expire within the hour.

Typical usage:
    python scripts/paper_to_gdoc.py text --build BUILD > paper.txt
    python scripts/paper_to_gdoc.py compare --build BUILD --doc read_doc.json
    python scripts/paper_to_gdoc.py update --build BUILD --doc read_doc.json --images uris.json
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
WIDTH = {'registration_shifts': 330}      # points, for images taller than wide; others fill the page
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


def image_key(caption):
    """Text that stands for the image above a caption, whatever the figure's number."""
    return '[image] ' + re.sub(r'^Figure S?\d+\. ', '', caption)[:120]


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
        self.images = {}        # image key: figure name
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
        cap = f'Figure {self.lab[label]}. ' + self.clean(caption)
        self.images[image_key(cap)] = name
        self.add('image', image_key(cap))
        self.add('caption', cap)

    def table(self, t):
        cap, _ = arg(t, t.index(r'\caption'))
        num = self.lab[re.search(r'\\label\{([^}]*)\}', t)[1]]
        self.add('caption', f'Table {num}. ' + self.clean(cap))
        self.add('figure', f'[Table {num}: see the Overleaf PDF]')

    def convert(self):
        s = self.src
        self.add('title', self.clean(arg(s, s.index(r'\title{'))[0]))
        authors = [(k, self.clean(re.sub(r'\\(corref|fnref)\{[^}]*\}', '', a))) for k, a in
                   re.findall(r'\\author\[([^\]]*)\]\{((?:[^{}]|\{[^{}]*\})*)\}', s)]
        # the note on the order is only in the Google Doc
        names = [a for _, a in authors]
        self.add('body', f"{', '.join(names[:2])}, then alphabetically: {', '.join(names[2:])}")
        orgs = dict(re.findall(r'\\affiliation\[(\w+)\]\{organization=\{([^}]*)\}', s))
        self.add('body', 'Affiliations: ' + '; '.join(
            f"{self.clean(orgs[k])} ({', '.join(a for j, a in authors if j == k)})"
            for k in dict.fromkeys(k for k, _ in authors)))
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
            if any('inlineObjectElement' in x for x in e['paragraph']['elements']):
                pars.append([e['startIndex'], e['endIndex'], None])
            elif t.strip():
                pars.append([e['startIndex'], e['endIndex'], t.rstrip('\n')])
    for i, p in enumerate(pars):
        if p[2] is None:
            p[2] = image_key(pars[i + 1][2] or '') if i + 1 < len(pars) else '[image]'
    return d['revisionId'], pars


def similar(a, b):
    if a.startswith('[') or b.startswith('['):
        return 0
    m = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
    return m.ratio() if m.quick_ratio() > 0.5 else 0


def align(old, new):
    """Pairs (i, j) of paragraphs to edit in place, in order, that share the most words."""
    best = [[(0, [])] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in range(1, len(old) + 1):
        for j in range(1, len(new) + 1):
            s = similar(old[i - 1], new[j - 1])
            opts = [best[i - 1][j], best[i][j - 1]]
            if s > 0.5:
                v, p = best[i - 1][j - 1]
                opts.append((v + s, p + [(i - 1, j - 1)]))
            best[i][j] = max(opts, key=lambda x: x[0])
    return best[-1][-1][1]


class Update:
    """Requests that turn the paragraphs of a tab into the blocks, built from the last to the first."""

    def __init__(self, tab, pars, blocks, uris, images):
        self.tab, self.uris, self.images, self.req = tab, uris, images, []
        new = [t for _, t in blocks]
        old = [t for *_, t in pars]
        assert all(ord(c) < 0x10000 for t in old + new for c in t)     # indexes count UTF-16 units
        pairs = {}
        for op, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if op == 'equal':
                pairs.update(zip(range(a, b), range(c, d)))
            else:
                pairs.update({a + i: c + j for i, j in align(old[a:b], new[c:d])})
        # an old placeholder line above a paired caption becomes the image
        for i, k in list(pairs.items()):
            if i and k and i - 1 not in pairs and old[i - 1].startswith('[Figure ') \
                    and blocks[k - 1][0] == 'image':
                pairs[i - 1] = k - 1
        j = len(new)
        end = pars[-1][1]
        for i in reversed(range(len(old))):
            k = pairs.get(i)
            if k is None:
                self.req.append({'deleteContentRange': {'range': self.rng(*pars[i][:2])}})
                end = pars[i][0]
                continue
            self.insert(end, blocks[k + 1:j])
            j, end = k, pars[i][0]
            if old[i] == new[k]:
                continue
            if blocks[k][0] == 'image':
                self.req.append({'deleteContentRange': {'range': self.rng(end, end + len(old[i]))}})
                self.image(end, new[k])
            else:
                self.edit(end, old[i], new[k])
        self.insert(end, blocks[:j])

    def rng(self, a, b):
        return {'startIndex': a, 'endIndex': b, 'tabId': self.tab}

    def edit(self, start, old, new):
        a, b = re.findall(r'\s+|[^\s]+', old), re.findall(r'\s+|[^\s]+', new)
        at = [0, *itertools.accumulate(map(len, a))]
        ops = []
        for op, i, k, m, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == 'equal':
                continue
            if ops and i - ops[-1][1] <= 5:     # one request for changes a word or two apart
                ops[-1][1::2] = k, n
            else:
                ops.append([i, k, m, n])
        for i, k, m, n in reversed(ops):
            text = ''.join(b[m:n])
            if text:        # after the old words, so that it takes on their style
                self.req.append({'insertText': {'location': {'index': start + at[k], 'tabId': self.tab},
                                                'text': text}})
            if k > i:
                self.req.append({'deleteContentRange': {'range': self.rng(start + at[i], start + at[k])}})

    def insert(self, at, blocks):
        """New paragraphs at an index: the text in one request, reset to plain, then styled by kind."""
        if not blocks:
            return
        line = ['\n' if k == 'image' else t + '\n' for k, t in blocks]
        self.req.append({'insertText': {'location': {'index': at, 'tabId': self.tab}, 'text': ''.join(line)}})
        r = self.rng(at, at + sum(map(len, line)))
        self.req += [{'deleteParagraphBullets': {'range': r}},
                     {'updateParagraphStyle': {'range': r, 'paragraphStyle': {
                         'namedStyleType': 'NORMAL_TEXT', 'spaceBelow': {'magnitude': 8, 'unit': 'PT'},
                         # the doc's normal text style has a hanging indent
                         'indentStart': {'magnitude': 0, 'unit': 'PT'},
                         'indentFirstLine': {'magnitude': 0, 'unit': 'PT'}},
                         'fields': 'namedStyleType,spaceBelow,keepWithNext,indentStart,indentFirstLine'}},
                     {'updateTextStyle': {'range': r, 'textStyle': {},
                                          'fields': 'italic,bold,foregroundColor,backgroundColor'}}]
        starts = [at + n for n in itertools.accumulate(map(len, line), initial=0)]
        for (kind, _), i, j in zip(blocks, starts, starts[1:]):
            r = self.rng(i, j)
            named = {'title': 'TITLE', 'h1': 'HEADING_1', 'h2': 'HEADING_2'}.get(kind)
            if named or kind == 'image':
                self.req.append({'updateParagraphStyle': {'range': r, 'paragraphStyle': {
                    'keepWithNext': True, **({'namedStyleType': named} if named else {})},
                    'fields': 'keepWithNext' + (',namedStyleType' if named else '')}})
            elif kind in ('gist', 'todo'):
                self.req.append({'updateTextStyle': {'range': r, 'textStyle': {
                    'italic': True, 'foregroundColor': GRAY} if kind == 'gist' else {'backgroundColor': ORANGE},
                    'fields': 'italic,foregroundColor' if kind == 'gist' else 'backgroundColor'}})
            elif kind in ('bullet', 'number'):
                self.req.append({'createParagraphBullets': {'range': r, 'bulletPreset':
                                 'BULLET_DISC_CIRCLE_SQUARE' if kind == 'bullet'
                                 else 'NUMBERED_DECIMAL_ALPHA_ROMAN'}})
        for (kind, text), i in reversed(list(zip(blocks, starts))):
            if kind == 'image':
                self.image(i, text)

    def image(self, at, key):
        self.req.append({'insertInlineImage': {
            'location': {'index': at, 'tabId': self.tab}, 'uri': self.uris[self.images[key]],
            'objectSize': {'width': {'magnitude': WIDTH.get(self.images[key], 468), 'unit': 'PT'}}}})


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


@cli.command()
@paper_opt
@build_opt
@doc_opt
@tab_opt
@click.option('--images', type=click.Path(exists=True, path_type=Path), required=True,
              help='JSON of figure name to image URL.')
def update(paper, build, doc, tab, images):
    """Print the update_doc arguments that bring the tab up to date with the paper."""
    conv = Converter(paper, build)
    blocks = conv.convert()
    rev, pars = load_tab(doc, tab)
    req = Update(tab, pars, blocks, json.loads(images.read_text()), conv.images).req
    click.echo(json.dumps({'requests': req, 'writeControl': {'requiredRevisionId': rev}},
                          separators=(',', ':'), ensure_ascii=False))


if __name__ == '__main__':
    cli()
