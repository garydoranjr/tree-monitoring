"""Check the portal's English and Spanish strings against each other and the pages.

    python portal/tools/check_strings.py

It checks four things:
- strings.en.js and strings.es.js have the same keys;
- both languages use the same {placeholders} in each string;
- every key the pages use exists: data-i18n* attributes in the HTML and
  t('literal.key') calls in the JS;
- for a key built at run time, `prefix.${...}`, some key starts with the prefix.

It exits 1 if anything is wrong. The strings files are read as text: one
entry per line, `'key': 'text',` or `'key': {one: '...', other: '...'},`.
"""
import re
import sys
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / 'static'
ENTRY = re.compile(r"""^\s*'([\w.]+)':\s*(.+?),?\s*$""")
PLACEHOLDER = re.compile(r'\{(\w+)\}')
HTML_KEY = re.compile(r'data-i18n(?:-[\w-]+)?="([\w.]+)"')
JS_KEY = re.compile(r"""\bt\(\s*'([\w.]+)'""")
# Any template literal that starts like a key: `lab.reason.${...}`.
JS_PREFIX = re.compile(r"""`([a-z]+\.[\w.]*)\$\{""")
# A ternary inside t(): t(x ? 'a.key' : 'b.key').
JS_TERNARY = re.compile(r"""\bt\([^()]*?\?\s*'([\w.]+)'\s*:\s*'([\w.]+)'""")


def load(lang):
    table = {}
    for n, line in enumerate((STATIC / 'shared' / f'strings.{lang}.js').read_text().splitlines(), 1):
        m = ENTRY.match(line)
        if m:
            if m.group(1) in table:
                print(f'strings.{lang}.js:{n}: {m.group(1)} is defined twice')
            table[m.group(1)] = set(PLACEHOLDER.findall(m.group(2)))
    return table


def main():
    en, es = load('en'), load('es')
    problems = []
    for key in sorted(en.keys() - es.keys()):
        problems.append(f'missing in Spanish: {key}')
    for key in sorted(es.keys() - en.keys()):
        problems.append(f'only in Spanish: {key}')
    for key in sorted(en.keys() & es.keys()):
        if en[key] != es[key]:
            problems.append(f'placeholders differ in {key}: en {sorted(en[key])}, es {sorted(es[key])}')

    used, prefixes = {}, {}
    namespaces = {k.split('.')[0] for k in en}
    for path in sorted(STATIC.rglob('*')):
        if path.suffix not in ('.html', '.js') or path.name.startswith('strings.') or path.name == 'i18n.js':
            continue
        text = path.read_text()
        where = path.relative_to(STATIC)
        keys = HTML_KEY.findall(text) + JS_KEY.findall(text)
        keys += [k for pair in JS_TERNARY.findall(text) for k in pair]
        for key in keys:
            used.setdefault(key, where)
        for prefix in JS_PREFIX.findall(text):
            if prefix.split('.')[0] in namespaces:
                prefixes.setdefault(prefix, where)
    for key, where in sorted(used.items()):
        if key not in en:
            problems.append(f'{where}: uses {key}, which strings.en.js does not have')
    for prefix, where in sorted(prefixes.items()):
        if not any(k.startswith(prefix) for k in en):
            problems.append(f'{where}: builds keys from {prefix}…, and no key starts with it')

    unused = [k for k in en if k not in used and not any(k.startswith(p) for p in prefixes)]
    for key in unused:
        print(f'not used (fine if on purpose): {key}')
    for p in problems:
        print(p)
    print(f'{len(en)} English and {len(es)} Spanish strings; {len(used)} keys used by name, '
          f'{len(prefixes)} built at run time; {len(problems)} problems.')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
