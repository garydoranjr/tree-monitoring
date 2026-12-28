#!/usr/bin/env python
"""Score layer 1 of the observability framework (is there a signal at the
canopy surface?) for every tree and shrub species of the BCI 50 ha plot.

One row per species alive in the 2015 census. Columns are grouped as
  census and stature   stems, basal area, largest stem, growth form, height
  mapped crowns        crowns and crown area in the 2020, 2022 and AVUELO maps
  leaf loss            Condit et al. 2000, the Park et al. 2025 leaf-cover
                       series, and our hand labels, then a combined class
  flowering            evidence (what was seen, by whom), then, apart from
                       it, inference
  passes               layer 1 for leaf loss and for flowering
Each group has *_source columns. Empty cells are unknown, not zero.

Definitions
  canopy species   a stem >= 30 cm DBH in the 2015 census (the canopy
                   definition of Condit et al. 2000), or a mapped crown in the
                   plot in any of the three maps
  leafless         < 35% of leaves left (Condit et al. 2000)
  fully deciduous  at least half of the trees become leafless (Condit), or
                   mean peak leaf loss >= 65% in the leaf-cover series
  partly           some crowns do, or mean peak leaf loss 40-65% (40% is the
                   evergreen/deciduous limit of Park et al. 2025)
  not              assessed by at least one source, and no source finds it
  Where the two sources differ the more deciduous one sets the class, and
  leaf_sources_disagree is set. "Not" by Condit et al. is mostly by omission:
  they list only the deciduous species, and 5 of 144 canopy species, not
  named, were not censused (leaf_not_by_omission).
  Hand labels of leafing (leafless = leafing <= 35% on two or more dates, with
  leaves before and after) are reported but do not set the class: they mark
  crowns of palms and of species evergreen in both sources as leafless, as
  misplaced outlines and lianas would. The run prints how often.

  flowering pass   hand-labeled as flowering in 3 or more crowns; "strong" if
                   these are also at least 20% of the species' labeled crowns

No source lists where on the tree each species flowers. "Seen from above"
rests on hand labels of drone images; ground records and trap catches do not
show that flowers are at the crown surface, and are never counted as a pass.

Needs Rscript to read the census (.rdata).
"""
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
F = Path('/Volumes/Earth03/flower')
CANOPY_DBH = 300          # mm
LEAFLESS = 35             # % of leaves
RECOVERED = 65
WATCHED = dict(crowns=5, dates=20, months=10)
MAPS = {'2020': ('stri/24784053/BCI_50ha_2020_08_01_crownmap_improved/'
                 'BCI_50ha_2020_08_01_crownmap_improved.shp'),
        '2022': ('stri/24784053/BCI_50ha_2022_09_29_crownmap_improved/'
                 'BCI_50ha_2022_09_29_crownmap_improved.shp')}

R_CODE = r'''
a <- commandArgs(TRUE); t <- tempdir()
for (k in c(4, 8)) {
  f <- sprintf("bci.tree%d.rdata", k)
  unzip(a[1], files = f, exdir = t, junkpaths = TRUE)
  load(file.path(t, f)); d <- get(sprintf("bci.tree%d", k))
  write.csv(d[, c("tag", "sp", "dbh", "status", "ba")],
            file.path(a[2], sprintf("tree%d.csv", k)), row.names = FALSE)
}'''


def load_census(tree_zip):
    """1995 and 2015 censuses as data frames (one row per tree)."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'read.R'
        script.write_text(R_CODE)
        subprocess.run(['Rscript', '--vanilla', str(script), str(tree_zip), tmp], check=True)
        out = [pd.read_csv(Path(tmp) / f'tree{k}.csv', dtype={'tag': str}) for k in (4, 8)]
    for d in out:
        d['tag'] = pd.to_numeric(d.tag, errors='coerce')
        d['sp'] = d.sp.str.lower()
    return out


def norm(name):
    s = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode()
    return ' '.join(s.replace('.', '').lower().split())


def name_index(taxa):
    """Accepted name and synonyms -> six-letter code."""
    idx = {}
    for r in taxa.itertuples():
        idx[norm(r.Latin)] = r.sp
    for r in taxa.itertuples():
        if isinstance(r.aka, str):
            for s in r.aka.split(';'):
                idx.setdefault(norm(s), r.sp)
    # printed in the source papers, absent from the plot taxonomy
    for a, b in {'sapium spec': 'sapium broadleaf',
                 'sapium aucuparium': 'sapium glandulosum',
                 'tabebuia guayacan': 'handroanthus guayacan',
                 'dipteryx panamensis': 'dipteryx oleifera',
                 'quararibea stenophylla': 'quararibea asterolepis',
                 'virola surinamensis': 'virola nobilis'}.items():
        if b in idx:
            idx.setdefault(a, idx[b])
    return idx


def to_codes(names, idx, what):
    codes = pd.Series([idx.get(norm(n)) for n in names], index=getattr(names, 'index', None))
    miss = sorted({str(n) for n, c in zip(names, codes) if c is None or c != c})
    if miss:
        print(f'  {what}: no plot code for {miss}')
    return codes


def crown_maps(root, avuelo):
    """Crowns of the 50 ha plot in the three maps: map, tag, sp, area, liana."""
    parts = []
    c = gpd.read_file(root / MAPS['2020'], ignore_geometry=True)
    parts.append(pd.DataFrame(dict(map='2020', tag=c.tag, sp=c.Mnemonic, area=c.crownArea,
                                   liana=c.Lianas)))
    c = gpd.read_file(root / MAPS['2022'], ignore_geometry=True)
    parts.append(pd.DataFrame(dict(map='2022', tag=c.tag, sp=c.mnemonic, area=c.crown_area,
                                   liana=c.lianas, flower=c.flowering.eq('si'))))
    a = avuelo[avuelo.Plot == 'p50']
    parts.append(pd.DataFrame(dict(map='avuelo', tag=a.Tag, sp=a.Sp6, area=a.Area_m2,
                                   liana=a.Liana.where(a.Liana >= 0))))
    m = pd.concat(parts, ignore_index=True)
    m['sp'] = m.sp.str.lower()
    for k in ('tag', 'area', 'liana'):
        m[k] = pd.to_numeric(m[k], errors='coerce')
    return m


def park_metrics(path):
    """PeakDecid of Park et al. 2025 (Table 1), from the daily leaf-cover series."""
    s = pd.read_csv(path)
    s['cover'] = s.predicted_leaf / s.groupby('tag').predicted_leaf.transform('max')
    t = (100 * (1 - s.groupby(['spcode', 'tag']).cover.min())).rename('peak').reset_index()
    g = t.groupby(t.spcode.str.lower()).peak
    return pd.DataFrame({'park_n': g.size(), 'park_peak_loss_pct': g.mean().round(1),
                         'park_share_leafless': g.apply(lambda p: (p > 100 - LEAFLESS).mean()).round(2)})


def label_metrics(labels, tag_sp, tag_liana):
    """Per-species flowering and leaf loss from the hand labels."""
    lab = labels.assign(sp=labels.tag.map(tag_sp), date=pd.to_datetime(labels.date))
    print(f'  hand labels: {len(lab)} crown-dates, {lab.tag.nunique()} crowns; '
          f'{lab[lab.sp.isna()].tag.nunique()} crowns without a species')
    lab = lab.dropna(subset=['sp']).sort_values(['tag', 'date'])
    rows = []
    for (sp, tag), g in lab.groupby(['sp', 'tag']):
        low = (g.leaf <= LEAFLESS).values
        rec = (g.leaf >= RECOVERED).values
        # a crown that never leafs out again may be dead: need a recovery
        # after the last of at least two leafless dates that follow a leafy one
        dates = np.nonzero(low & (np.cumsum(rec) > 0)
                           & (np.cumsum(rec[::-1])[::-1] > 0))[0]
        dry = g.date.dt.month.isin([12, 1, 2, 3, 4, 5]).sum()
        fl = g[g.fl == 2]
        rows.append(dict(sp=sp, tag=tag, dates=len(g), months=g.date.dt.month.nunique(),
                         leaf_ok=len(g) >= 10 and dry >= 3, leafless=len(dates) >= 2,
                         fl_dates=len(fl), fl_maybe=int((g.fl == 1).sum()), fl_leafless=int((fl.leaf <= LEAFLESS).sum()),
                         fl_noliana=len(fl) > 0 and tag_liana.get(tag) == 0))
    c = pd.DataFrame(rows)
    ok = c[c.leaf_ok]
    w = c[(c.dates >= WATCHED['dates']) & (c.months >= WATCHED['months'])]
    g = c.groupby('sp')
    out = pd.DataFrame({
        'label_crowns': g.size(), 'label_crown_dates': g.dates.sum(),
        'label_crowns_flowering': g.fl_dates.apply(lambda s: int((s > 0).sum())),
        'label_crowns_maybe_flowering': g.fl_maybe.apply(lambda s: int((s > 0).sum())),
        'label_crowns_flowering_no_liana': g.fl_noliana.sum(),
        'label_flowering_dates': g.fl_dates.sum(),
        'label_flowering_dates_leafless': g.fl_leafless.sum()})
    out['label_crowns_watched_all_year'] = w.groupby('sp').size()
    out['label_leaf_crowns'] = ok.groupby('sp').size()
    out['label_leaf_crowns_leafless'] = ok.groupby('sp').leafless.sum()
    return out.fillna({'label_crowns_watched_all_year': 0, 'label_leaf_crowns': 0,
                       'label_leaf_crowns_leafless': 0})


PUBLISHED_LEAFLESS_FLOWERING = {
    'Handroanthus guayacan': 'yes: Kellner & Hubbell 2017 (doi:10.1002/ecy.1847); '
                             'Kellner & Burley 2024 (doi:10.5479/si.26880787)'}
LEVEL = {'not': 0, 'partly': 1, 'fully': 2}


def leaf_class(r):
    """(class, sources used, disagree) from the two published sources."""
    got = {}
    if r.condit_status == 'deciduous':
        got['Condit2000'] = 'fully' if r.condit_max_share >= 0.5 else 'partly'
    elif r.condit_status.startswith(('not deciduous', 'not listed')):
        got['Condit2000'] = 'not'
    if r.park_n > 0:
        p = r.park_peak_loss_pct
        got['Park2025'] = 'fully' if p >= 100 - LEAFLESS else 'partly' if p >= 40 else 'not'
    if not got:
        return pd.Series(['unknown', '', False])
    top = max(got.values(), key=LEVEL.get)
    return pd.Series([top, ';'.join(f'{k}:{v}' for k, v in got.items()),
                      len({v == 'not' for v in got.values()}) > 1])


def flower_evidence(r):
    if r.label_crowns_flowering >= 3:
        return 'seen from above, 3+ crowns'
    if r.label_crowns_flowering > 0:
        return 'seen from above, 1-2 crowns'
    if r.lee_crowns_flowering > 0:
        return 'drone model only'
    if r.map2022_crowns_flowering + r.avuelo_crowns_flowering > 0:
        return 'ground record only'
    if r.trap_flower_records > 0:
        return 'trap flowers only'
    return 'none'


def flower_inference(r):
    if not r.canopy:
        return 'below the canopy by stature: not visible from above'
    if r.flower_evidence.startswith('seen'):
        return ''
    if r.label_crowns_watched_all_year >= WATCHED['crowns']:
        return 'no display seen in crowns watched all year: probably inconspicuous'
    return 'unresolved: too few crowns watched, or none'


def table1(path, idx):
    """Event probabilities of Table 1 of the paper, by species code."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith('\\textit'):
            continue
        v = [x.strip(' \\') for x in line.split('&')]
        num = [np.nan if x == '--' else float(x) for x in v[1:]]
        rows.append(dict(name=re.search(r'textit\{([^}]*)', line)[1], flower=num[4], leafless=num[8]))
    t = pd.DataFrame(rows)
    t['sp'] = to_codes(t.name, idx, 'Table 1')
    return t.set_index('sp')


def path_opt(flag, default):
    return click.option(flag, default=str(default), show_default=True,
                        type=click.Path(path_type=Path))


@click.command()
@path_opt('--outdir', F / 'results' / '20261228_flora_layer1')
@path_opt('--root', F)
@path_opt('--taxa', F / 'data/Condit_ValidBCITaxa.tab')
@path_opt('--census', F / 'stri/zenodo_5001961/bci.tree.zip')
@path_opt('--heights', F / 'stri/zenodo_3962350/PanamaTreeSpecies.tsv')
@path_opt('--habit', F / 'stri/25620870/tableS1.txt')
@path_opt('--codes', F / 'stri/23463254/BCI_leaf_elemental_composition.txt')
@path_opt('--avuelo', F / 'stri/avuelo/AVUELO_combined_crownmaps_2025.gpkg')
@path_opt('--condit', F / 'data/flora/condit2000_table2_bci.csv')
@path_opt('--lee', F / 'data/flora/lee2023_table1.csv')
@path_opt('--leaf-series', F / 'data/df_LeafCoverTimeSeries_byTags_all_2024.csv')
@path_opt('--traps', F / 'data/BCI_TRAP200_20241002_spcorrected.txt')
@path_opt('--table1-rows', Path.home() / 'Documents/phenology-from-space/table_layers_rows.tex')
def main(outdir, root, taxa, census, heights, habit, codes, avuelo, condit, lee,
         leaf_series, traps, table1_rows):
    import make_crown_timeseries_html as mc
    outdir.mkdir(parents=True, exist_ok=True)

    tx = pd.read_csv(taxa, sep='\t')
    tx['sp'] = tx.Mnemonic.str.lower()
    idx = name_index(tx)
    c95, c15 = load_census(census)
    al = c15[c15.status == 'A']
    g = al.groupby('sp')
    t = pd.DataFrame({'stems_1cm': g.size(),
                      'stems_10cm': g.dbh.apply(lambda s: int((s >= 100).sum())),
                      'stems_30cm': g.dbh.apply(lambda s: int((s >= CANOPY_DBH).sum())),
                      'max_dbh_mm': g.dbh.max(), 'basal_area_m2': g.ba.sum().round(3)})
    print('2015 census codes not in the plot taxonomy:', sorted(set(t.index) - set(tx.sp)))
    t.insert(0, 'latin', tx.set_index('sp').Latin.reindex(t.index))
    t.insert(1, 'family', tx.set_index('sp').Family.reindex(t.index))
    t['census_source'] = 'Condit2019 (2015 census)'

    # stature
    h = pd.read_csv(habit, sep='\t', encoding='latin-1').set_index('code').habit
    h.index = h.index.str.lower()
    t['growth_form'] = h.reindex(t.index).str.rstrip('.').replace(
        {'midst': 'midstory', 'underst': 'understory'})
    t['growth_form_source'] = np.where(t.growth_form.notna(), 'Lima2016', 'unknown')
    ph = pd.read_csv(heights, sep='\t')
    ph['sp'] = [idx.get(norm(n)) for n in ph.Latin]
    t['max_height_m'] = ph.dropna(subset=['sp']).groupby('sp').maxht.max().reindex(t.index)
    t['max_height_source'] = np.where(t.max_height_m.notna(), 'Condit2020 (Panama-wide)', 'unknown')

    # mapped crowns
    av = gpd.read_file(avuelo, ignore_geometry=True)
    cm = crown_maps(root, av)
    print('  mapped crowns without a species code:',
          cm[cm.sp.isna()].groupby('map').size().to_dict())
    print('  mapped species not alive in the 2015 census:',
          {k: sorted(set(v.sp.dropna()) - set(t.index)) for k, v in cm.groupby('map')})
    for k, v in cm.groupby('map'):
        t[f'crowns_{k}'] = v.groupby('sp').size().reindex(t.index).fillna(0).astype(int)
        t[f'crown_area_{k}_m2'] = v.groupby('sp').area.sum().reindex(t.index).fillna(0).round(1)
    t['crown_source'] = 'STRI 24784053 (2020, 2022); AVUELO p50'
    t['mapped'] = t[['crowns_2020', 'crowns_2022', 'crowns_avuelo']].sum(axis=1) > 0
    t['canopy'] = (t.stems_30cm > 0) | t.mapped

    # leaf loss
    co = pd.read_csv(condit)
    co['sp'] = to_codes(co.species_as_printed, idx, 'Condit 2000')
    co = co.dropna(subset=['sp']).set_index('sp')
    can95 = set(c95[(c95.status == 'A') & (c95.dbh >= CANOPY_DBH)].sp)
    print(f'  1995 species with a stem >= 30 cm: {len(can95)} (Condit et al. 2000 report 144)')
    share = co[['any97', 'mar99']].max(axis=1)
    t['condit_max_share'] = share.reindex(t.index)
    t['condit_n'] = co[['n97', 'n99']].max(axis=1).reindex(t.index)

    def cond(sp):
        if sp in share.index:
            return 'deciduous' if share[sp] > 0 else 'not deciduous'
        if sp in can95:
            return 'not listed as deciduous (139 of 144 canopy species were censused)'
        return 'not censused'
    t['condit_status'] = [cond(s) for s in t.index]
    t = t.join(park_metrics(leaf_series))
    pk = t.dropna(subset=['park_n'])
    print(f'  leaf-cover series: {len(pk)} species, {(pk.park_peak_loss_pct >= 40).sum()} with '
          'peak loss >= 40% (Park et al. 2025: 48 and 23)')

    tag_sp = (pd.concat([al[['tag', 'sp']], cm[['tag', 'sp']]]).dropna()
              .drop_duplicates('tag').set_index('tag').sp)
    both = cm.merge(al[['tag', 'sp']], on='tag', suffixes=('', '_c'))
    print(f'  crown species that differ from the census: '
          f'{(both.sp.notna() & (both.sp != both.sp_c)).sum()} of {len(both)}')
    liana = cm.sort_values('map', ascending=False).dropna(subset=['liana']).drop_duplicates('tag')
    t = t.join(label_metrics(mc.load_manual_labels(), tag_sp, liana.set_index('tag').liana.to_dict()))
    num = [c for c in t if c.startswith('label_')] + ['park_n']
    t[num] = t[num].fillna(0).astype(int)
    t[['leaf_class', 'leaf_class_source', 'leaf_sources_disagree']] = t.apply(leaf_class, axis=1)
    t['leaf_not_by_omission'] = (t.leaf_class == 'not') & (t.park_n == 0) & t.condit_status.str.startswith('not listed')
    # how far the hand labels of leafing can be trusted
    e = t[(t.park_peak_loss_pct < 40) & (t.condit_status != 'deciduous')]
    d = t[t.leaf_class == 'fully']
    for name, q in (('evergreen in both sources', e), ('fully deciduous', d)):
        k, m = q.label_leaf_crowns_leafless.sum(), q.label_leaf_crowns.sum()
        print(f'  hand labels call {k} of {m} crowns ({100 * k / m:.0f}%) of the {len(q)} '
              f'species {name} leafless at some time')

    # flowering evidence
    lx = pd.read_csv(lee)
    lx['sp'] = to_codes(lx.species_as_printed, idx, 'Lee 2023')
    t['lee_crowns_flowering'] = lx.set_index('sp').crowns_flowering.reindex(t.index).fillna(0).astype(int)
    f22 = cm[(cm.map == '2022') & (cm.flower == True)]  # noqa: E712
    t['map2022_crowns_flowering'] = f22.groupby('sp').size().reindex(t.index).fillna(0).astype(int)
    af = av[av.Flowers.isin(['Partial', 'Complete'])]
    t['avuelo_crowns_flowering'] = (af.groupby(af.Sp6.str.lower()).size()
                                    .reindex(t.index).fillna(0).astype(int))
    ad = av[av.Deciduous.isin(['Partial', 'Complete'])]
    t['avuelo_crowns_losing_leaves'] = (ad.groupby(ad.Sp6.str.lower()).size()
                                        .reindex(t.index).fillna(0).astype(int))
    # trap codes: AVUELO and the leaf-chemistry table pair four- and six-letter codes
    lc = pd.read_csv(codes, sep='\t', usecols=['sp6', 'sp4'], encoding='latin-1')
    pair = pd.concat([lc, av[['Sp6', 'Sp4']].rename(columns=str.lower)]).dropna()
    pair = pair[pair.sp4.str.len() == 4].drop_duplicates('sp4').set_index('sp4').sp6.str.lower()
    tr = pd.read_csv(traps, sep='\t', usecols=['sp', 'part', 'census', 'trap'])
    tr = tr[tr.part.isin((6, 9))].drop_duplicates()
    tr['sp6'] = tr.sp.str.upper().map(pair)
    print(f'  trap codes with flowers: {tr.sp.nunique()}, {tr.dropna(subset=["sp6"]).sp.nunique()} '
          f'with a six-letter code, {tr[tr.sp6.isin(t.index)].sp.nunique()} of them plot trees')
    t['trap_flower_records'] = tr.groupby('sp6').size().reindex(t.index).fillna(0).astype(int)
    t['flower_evidence'] = t.apply(flower_evidence, axis=1)
    src = [('label_crowns_flowering', 'hand labels'), ('lee_crowns_flowering', 'Lee2023'),
           ('map2022_crowns_flowering', 'STRI 2022 map field record'),
           ('avuelo_crowns_flowering', 'AVUELO field record (all plots)'),
           ('trap_flower_records', 'litter traps')]
    t['flower_evidence_source'] = [';'.join(n for c, n in src if r[c] > 0) or 'none'
                                   for _, r in t.iterrows()]
    t['flower_inference'] = t.apply(flower_inference, axis=1)
    sh = t.label_flowering_dates_leafless / t.label_flowering_dates.where(t.label_flowering_dates > 0)
    t['flowering_dates_leafless_share'] = sh.round(2)
    few = (t.label_crowns_flowering < 3) | (t.label_flowering_dates < 5)
    t['flowers_while_leafless'] = np.select(
        [few, sh >= 0.5, sh >= 0.1], ['unknown', 'mostly', 'sometimes'], 'rarely or never')
    t['flowers_while_leafless_source'] = np.where(few, 'unknown', 'hand labels')
    t['published_flowers_while_leafless'] = t.latin.map(PUBLISHED_LEAFLESS_FLOWERING)

    # passes
    t['pass_leaf_loss'] = t.canopy & t.leaf_class.isin(['fully', 'partly'])
    t['pass_flowering'] = t.canopy & (t.label_crowns_flowering >= 3)
    t['pass_flowering_strong'] = t.pass_flowering & (t.label_crowns_flowering >= 0.2 * t.label_crowns)
    t['pass_flowering_1crown'] = t.canopy & (t.label_crowns_flowering >= 1)
    t1 = table1(table1_rows, idx)
    t['table1_event_flowering'] = t1.flower.reindex(t.index)
    t['table1_event_leafless'] = t1.leafless.reindex(t.index)
    t = t.sort_values(['canopy', 'basal_area_m2'], ascending=False)
    t.index.name = 'code'
    t.to_csv(outdir / 'flora_layer1.csv')

    rows = []
    tot = {k: t[k].sum() for k in ('stems_1cm', 'stems_10cm', 'stems_30cm', 'basal_area_m2',
                                   'crowns_avuelo', 'crown_area_avuelo_m2')}

    def add(what, sel, denom_name, denom):
        s = t[sel]
        rows.append(dict(count=what, species=len(s), of=int(denom), denominator=denom_name,
                         **{f'pct_{k}': round(100 * s[k].sum() / v, 1) for k, v in tot.items()}))
    C, n, k = t.canopy, len(t), int(t.canopy.sum())
    A = 'species alive in 2015'
    K = 'canopy species'
    add('alive in 2015 census', t.stems_1cm > 0, A, n)
    add('a stem >= 30 cm DBH', t.stems_30cm > 0, A, n)
    for m in ('2020', '2022', 'avuelo'):
        add(f'mapped crown, {m} map', t[f'crowns_{m}'] > 0, A, n)
    add('mapped crown, any map', t.mapped, A, n)
    add('canopy species (>= 30 cm or mapped)', C, A, n)
    add('canopy species with a mapped crown', C & t.mapped, K, k)
    for v in ('fully', 'partly', 'not', 'unknown'):
        add(f'leaf loss: {v}', C & (t.leaf_class == v), K, k)
    add('leaf loss class from sources that disagree', C & t.leaf_sources_disagree, K, k)
    add('leaf loss: deciduous, resting on a single source with fewer than 3 trees',
        t.pass_leaf_loss & (t.park_n == 0) & (t.condit_n < 3), K, k)
    add('leaf loss: not, only by omission from the Condit list', C & t.leaf_not_by_omission, K, k)
    for v in ('seen from above, 3+ crowns', 'seen from above, 1-2 crowns', 'drone model only',
              'ground record only', 'trap flowers only', 'none'):
        add(f'flowering evidence: {v}', C & (t.flower_evidence == v), K, k)
    for v in t[C].flower_inference.unique():
        if v:
            add(f'flowering inference: {v}', C & (t.flower_inference == v), K, k)
    P, L = t.pass_flowering, t.pass_leaf_loss
    add('PASS layer 1, leaf loss', L, K, k)
    add('PASS layer 1, flowering (3+ crowns)', P, K, k)
    add('PASS layer 1, flowering (3+ crowns, strong)', t.pass_flowering_strong, K, k)
    add('PASS layer 1, flowering (1+ crown)', t.pass_flowering_1crown, K, k)
    add('PASS layer 1, both', P & L, K, k)
    add('PASS layer 1, either', P | L, K, k)
    for v in ('mostly', 'sometimes', 'rarely or never', 'unknown'):
        add(f'flowers while leafless: {v}', P & (t.flowers_while_leafless == v),
            'species passing for flowering', P.sum())
    for kind, q in (('flowering', P), ('leafless', L)):
        e = t[f'table1_event_{kind}']
        add(f'Table 1, {kind}: evaluated', e.notna(), K, k)
        add(f'Table 1, {kind}: evaluated and passes layer 1', e.notna() & q, f'passing for {kind}', q.sum())
        add(f'Table 1, {kind}: event probability > 0.5', e > 0.5, K, k)
        add(f'Table 1, {kind}: event probability > 0.5 and passes layer 1',
            (e > 0.5) & q, f'passing for {kind}', q.sum())
    s = pd.DataFrame(rows)
    s.to_csv(outdir / 'flora_layer1_summary.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_colwidth', 80, 'display.max_rows', 200)
    print(s.to_string(index=False))
    print(f'wrote {outdir}/flora_layer1.csv and flora_layer1_summary.csv')


if __name__ == '__main__':
    main()
