"""Latin names of the litter-trap species codes.

config/trap_species_codes.csv is Table 4 of the trap metadata (data/METADATA
BCI SEED RAIN 20210412.pdf, pages 7-21; all 577 rows, taken from the text layer
of the PDF) joined to data/Condit_ValidBCITaxa.tab. Columns:

  code         trap code. The PDF prints MAR1 and MAR2 as "1-Mar" and "2-Mar"
  sp6          six-letter code of the 50 ha plot, blank where Table 4 has NA
  table4_name  name in Table 4, blank where it gives no species
  latin        name to use; blank for genus-level and non-species codes
  name_source  condit: the plot's accepted name, found through sp6 or the old
               four-letter code. table4: the code is not in the Condit list,
               which holds only free-standing plants, or the name there is not
               the BCI plant (PROT); the Table 4 name is used as printed and
               has not been checked for synonyms
  growth_form  "tree, shrub or palm" where sp6 is in the Condit list. "liana or
               vine" and "mistletoe" were assigned from general knowledge of
               the genera, only for codes with flowering events in 2020-2024;
               neither source states them. Blank: not assigned
  pdf_page     page of the PDF
  note         differences between the sources and other caveats
"""
import functools
from pathlib import Path

import pandas as pd

CODES = Path(__file__).resolve().parent.parent / 'config' / 'trap_species_codes.csv'
TAXA = Path('/Volumes/Earth03/flower/data/Condit_ValidBCITaxa.tab')


def trap_codes():
    """The lookup table, one row per trap code (blank cells are '')."""
    return pd.read_csv(CODES, keep_default_na=False)


@functools.cache
def _names(taxa):
    out = {}
    codes = trap_codes()
    named = codes[codes.latin != '']
    for column in ('code', 'sp6'):
        for c, latin in zip(named[column], named.latin):
            if c:
                out.setdefault(c, latin)
    # six-letter codes and old four-letter codes that are not in Table 4
    tx = pd.read_csv(taxa, sep='\t')
    for r in tx.itertuples():
        for c in (r.past_code, r.Mnemonic):
            if isinstance(c, str):
                for cc in c.replace(';', ',').split(','):
                    out.setdefault(cc.strip().upper(), r.Latin)
    return out


def trap_latin(taxa=TAXA):
    """Trap codes and six-letter plot codes (upper case) -> Latin name."""
    return dict(_names(taxa))
