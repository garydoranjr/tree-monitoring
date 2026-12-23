# Upcoming work for the phenology-from-space paper

Analyses and figure changes still to do for the paper. Edits to the text are
kept as `\TODO` notes in the paper's `main.tex`. Items marked "Antonio" come
from Gary's discussion with Antonio, noted 2026-12-22.

## Experiments

### Flowering event durations from drone classifications (Antonio)

**Status:** not started.

**Question.** Can the drone classifications give the durations of flowering
events for individual crowns, to use as the likely event durations in the
observability analysis in place of the litter-trap durations?

**Why.** Two problems with the trap durations:

- A trap collects from several trees. Events are defined by species, trap and
  year, so one event can combine the flowers of more than one tree.
- Flowers and other parts can fall from the canopy after they were present on
  the crown, so dates in the trap don't match dates on the tree one to one.

**Idea.** Classify flowering in the drone images, for example in *Dipteryx
oleifera*, then measure how long each flowering event lasts in each individual
of a species. Use the spread of durations across individuals as the basis for
likely event durations.

**Things to settle** (Claude's suggestions, not from the discussion):

- **Flight gaps bound the durations.** Flights were roughly monthly until 2023
  and roughly weekly after. For each event, record a shortest duration (first
  to last flowering flight) and a longest one (last flight before to first
  flight after). Events that fall between two flights are missed, so short
  events will be under-represented. Start with the weekly flights.
- **Classifier errors change the durations.** A missed flight splits an event
  in two, and a false alarm creates or lengthens one. Flowering average
  precision was 0.30 on crown-dates at their natural frequency, so check the
  events by eye or against labels before using them.
- **Outline offsets.** Crown outlines are off by 0.7-4.6 m on 90 of 106 Phantom
  flights and by about 1.5 m on Mavic flights
  ([data_sources.md](data_sources.md)). Fix these first, or limit the test to
  large crowns.
- **Compare with the traps** for the same species and years, to see how much
  longer the trap durations are.
- **Then rerun** the observability probabilities with the new durations, and
  update `observability_methodology.md` and the `Snakefile` if this becomes
  part of the pipeline.

## Figures

- **Rotate the monthly image tiles** (Antonio). In the right panel of the
  seasonal cloud cover figure (`planet_cloud_seasonality`, from
  `scripts/plot_study_area_figure.py`), put months along the horizontal axis
  and stack each month's tiles vertically, so it reads as an upright histogram.
