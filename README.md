# Defensive Structure Explorer (DSE)

**Same Shape, Different Risk — why do organised defences still allow dangerous progression?**

By Hadi Sotudeh · Analytics Cup 2.0 · Football: Defensive Positioning

Two defensive situations can both be labelled 4-4-2 while allowing very different opportunities. DSE connects defensive spacing, attacking EPV Danger and animated tracking examples so analysts can investigate those differences. It provides descriptive comparisons and inspectable examples; it does not establish that formations cause changes in risk.

## Run the app

Install Python 3.14 and Pipenv, then run from the repository root:

```bash
pipenv sync
pipenv run streamlit run streamlit_app.py
```

The first Team-page visit downloads missing SkillCorner files into `data/`. Internet access and several minutes are needed for the large tracking files. Downloads are atomic and existing files are reused. Interrupted downloads can be retried in the app.

Parsed tables and computed features are cached in `.cache/` across restarts. Changes to input files or relevant source code invalidate their caches. Only two parsed matches are retained in the app's memory cache. Raw data and generated caches are excluded from Git.

To prepare feature caches before a demonstration, after downloading the data:

```bash
pipenv run python -m scripts.build_defensive_features
# Or prepare one match:
pipenv run python -m scripts.build_defensive_features 1874553
```

## Explore the data

**Team:** choose a defending team and matches in the sidebar. Phase of Play and Ball Zone sit above the frequency chart. Ball-zone options combine thirds and lateral channels; “In Front” requires all eleven defenders at or behind the ball at the window start. Set plays, chaotic phases, transitions and quick breaks are excluded.

Select formation/activity bars to filter windows. Brush axes in the parallel-coordinates chart to combine spacing constraints; click a line or EPV point to display its animation. Clear Plot Selections resets linked plot selections. Previous and Next, beside Play, browse matching windows from highest EPV Danger to lowest, with missing measurements last. The animation includes defensive groups, spacing, possession, runs, passing options, engagements, camera footprint and MP4 export.

**Overall:** pools both defending teams across all complete local matches, independently of Team-page selections. It shows formation frequencies, EPV distributions, summaries and descriptive structure association. Its data preparation reads events and phases without loading tracking geometry.

## Data and method

The project uses SkillCorner's Australia A-League 2024/25 tracking, dynamic events, phases and match metadata from [SkillCorner Open Data](https://github.com/SkillCorner/opendata). The supplied sample contains 20 matches. No external video or match data is needed; SkillCorner data retains its own terms.

The provider's `organised_defense` flag identifies structured situations, not defensive effectiveness. Formation labels describe dynamic arrangements around passing possessions. Missing organisation or line-break labels are not counted as successful prevention.

Consecutive passing windows with the same formation and active/passive status within the same continuous provider phase are merged before filtering. Changes of possession, omitted windows and missing phase coverage break runs. Each merged window receives equal weight. Frequency-chart counts refer to merged windows; the source-window metrics retain their original unit.

For each merged interval, average each outfield defender's available coordinates, sort by depth from the defending goal, and partition using the formation counts. Membership stays fixed during playback. Single-player groups count as lines in spacing calculations. Incompatible player counts produce no inferred grouping.

Measurements are:

- **Line gap:** mean absolute longitudinal separation between adjacent inferred groups, using frames with complete coordinates for both groups.
- **Compactness:** mean convex-hull area over frames with ten located outfield defenders.
- **Center-back distance:** mean straight-line distance between the two most central members of the deepest inferred group.
- **Line height:** mean of supplied start/end values, requiring both endpoints.
- **EPV Danger:** summed attacking possession and pass-reception deltas over the source possessions. Positive values indicate increased attacking threat. Missing components remain missing.

Active windows contain a linked pressing, counter-press or recovery-press engagement matching team, carrier, period and interval. Structure association η² describes between-formation variation relative to total EPV variation. Missing and non-finite EPV measurements are excluded from that analysis.

## Validation and limitations

```bash
pipenv run python -m unittest discover -s tests -v
```

Tests cover merging barriers, activity classification, geometry, missing values, cache reuse/invalidation, navigation ordering and EPV page interactions. In a local benchmark on match 1874553, extraction fell from 32.83s to 17.81s with identical values across 379 windows and 33 columns. Timings depend on hardware and cache state.

Full-window averages and retrospectively assigned labels support exploration rather than live prediction. Tracking gaps, substitutions and ambiguous depth ordering affect inferred groups. EPV is a model estimate, not an observed goal outcome. The sample does not support causal claims or broad team rankings.

`submission.ipynb` retains the optional notebook viewer; it loads parsed matches into memory and needs more RAM than the app. Code is licensed under [MIT](LICENSE). Before competition upload, the author still needs to supply the entrant-presented pitch video and verify the final submission requirements.
