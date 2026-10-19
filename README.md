# Same Shape, Different Risk

**Why do organised defences still allow dangerous progression?**

By Hadi Sotudeh · Analytics Cup 2.0 · Football: Defensive Positioning

Two defensive situations can both be labelled 4-4-2 yet offer very different opportunities to the opposition. This project investigates whether spacing within and between defensive units helps explain that difference. The intended result is an open-source tool that connects interpretable measurements with animated examples, helping analysts examine where an organised defence becomes vulnerable.

## Current status

The interactive tracking explorer is implemented. It filters defensive situations by match, defending team, score state and defensive-structure label, and displays player movements, passing options, engagements and supplied line-break annotations. Windows are ordered by attacking EPV change where available.

The comparative vulnerability analysis described below is planned. There are no validated findings or performance claims yet. The notebook still contains exploratory material under its earlier “Positional Player Scouting” heading; the organised-defence explorer is the relevant entry point for this project.

## Streamlit app

Run the app:

```bash
pipenv sync
pipenv run streamlit run streamlit_app.py
```

Choose a defending team in the sidebar, then all matches or specific matches and all defensive structures or a selected subset. On first launch, the app automatically downloads missing match files into `data/` with a progress indicator; no notebook run is needed. This requires internet access and can take several minutes because tracking files are large. Later launches reuse existing files, and interrupted downloads can be retried. First-time feature extraction is cached in memory.

The strip plots show each adjacent red-line gap, mean compactness, and endpoint-mean defensive line height. Drag horizontally to select windows; selections across plots are combined. Clear plot selections to reset. The tracking animation and Previous/Next controls browse matching windows. Feature definitions match the notebook, including singleton skipping and missing-frame handling.

## Sporting question

Within the same defensive structure and comparable match contexts, which spatial characteristics are associated with dangerous passing opportunities and successful progression?

The analysis will distinguish three outcomes: an opportunity being available, the attacker attempting it, and the pass succeeding. A defence can leave a dangerous option open even when the opponent does not exploit it.

## Data and definitions

The project uses SkillCorner Australia A-League 2024/25 tracking, dynamic events, phases of play and metadata made available for this and prior Analytics Cups. The current local match index contains 20 matches. Raw files are downloaded from [SkillCorner Open Data](https://github.com/SkillCorner/opendata) and cached locally; they should not be committed to the submission repository. No external match data or video is required.

SkillCorner's `organised_defense` flag identifies situations sufficiently structured for template matching; it does not measure defensive effectiveness. `defensive_structure` describes a dynamic arrangement around the passing action, not a permanent formation. Structure and line-break information are withheld when organisation is not established: missing flags must not be counted as successful prevention.

See the supplied *Dynamic Events CSV Specifications*, especially pages 13–18 and 73, for these definitions.

## Method

**Implemented visual grouping.** For each selected player-possession window, average each outfield defender's available coordinates. Sort players by longitudinal depth, starting nearest their own goal, and partition them using the label's exact counts: 4-1-4-1 becomes groups of four, one, four and one. Keep membership fixed while red segments connect each group's live positions across the pitch. Omit grouping when the available player count does not match the label. These are our estimated memberships, not SkillCorner's original assignments. Singleton groups have no connecting segment.

**Planned measurements.** Calculate gaps between adjacent groups' mean depths, within-group width and depth variation, lateral alignment between groups, and ball-side spacing around potential receivers. Examine both their levels and changes approaching the pass.

**Planned comparisons.** Compare situations sharing the same structure, conditioning on ball location, block height, phase and score state. Begin with the most frequent structure. Relate spacing to available line-breaking options, successful line-breaking passes and attacking EPV change. Report opportunity counts and missingness alongside rates. EPV is a supplied model estimate, not an observed goal outcome.

**Planned validation.** Compare a context-only baseline with a model adding spacing measurements, holding out entire matches. Quantify uncertainty by resampling matches and inspect representative successful and unsuccessful defensive sequences. Deduplicate overlapping event descriptions and keep related observations together. Treat findings as associations, not causal effects of formations or individual players.

## Timing and limitations

The viewer averages the complete possession window, whereas the supplied label concerns the passing action. We will test membership stability against averages near that action. Any prediction must use only information available before its target; full-window averages and retrospectively assigned labels are unsuitable as live predictors.

Tracking uncertainty, missing players, substitutions and ambiguous depth ordering can affect inferred memberships. The sample supports exploratory comparisons rather than broad team rankings. SkillCorner counts only groups with at least two players as defensive lines; our positional groups also include singletons.

## Reproduce the current explorer

Install Python 3.14 and Pipenv. Download or clone this repository, then run these commands from its root:

```bash
pipenv sync
pipenv run python -m pip install jupyterlab
pipenv run jupyter lab submission.ipynb
```

`Pipfile.lock` pins the analysis environment; JupyterLab is installed separately as the notebook interface. In JupyterLab, select the environment's Python kernel and run the notebook cells in order through **Explore organized defense**, including the following interactive cell.

The first run requires internet access to download the match index and raw files into `data/`. Existing files are reused. All parsed matches remain in memory; the complete dataset needs substantial RAM. For a smaller smoke run, change the download loop's match list to `matches_df["match_id"].head(1).tolist()`.

Choose a match and defending team, select a structure bar, then use Previous/Next and Play. Toggle defensive lines and event layers to inspect the estimated groups. These steps reproduce the explorer, not the proposed statistical analysis.

## Reuse and submission

Code is licensed under [MIT](LICENSE.md); SkillCorner data retains its own terms. The implementation uses pandas, NumPy, requests, tqdm, IPython and ipywidgets. Parsing, animation and exploration live in `src/data_parser.py`, `src/defense_animation.py` and `src/organized_defense_viewer.py`.

Before submission, complete the analysis, document measured results and reused-code provenance, and add the entrant-presented YouTube pitch of at most one minute. Publish the code without raw data. This README follows the [competition's](https://pysport.org/analytics-cup/editions/analytics-cup2) 1,000-word and two-figure/table limits; it currently contains no figures or tables.
