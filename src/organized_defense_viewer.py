"""Notebook explorer for labeled organized-defense event moments."""
import json
import re
import uuid
from html import escape
from src.defense_animation import animation_html, window_epv_for
from src import data_parser
from pathlib import Path

import pandas as pd


def formation_label(value):
    if pd.isna(value):
        return None
    value = re.sub(r"\.0$", "", str(value).strip())
    digits = value.replace("-", "")
    if not digits.isdigit() or len(digits) < 2:
        return None
    return "-".join(digits)


def passing_moments(events, attacking_team_id, match_status="All"):
    """Opponent passes with an explicit organized or not-organized classification."""
    mask = (events["team_id"].eq(attacking_team_id)
            & events["event_type"].eq("player_possession")
            & events["end_type"].eq("pass")
            & events["organised_defense"].astype(str).str.lower().isin(
                ["true", "1", "1.0", "false", "0", "0.0"]))
    # Possession event scores are from the attacking team's perspective.
    if match_status != "All":
        attacking_score = pd.to_numeric(events["team_score"], errors="coerce")
        defending_score = pd.to_numeric(events["opponent_team_score"], errors="coerce")
        status_masks = {
            "Leading": defending_score.gt(attacking_score),
            "Drawing": defending_score.eq(attacking_score),
            "Trailing": defending_score.lt(attacking_score),
        }
        mask &= status_masks[match_status]
    return events.loc[mask].copy()


def passing_summary(events):
    """Count each passing possession once, independent of structure filtering."""
    distinct = events.drop_duplicates(["period", "frame_start", "frame_end"])
    flags = distinct["organised_defense"].astype(str).str.lower()
    organized = int(flags.isin(["true", "1", "1.0"]).sum())
    unorganized = int(flags.isin(["false", "0", "0.0"]).sum())
    return {"total": organized + unorganized, "organized": organized,
            "unorganized": unorganized}


def defense_moments(events, attacking_team_id, formation=None, match_status="All", organized=True):
    """Select passing-possession windows against the defending team."""
    events = passing_moments(events, attacking_team_id, match_status)
    labels = events["defensive_structure"].map(formation_label)
    flag = events["organised_defense"].astype(str).str.lower()
    organised = flag.isin(["true", "1", "1.0"] if organized else ["false", "0", "0.0"])
    if not organized:
        labels = labels.fillna("Unlabeled")
    mask = (organised & labels.notna()
            & events["frame_start"].notna() & events["frame_end"].notna()
            & events["frame_end"].ge(events["frame_start"]))
    if formation:
        mask &= labels.eq(formation)
    selected = events.loc[mask].copy()
    selected["formation"] = labels.loc[mask]
    return selected.sort_values(["period", "frame_start", "frame_end"], kind="stable")


def available_match_statuses(events, defending_team_id):
    """Score states observed for this team, independent of formation filters."""
    team_score = pd.to_numeric(events["team_score"], errors="coerce")
    opponent_score = pd.to_numeric(events["opponent_team_score"], errors="coerce")
    margin = (team_score - opponent_score).where(
        events["team_id"].eq(defending_team_id), opponent_score - team_score)
    return ["All"] + [name for name, present in (
        ("Leading", margin.gt(0).any()),
        ("Drawing", margin.eq(0).any()),
        ("Trailing", margin.lt(0).any()),
    ) if present]


def formation_counts(events):
    """Count distinct player-possession windows, including both boundaries."""
    return (events.drop_duplicates(["period", "frame_start", "frame_end", "formation"])
            ["formation"].value_counts().rename_axis("formation"))


def ranked_epv_windows(events):
    """Rank by the displayed combined attacking-team EPV-for delta; missing values last."""
    keys = ["period", "frame_start", "frame_end", "formation"]
    records = []
    for key, rows in events.groupby(keys, sort=False):
        records.append({**dict(zip(keys, key)),
                        "epv_delta": window_epv_for(rows)["total"]})
    windows = pd.DataFrame(records, columns=keys + ["epv_delta"])
    return (windows.assign(duration_frames=lambda frame: frame.frame_end - frame.frame_start)
            .sort_values(["epv_delta", "duration_frames", "period", "frame_start"],
                         ascending=[False, False, True, True], na_position="last", kind="stable")
            .reset_index(drop=True))


def formation_chart(counts, selected, on_select, match_status="All"):
    """Clickable horizontal bars filter the moment list through widget callbacks."""
    import ipywidgets as widgets
    total = int(counts.sum())
    rows = [widgets.HTML(
        "<h4 style='margin:0'>Defensive Structure Frequency</h4>"
        f"<p style='margin:5px 0'>{escape(match_status)} match status | {total} labeled organized passing moments</p>"
        "<p style='color:#596574;margin:5px 0'>Click a bar to explore that defensive structure.</p>"
    )]
    maximum = max(1, int(counts.max())) if len(counts) else 1
    for name, count in counts.items():
        bar = widgets.Button(
            description="", tooltip=f"Show {name}: {count} passing moments",
            layout=widgets.Layout(width=f"{max(5, round(190 * count / maximum))}px", height="22px", min_width="5px"),
            style=widgets.ButtonStyle(button_color="#2563eb" if name == selected else "#a8b8ce"),
        )
        bar.on_click(lambda _, formation=name: on_select(formation))
        label = widgets.Button(description=name, tooltip=f"Select {name}",
                               layout=widgets.Layout(width="65px", height="26px"))
        label.on_click(lambda _, formation=name: on_select(formation))
        rows.append(widgets.HBox([
            label,
            widgets.Box([bar], layout=widgets.Layout(width="195px", align_items="center")),
            widgets.HTML(f"{count} ({count / total:.0%})", layout=widgets.Layout(width="85px")),
        ], layout=widgets.Layout(align_items="center", gap="6px")))
    rows.append(widgets.HTML("<small>Percentages = share of labeled organized passing moments. Blue = selected filter.</small>"))
    return widgets.VBox(rows, layout=widgets.Layout(width="380px", flex="0 0 380px", gap="5px"))


GAP_WINDOW_KEYS = ['period', 'frame_start', 'frame_end', 'formation']


def filter_windows_by_gap(events, gaps, metric, comparison, threshold, min_coverage=0.):
    """Filter event rows by complete window keys; callers select match/team/pair."""
    if metric not in ('mean_gap_m', 'max_gap_m'):
        raise ValueError('Unsupported gap metric')
    measured = gaps.loc[gaps[metric].notna() & gaps.frame_coverage.ge(min_coverage)]
    operators = {'>': measured[metric].gt, '>=': measured[metric].ge,
                 '<': measured[metric].lt, '<=': measured[metric].le}
    if comparison not in operators:
        raise ValueError('Unsupported gap comparison')
    passing = measured.loc[operators[comparison](threshold)].rename(columns={'defensive_structure': 'formation'})
    keys = pd.MultiIndex.from_frame(passing[GAP_WINDOW_KEYS].drop_duplicates())
    return events.loc[pd.MultiIndex.from_frame(events[GAP_WINDOW_KEYS]).isin(keys)].copy()


def organized_defense_explorer(match_data, data_dir="data"):
    """Return widgets using existing parsed DataFrames; no downloads or exports."""
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    if not match_data:
        raise ValueError("Run the match download/parse cell first.")
    options = []
    for match_id, tables in match_data.items():
        meta = tables["metadata"].iloc[0]
        options.append((f"{match_id} | {meta['home_team']} vs {meta['away_team']} | {meta['match_date']}", match_id))
    match = widgets.Dropdown(options=options, description="Match:", layout=widgets.Layout(width="95%"))
    team = widgets.Dropdown(description="Defending:", layout=widgets.Layout(width="65%"))
    team_class = "defending-kit-" + uuid.uuid4().hex
    team.add_class(team_class)
    team_colors = widgets.HTML()
    organized = widgets.Dropdown(options=[("True", True), ("False", False)], value=True,
                                 description="Organized defense:", style={"description_width": "initial"})
    match_status = widgets.Dropdown(options=["All", "Leading", "Drawing", "Trailing"],
                                    value="All", description="Match status:",
                                    style={"description_width": "initial"})
    moment = widgets.IntSlider(description="Moment:", min=0, max=0, continuous_update=False)
    previous = widgets.Button(description="Previous")
    next_button = widgets.Button(description="Next")
    ordering = widgets.HTML("<small>Order: attacking threat increase (possession + pass EPV for delta), highest first; missing values last.</small>")
    summary = widgets.HTML()
    structure_panel = widgets.VBox()
    output = widgets.Output(layout=widgets.Layout(width="310px", flex="0 0 310px"))
    gap_pair = widgets.Dropdown(options=['Red line 1 → 2'], description='Line pair:',
                                layout=widgets.Layout(width='270px'))
    gap_metric = widgets.Dropdown(options=[('Window mean', 'mean_gap_m'), ('Window maximum', 'max_gap_m')],
                                  description='Gap metric:', layout=widgets.Layout(width='280px'))
    gap_enabled = widgets.Checkbox(value=False, description='Filter moments by gap', indent=False)
    gap_operator = widgets.Dropdown(options=['>', '>=', '<', '<='], value='>', description='Gap:',
                                    layout=widgets.Layout(width='135px'))
    gap_threshold = widgets.BoundedFloatText(value=14., min=0., max=200., step=.5, description='Metres:',
                                            layout=widgets.Layout(width='190px'))
    gap_coverage = widgets.FloatSlider(value=0., min=0., max=1., step=.1, description='Min coverage:',
                                       style={'description_width': 'initial'}, continuous_update=False)
    gap_summary = widgets.HTML()
    from src.gap_strip import GapStrip
    gap_plot = GapStrip(layout=widgets.Layout(width='100%'))
    gap_panel = widgets.VBox([
        widgets.HTML("<h4 style='margin:8px 0'>Defending-team gap distribution</h4>"
                     "<small>Selected defending team, match, and structure; each dot is one window. "
                     "Lines are numbered from own goal, including single-player groups.</small>"),
        widgets.HBox([gap_pair, gap_metric]), gap_coverage, gap_plot,
        widgets.HBox([gap_enabled, gap_operator, gap_threshold]), gap_summary,
    ], layout=widgets.Layout(width='740px', max_width='100%'))
    gap_cache = {}
    state = {"busy": False, "formation": None}

    def gap_distribution_pool():
        meta = state['meta']
        opponent_id = next(meta[side]['id'] for side in ('home_team', 'away_team')
                           if meta[side]['name'] != team.value)
        windows = defense_moments(match_data[match.value]['events'], opponent_id,
                                  state['formation'], match_status.value)
        keys = pd.MultiIndex.from_frame(windows[GAP_WINDOW_KEYS].drop_duplicates())
        gaps = gap_cache[match.value]
        selected = gaps.loc[gaps.defending_team.eq(team.value) & gaps.line_pair.eq(gap_pair.value)
                            & gaps.frame_coverage.ge(gap_coverage.value)
                            & gaps[gap_metric.value].notna()]
        identities = selected.rename(columns={'defensive_structure': 'formation'})
        return selected.loc[pd.MultiIndex.from_frame(identities[GAP_WINDOW_KEYS]).isin(keys)].copy()

    def draw_gap_distribution(pool):
        gap_plot.title = f'{team.value} · {state["formation"] or "All structures"} · {gap_pair.value}'
        gap_plot.axis_label = ('Mean' if gap_metric.value == 'mean_gap_m' else 'Maximum') + ' gap in window (m)'
        gap_plot.disabled = organized.value is not True or pool.empty
        gap_plot.message = ('Line gaps apply only to organized defense.' if organized.value is not True else
                            'No measured gaps for this structure, line pair, status, and coverage.')
        gap_plot.threshold = dict(enabled=gap_enabled.value, operator=gap_operator.value, value=gap_threshold.value)
        gap_plot.points = [dict(
            value=float(getattr(row, gap_metric.value)),
            key=f'{match.value}:{team.value}:{row.period}:{row.frame_start}:{row.frame_end}:{row.defensive_structure}',
            label=f'Period {int(row.period)}, frames {int(row.frame_start)}–{int(row.frame_end)} · {row.defensive_structure}',
        ) for row in pool.itertuples()]

    def select_gap_range(change):
        if state['busy']:
            return
        # A plot selection replaces the manual threshold rule.
        state['busy'] = True
        gap_enabled.value = False
        state['busy'] = False
        filter_moments()

    def change_gap_filter(change):
        if state['busy']:
            return
        state['busy'] = True
        if change['owner'] in (gap_pair, gap_metric, gap_coverage) or gap_enabled.value:
            gap_plot.selection = []
        state['busy'] = False
        filter_moments()

    def render(*_):
        if state["busy"]:
            return
        with output:
            clear_output(wait=True)
            moments = state["moments"]
            if moments.empty:
                print("No matching player-possession windows for this selection.")
                return
            selected = moments.iloc[moment.value]
            period, start = int(selected.period), int(selected.frame_start)
            current = start
            tables = match_data[match.value]
            events = state["events"]
            related = events.loc[events.period.eq(period) & events.frame_start.eq(start)
                                 & events.frame_end.eq(selected.frame_end)
                                 & events.formation.eq(selected.formation)]
            snapshots = []
            for name in ("tracking", "goalkeepers"):
                table = tables[name]
                snapshots.append(table.loc[table["period"].eq(period) & table["frame"].between(start, int(selected.frame_end))])
            interval = pd.concat(snapshots, ignore_index=True)
            snapshot = interval.loc[interval.frame.eq(interval.frame.min())].copy()
            if snapshot.empty:
                print(f"No parsed tracking at period {period}, frame {current}. Event start: {start}.")
            else:
                pitch_output = widgets.Output(layout=widgets.Layout(width="310px", flex="0 0 310px"))
                with pitch_output:
                    display(animation_html(interval, tables["lineup"], state["meta"],
                                           team.value, selected.formation,
                                           ball=tables["ball"], events=tables["events"], phases=tables.get("phases"),
                                           window_duration=float(selected.frame_end - selected.frame_start) / 10,
                                           window_epv=window_epv_for(related), organized=organized.value))
                display(pitch_output)


    def select_moment(*_):
        if state["busy"]:
            return
        state["busy"] = True
        moments = state["moments"]
        previous.disabled = moments.empty or moment.value == 0
        next_button.disabled = moments.empty or moment.value == len(moments) - 1
        state["busy"] = False
        render()

    def choose_formation(formation):
        if state["busy"]:
            return
        state['busy'] = True
        gap_plot.selection = []
        state['busy'] = False
        state["formation"] = formation
        if organized.value is not True:
            state["busy"] = True
            organized.value = True
            state["busy"] = False
        filter_moments()

    def filter_moments(*_):
        if state["busy"]:
            return
        state["busy"] = True
        meta = state["meta"]
        opponent_id = next(meta[side]["id"] for side in ("home_team", "away_team")
                           if meta[side]["name"] != team.value)
        events = defense_moments(match_data[match.value]["events"], opponent_id, state["formation"], match_status.value, organized=organized.value)
        structure_panel.children = (formation_chart(
            state["formation_counts"], state["formation"] if organized.value is True else None,
            choose_formation, match_status.value),)
        gap_pair.disabled = organized.value is not True
        gap_metric.disabled = organized.value is not True
        gap_enabled.disabled = organized.value is not True
        gap_coverage.disabled = organized.value is not True
        gap_operator.disabled = gap_threshold.disabled = organized.value is not True or not gap_enabled.value
        base_count = len(events.drop_duplicates(GAP_WINDOW_KEYS))
        if organized.value is True:
            pool = gap_distribution_pool()
            measured = pool.loc[pool.defending_team.eq(team.value)]
            if gap_plot.selection:
                low, high = gap_plot.selection
                events = filter_windows_by_gap(events, measured, gap_metric.value, '>=', low, gap_coverage.value)
                events = filter_windows_by_gap(events, measured, gap_metric.value, '<=', high, gap_coverage.value)
            elif gap_enabled.value:
                events = filter_windows_by_gap(events, measured, gap_metric.value, gap_operator.value,
                                               gap_threshold.value, gap_coverage.value)
            selected_count = len(events.drop_duplicates(GAP_WINDOW_KEYS))
            rule = (f"{escape(gap_metric.label)} {escape(gap_operator.value)} {gap_threshold.value:g} m"
                    if gap_enabled.value else 'Gap filter off')
            if gap_plot.selection:
                rule = f'Selected range: {gap_plot.selection[0]:.2f}–{gap_plot.selection[1]:.2f} m (inclusive)'
            gap_summary.value = (
                f"<b>{selected_count} / {base_count} selected-team windows available</b> · {rule}<br>"
                f"<small>{len(measured)} windows have measured gaps meeting the coverage threshold. "
                "The strip shows all measured windows before the gap filter; selected dots are blue. "
                "The gap filter excludes windows without a valid measurement.</small>")
        else:
            pool = gap_cache[match.value].iloc[:0]
            gap_summary.value = '<small>Gap filtering is inactive for unorganized windows.</small>'
        draw_gap_distribution(pool)
        state["events"] = events
        state["moments"] = ranked_epv_windows(events)
        moment.value = 0
        moment.max = max(0, len(state["moments"]) - 1)
        moment.disabled = state["moments"].empty
        state["busy"] = False
        select_moment()

    def change_team(*_):
        if state["busy"]:
            return
        state["busy"] = True
        gap_plot.selection = []
        meta = state["meta"]
        selected_side = next(side for side in ("home_team", "away_team") if meta[side]["name"] == team.value)
        kit = meta[f"{selected_side}_kit"]
        shirt, ink = escape(kit["jersey_color"], quote=True), escape(kit["number_color"], quote=True)
        team_colors.value = (
            f"<style>.{team_class} select {{background-color:{shirt}!important;"
            f"color:{ink}!important;font-weight:600;border:1px solid #858b93;}}"
            f".{team_class} select option {{background:white;color:#17212b;}}</style>"
        )
        opponent_id = next(meta[s]["id"] for s in ("home_team", "away_team") if meta[s]["name"] != team.value)
        available = available_match_statuses(
            match_data[match.value]["events"], meta[selected_side]["id"])
        previous_status = match_status.value
        match_status.options = available
        match_status.value = previous_status if previous_status in available else "All"
        all_passes = passing_moments(match_data[match.value]["events"], opponent_id, match_status.value)
        totals = passing_summary(all_passes)
        organized_pct = (f"{100 * totals['organized'] / totals['total']:.1f}%"
                         if totals["total"] else "N/A")
        summary.value = (
            "<h4 style='margin:8px 0'>Opponent passing moments</h4>"
            f"<p><b>Total: {totals['total']}</b> &nbsp; | &nbsp; "
            f"Not organized: <b>{totals['unorganized']}</b> &nbsp; | &nbsp; "
            f"Organized: <b>{totals['organized']}</b> &nbsp; | &nbsp; "
            f"Organized defense percentage: <b>{organized_pct}</b></p>"
            "<small>One moment per possession ending in a pass, against the selected defending team. "
            "Organized defense percentage = organized / total × 100. Totals follow the match-status filter. Moments with a missing defense flag are excluded.</small>"
        )
        events = defense_moments(match_data[match.value]["events"], opponent_id, match_status=match_status.value)
        state["formation_counts"] = formation_counts(events)
        counts = state["formation_counts"]
        state["formation"] = counts.index[0] if organized.value is True and not counts.empty else None
        state["busy"] = False
        filter_moments()

    def change_match(*_):
        state["busy"] = True
        state["meta"] = json.loads((Path(data_dir) / f"{match.value}_meta.json").read_text())
        meta = state["meta"]
        if match.value not in gap_cache:
            # Lazy import avoids the shared window-selection module's circular dependency.
            from src.defensive_line_distances import match_line_distances
            gap_cache[match.value], _ = match_line_distances(match.value, match_data[match.value], meta)
        pairs = sorted(gap_cache[match.value].line_pair.unique())
        old_pair = gap_pair.value
        gap_pair.options = pairs or ['Red line 1 → 2']
        gap_pair.value = old_pair if old_pair in gap_pair.options else gap_pair.options[0]
        if "ball" not in match_data[match.value]:
            print("Parsing ball tracking from the cached raw file...")
            ball_parser = data_parser.SkillCorner(data_dir=data_dir)
            try:
                match_data[match.value]["ball"] = ball_parser.load_ball(match.value)
            finally:
                ball_parser.session.close()
        team.options = [meta[s]["name"] for s in ("home_team", "away_team")]
        # A Dropdown created without options can retain value=None after
        # options are populated. Select explicitly before reading its kit.
        team.value = meta["home_team"]["name"]
        state["busy"] = False
        change_team()

    match.observe(change_match, names="value")
    team.observe(change_team, names="value")
    match_status.observe(change_team, names="value")
    organized.observe(change_team, names="value")
    for control in [gap_pair, gap_metric, gap_enabled, gap_operator, gap_threshold, gap_coverage]:
        control.observe(change_gap_filter, names="value")
    gap_plot.observe(select_gap_range, names='selection')
    moment.observe(select_moment, names="value")
    previous.on_click(lambda _: setattr(moment, "value", max(0, moment.value - 1)))
    next_button.on_click(lambda _: setattr(moment, "value", min(moment.max, moment.value + 1)))
    change_match()
    return widgets.VBox([match, team_colors, team, match_status, summary, organized,
                         widgets.HBox([previous, next_button]), moment, ordering,
                         widgets.HBox([output, structure_panel], layout=widgets.Layout(
                             align_items="flex-start", gap="20px", overflow="auto")), gap_panel])
