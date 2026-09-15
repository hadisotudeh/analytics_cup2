"""Notebook explorer for labeled organized-defense event moments."""
import json
import re
import uuid
from html import escape
from src.defense_animation import animation_html, window_epv_for
from src import data_parser
from pathlib import Path

import ipywidgets as widgets
import pandas as pd
from IPython.display import display, clear_output


def formation_label(value):
    if pd.isna(value):
        return None
    value = re.sub(r"\.0$", "", str(value).strip())
    digits = value.replace("-", "")
    if not digits.isdigit() or len(digits) < 2:
        return None
    return "-".join(digits)


def defense_moments(events, attacking_team_id, formation=None, match_status="All", organized=True):
    """Select labeled player-possession windows against the defending team."""
    labels = events["defensive_structure"].map(formation_label)
    flag = events["organised_defense"].astype(str).str.lower()
    organised = flag.isin(["true", "1", "1.0"] if organized else ["false", "0", "0.0"])
    if not organized:
        labels = labels.fillna("Unlabeled")
    mask = (organised & labels.notna() & events["team_id"].eq(attacking_team_id)
            & events["event_type"].eq("player_possession")
            & events["frame_start"].notna() & events["frame_end"].notna()
            & events["frame_end"].ge(events["frame_start"]))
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
    total = int(counts.sum())
    rows = [widgets.HTML(
        "<h4 style='margin:0'>Defensive Structure Frequency</h4>"
        f"<p style='margin:5px 0'>{escape(match_status)} match status | {total} player-possession windows</p>"
        "<p style='color:#596574;margin:5px 0'>Click a bar to explore that defensive structure.</p>"
    )]
    maximum = max(1, int(counts.max())) if len(counts) else 1
    for name, count in counts.items():
        bar = widgets.Button(
            description="", tooltip=f"Show {name}: {count} possession windows",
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
    rows.append(widgets.HTML("<small>Bar length = player-possession windows. Blue = selected filter.</small>"))
    return widgets.VBox(rows, layout=widgets.Layout(width="380px", flex="0 0 380px", gap="5px"))


def organized_defense_explorer(match_data, data_dir="data"):
    """Return widgets using existing parsed DataFrames; no downloads or exports."""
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
    output = widgets.Output()
    state = {"busy": False, "formation": None}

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
                display(widgets.HBox(
                    [pitch_output, formation_chart(state["formation_counts"], state["formation"], choose_formation, match_status.value)
                     if organized.value else widgets.HTML(
                         f"<b>Unorganized defense</b><p>{len(moments)} possession windows match this selection.</p>")],
                    layout=widgets.Layout(align_items="flex-start", gap="20px", overflow="auto"),
                ))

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
        state["formation"] = formation
        filter_moments()

    def filter_moments(*_):
        if state["busy"]:
            return
        state["busy"] = True
        meta = state["meta"]
        opponent_id = next(meta[side]["id"] for side in ("home_team", "away_team")
                           if meta[side]["name"] != team.value)
        events = defense_moments(match_data[match.value]["events"], opponent_id, state["formation"], match_status.value, organized=organized.value)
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
        events = defense_moments(match_data[match.value]["events"], opponent_id, match_status=match_status.value, organized=organized.value)
        state["formation_counts"] = formation_counts(events)
        counts = state["formation_counts"]
        state["formation"] = counts.index[0] if organized.value and not counts.empty else None
        state["busy"] = False
        filter_moments()

    def change_match(*_):
        state["busy"] = True
        state["meta"] = json.loads((Path(data_dir) / f"{match.value}_meta.json").read_text())
        meta = state["meta"]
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
    moment.observe(select_moment, names="value")
    previous.on_click(lambda _: setattr(moment, "value", max(0, moment.value - 1)))
    next_button.on_click(lambda _: setattr(moment, "value", min(moment.max, moment.value + 1)))
    change_match()
    return widgets.VBox([match, team_colors, team, organized, match_status, widgets.HBox([previous, next_button]), moment, ordering, output])
