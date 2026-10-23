from datetime import datetime
import json
import os
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import unicodedata
import requests


class SkillCorner:

    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.session = requests.Session()

    def load_matches(self):
        """Cache the raw match index and return a table of matches and teams."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        destination = self.data_dir / "matches.json"
        self._download(
            "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches.json",
            destination,
        )
        with destination.open(encoding="utf-8") as source:
            matches = pd.json_normalize(json.load(source), sep="_")
        matches = matches.rename(columns={
            "id": "match_id",
            "home_team_short_name": "home_team",
            "away_team_short_name": "away_team",
        })
        matches["date_time"] = pd.to_datetime(matches["date_time"], utc=True)
        matches["match_date"] = matches["date_time"].dt.date
        matches["match_name"] = matches["home_team"] + " vs " + matches["away_team"]
        return matches

    def download_match(self, match_id):
        """Cache the four raw match files without parsing tracking into memory."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        base = f"https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{match_id}"
        files = {
            "meta.json": f"{base}/{match_id}_match.json",
            "dynamic_events.csv": f"{base}/{match_id}_dynamic_events.csv",
            "phases_of_play.csv": f"{base}/{match_id}_phases_of_play.csv",
            "tracking.jsonl": (
                "https://media.githubusercontent.com/media/SkillCorner/opendata/master/"
                f"data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"
            ),
        }
        for suffix, url in files.items():
            self._download(url, self.data_dir / f"{match_id}_{suffix}")

    def _download(self, url, destination):
        """Stream downloads and only cache successfully completed responses."""
        if destination.exists() and destination.stat().st_size:
            return
        temporary = None
        try:
            with self.session.get(url, stream=True, timeout=(10, 120)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent, delete=False
                ) as output:
                    temporary = Path(output.name)
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        output.write(chunk)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _ball_record(row):
        ball = row.get("ball_data") or {}
        return {"period": row["period"], "frame": row["frame"],
                "timestamp": row["timestamp"],
                "image_corners_projection": row.get("image_corners_projection"),
                **{key: ball.get(key) for key in ("x", "y", "z", "is_detected")}}

    def load_ball(self, match_id):
        """Parse ball coordinates in the raw stadium orientation, one row per frame.

        Also upgrades notebook objects parsed before ball tracking was included.
        Missing positions remain missing; no interpolation is applied.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        path = self.data_dir / f"{match_id}_tracking.jsonl"
        self._download(
            f"https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl",
            path,
        )
        with path.open(encoding="utf-8") as source:
            return pd.DataFrame(self._ball_record(json.loads(line)) for line in source if line.strip())

    def load(self, match_id):

        def compute_age(birthday_str):
            if not birthday_str:
                return None
            try:
                birthdate = datetime.strptime(birthday_str, "%Y-%m-%d")
                return (match_date.year - birthdate.year
                        - ((match_date.month, match_date.day) < (birthdate.month, birthdate.day)))
            except ValueError:
                return None

        def remove_accents(text):
            # Normalize to decomposed form, then remove non-ASCII combining marks
            return "".join(
                c
                for c in unicodedata.normalize("NFD", text)
                if unicodedata.category(c) != "Mn"
            )

        data_dir = self.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)

        meta_url = f"https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{match_id}/{match_id}_match.json"

        # Save meta JSON
        meta_file = data_dir / f"{match_id}_meta.json"
        self._download(meta_url, meta_file)
        with meta_file.open(encoding="utf-8") as source:
            metadata_json = json.load(source)

        # Team info
        home_team = metadata_json["home_team"]
        away_team = metadata_json["away_team"]

        team = {home_team["id"]: home_team["name"], away_team["id"]: away_team["name"]}

        match_date = datetime.fromisoformat(metadata_json["date_time"]).date()
        match_name = f"{home_team['name']}_vs_{away_team['name']}_{match_date}"

        metadata_dic = {
            "match_date": match_date,
            "home_team": home_team["name"],
            "away_team": away_team["name"],
            "home_team_jersey_color": metadata_json["home_team_kit"]["jersey_color"],
            "home_team_number_color": metadata_json["home_team_kit"]["number_color"],
            "away_team_jersey_color": metadata_json["away_team_kit"]["jersey_color"],
            "away_team_number_color": metadata_json["away_team_kit"]["number_color"],
            "match_name": match_name,
        }
        metadata_df = pd.DataFrame([metadata_dic])

        # Lineup DataFrame
        players = [
            {
                "player_id": p["id"],
                "short_name": remove_accents(p["short_name"]),
                "team_name": team[p["team_id"]],
                "jersey_number": p["number"],
                "skillcorner_position": p["player_role"]["acronym"],
                "playing_time_ip": p["playing_time"]["total"]["minutes_tip"],
                "playing_time_op": p["playing_time"]["total"]["minutes_otip"],
                "start_time": p["start_time"],
                "end_time": p["end_time"],
                "age": compute_age(p["birthday"]),
            }
            for p in metadata_json["players"]
            if p["start_time"] is not None
        ]
        lineup_df = pd.DataFrame(players)

        # Tracking preprocessing
        home_side_map = {"left_to_right": 1, "right_to_left": -1}
        player2position = lineup_df.set_index("player_id")[
            "skillcorner_position"
        ].to_dict()
        player2team = lineup_df.set_index("player_id")["team_name"].to_dict()

        tracking_url = f"https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"

        # Save tracking JSON
        tracking_file = data_dir / f"{match_id}_tracking.jsonl"

        self._download(tracking_url, tracking_file)

        # Parse frames one at a time instead of retaining a second full copy
        # of the nested tracking data in a DataFrame.
        tracking_records = []
        gk_records = []
        ball_records = []
        with tracking_file.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                ball_records.append(self._ball_record(row))
                possession = row["possession"]["group"]
                if possession not in ["home team", "away team"]:
                    continue
                period = int(row["period"])
                home_team_side = home_side_map.get(
                    metadata_json["home_team_side"][period - 1], 1
                )
                away_team_side = -home_team_side
                for p in row["player_data"]:
                    team_name = player2team[p["player_id"]]
                    side = (
                        home_team_side if team_name == home_team["name"] else away_team_side
                    )
                    possession_label = (
                        "In"
                        if (possession == "home team") == (team_name == home_team["name"])
                        else "Out"
                    )
                    record = {
                        "period": period,
                        "frame": row["frame"],
                        "timestamp": row["timestamp"],
                        "player_id": p["player_id"],
                        "team_name": team_name,
                        "possession": possession_label,
                        "x": p["x"] * side,
                        "y": p["y"] * side,
                    }
                    if player2position[p["player_id"]] == "GK":
                        gk_records.append(record)
                    else:
                        tracking_records.append(record)
        tracking_df = pd.DataFrame(tracking_records)
        gk_df = pd.DataFrame(gk_records)
        # Preserve the datetime timestamps produced by pandas' JSON reader.
        for frame_df in (tracking_df, gk_df):
            frame_df["timestamp"] = pd.to_datetime(
                match_date.isoformat() + " " + frame_df["timestamp"],
                format="ISO8601",
            )
        # Parse events
        event_url = f"https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{match_id}/{match_id}_dynamic_events.csv"

        # Cache events
        event_file = data_dir / f"{match_id}_dynamic_events.csv"
        self._download(event_url, event_file)

        event_df = pd.read_csv(event_file, low_memory=False)

        # Parse Phases
        phases_url = f"https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{match_id}/{match_id}_phases_of_play.csv"

        # Cache phases
        phases_file = data_dir / f"{match_id}_phases_of_play.csv"
        self._download(phases_url, phases_file)

        phases_df = pd.read_csv(phases_file)

        intervals = pd.IntervalIndex.from_arrays(
            phases_df["frame_start"], phases_df["frame_end"], closed="left"
        )

        # Find the phase once per frame, then reuse it for every player.
        frame_codes, unique_frames = pd.factorize(tracking_df["frame"])
        phase_idx = intervals.get_indexer(unique_frames)[frame_codes]

        # Initialize 'phase' column
        tracking_df["phase"] = pd.Series(index=tracking_df.index, dtype="str")

        # Identify valid matches
        valid = phase_idx != -1

        # Assign phases based on possession
        tracking_df.loc[valid, "phase"] = np.where(
            tracking_df.loc[valid, "possession"] == "In",
            phases_df.iloc[phase_idx[valid]]["team_in_possession_phase_type"].values,
            phases_df.iloc[phase_idx[valid]][
                "team_out_of_possession_phase_type"
            ].values,
        )

        # Merge lineup info directly into tracking_df
        tracking_df = tracking_df.merge(
            lineup_df[["player_id", "start_time", "skillcorner_position"]],
            on="player_id",
            how="left",
        )
        tracking_df["match_id"] = match_id

        ball_df = pd.DataFrame(ball_records)
        return metadata_df, lineup_df, tracking_df, event_df, phases_df, gk_df, ball_df
