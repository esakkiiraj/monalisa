"""Clean the raw Hawk-Eye CSV -> data/balls.parquet  (run once: python prep_data.py raw.csv)"""
import csv, sys, re
import numpy as np, pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "ipl_hawkeye_22-26.csv"
with open(src, newline="", encoding="utf-8") as f:
    rd = csv.reader(f); hdr = next(rd)
    rows = [r[:76] for r in rd if len(r) >= 76]          # drops 28-field stub rows, trims trailing comma
df = pd.DataFrame(rows, columns=hdr)

def clean_name(s): return s.str.strip().str.upper()
for c in ["batsman_name", "bowler_name", "non_striker_name"]: df[c] = clean_name(df[c])
TEAM = {"Gujurat Titans":"Gujarat Titans","Kings Xi Punjab":"Punjab Kings","Bangalore Royal Challengers":"Royal Challengers Bengaluru"}
for c in ["batting_team", "bowling_team"]: df[c] = df[c].str.replace("-", " ").str.title().replace(TEAM)
df = df[(df.batting_team != "") & (df.bowling_team != "")]

num = ["innings","ball","over","release_speed","swing","deviation","pitch_x","pitch_y","bounce_pos_x","bounce_pos_y",
       "match_id","is_single","is_double","is_three","is_dot","is_wide","is_no_ball","is_bye","is_leg_bye",
       "is_four","is_six","is_wicket","is_bowler_wicket","is_bouncer","is_free_hit","react_time_to_crease","impact_pos_x"]
for c in num: df[c] = pd.to_numeric(df[c], errors="coerce")
df["date"] = pd.to_datetime(df["date"]); df["season"] = df["date"].dt.year
df["total_runs"] = pd.to_numeric(df["runs"].str.extract(r"^(\d+)")[0], errors="coerce").fillna(0)
# batter runs: exclude wides/byes/leg-byes; no-ball penalty removed
df["bat_runs"] = np.where((df.is_wide==1)|(df.is_bye==1)|(df.is_leg_bye==1), 0,
                 np.where(df.is_no_ball==1, (df.total_runs-1).clip(lower=0), df.total_runs))
df["legal"] = ((df.is_wide==0)&(df.is_no_ball==0)).astype(int)
df["phase"] = pd.cut(df["over"], [0,6,15,20], labels=["Powerplay (1-6)","Middle (7-15)","Death (16-20)"])
# sentinel / garbage handling
df.loc[~df.release_speed.between(40,100), "release_speed"] = np.nan      # raw unit is mph
df["speed_kph"] = df.release_speed*1.609344
df.loc[df.impact_pos_x<=-900, "impact_pos_x"] = np.nan
for c in ["ball_line","ball_length","shot_type_b","ball_type","shot_is_attacked","shot_type","delivery_type"]:
    df[c] = df[c].replace({"None":np.nan,"0":np.nan,"":np.nan})
df["shot_type_b"] = df["shot_type_b"].str.title(); df["ball_type"] = df["ball_type"].str.title()
df["wicket_type"] = df["wicket_type"].replace({"":np.nan,"0":np.nan})
keep = ["season","date","match_id","ground","innings","over","ball","phase","batting_team","bowling_team","batsman_name","bowler_name",
 "batsman_is_rhb","bowler_is_rhb","delivery_type","ball_type","ball_line","ball_length","shot_type_b","shot_is_attacked",
 "speed_kph","swing","deviation","pitch_x","pitch_y","react_time_to_crease","bat_runs","total_runs","legal","is_wide","is_no_ball",
 "is_dot","is_four","is_six","is_wicket","is_bowler_wicket","wicket_type","is_bouncer","is_free_hit"]
out = df[keep].copy()
for c in out.select_dtypes(exclude=["number","datetime"]): out[c] = out[c].astype("category")
out.to_parquet("data/balls.parquet", index=False, compression="zstd")
print(out.shape, out.match_id.nunique(), "matches")
