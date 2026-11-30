from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

st.set_page_config("IPL Hawk-Eye Analytics", "🏏", layout="wide")

# ---------- login (optional: only enforced when [users] exists in secrets) ----------
def gate():
    try: users = dict(st.secrets["users"])
    except Exception: return
    if st.session_state.get("auth"): return
    st.title("🏏 IPL Hawk-Eye Analytics"); st.subheader("Sign in")
    u = st.text_input("Username"); p = st.text_input("Password", type="password")
    if st.button("Log in", type="primary"):
        if u in users and users[u] == p: st.session_state.auth = u; st.rerun()
        else: st.error("Invalid credentials")
    st.stop()
gate()

# ---------- data ----------
@st.cache_data
def load():
    base = Path(__file__).parent / "data"
    d = None
    try: d = pd.read_parquet(base / "balls.parquet")
    except Exception: pass
    if d is None:
        try: d = pd.read_csv(base / "balls.csv.gz", parse_dates=["date"], low_memory=False)
        except Exception:
            st.error("Could not read the data. Upload data/balls.csv.gz (or a valid data/balls.parquet) to your GitHub repo, in a folder named 'data' next to app.py.")
            st.stop()
    for c in d.select_dtypes("category"): d[c] = d[c].astype(str).replace("nan", np.nan)
    for c in ["batsman_is_rhb", "bowler_is_rhb"]: d[c] = d[c].astype(str)
    d["faced"] = 1 - d.is_wide
    out = ~d.wicket_type.isin(["Run Out", "Retired Hurt", "Retired out", "Obstructing the Field"]) & (d.is_wicket == 1)
    d["bat_out"] = out.astype(int)
    d["outcome"] = np.select([d.is_wicket == 1, d.is_six == 1, d.is_four == 1, d.bat_runs > 0, d.is_dot == 1],
                             ["Wicket", "Six", "Four", "1-3 runs", "Dot"], "Other")
    return d
D = load()
LINES = ["Wide Outside Off stump", "Outside Off stump", "Off stump", "Middle stump", "Leg stump", "Outside Leg stump", "Wide Outside Leg stump"]
LENS = ["Full Toss", "Yorker", "Full Length", "Good Length", "Short of Good Length", "Short Length"]
COL = {"Dot": "#9aa0a6", "1-3 runs": "#4c9be8", "Four": "#2ecc71", "Six": "#f39c12", "Wicket": "#e74c3c", "Other": "#ccc"}

def bat(g):
    b = g.faced.sum(); r = g.bat_runs.sum(); o = g.bat_out.sum()
    return pd.Series({"Balls": b, "Runs": r, "Outs": o, "SR": 100 * r / max(b, 1), "Avg": r / o if o else np.nan,
                      "Dot%": 100 * g.is_dot.sum() / max(b, 1), "Bdry%": 100 * (g.is_four.sum() + g.is_six.sum()) / max(b, 1),
                      "Attack%": 100 * (g.shot_is_attacked == "Attacked").sum() / max(b, 1)})
def bowl(g):
    b = g.legal.sum(); r = g.total_runs.sum(); w = g.is_bowler_wicket.sum()
    return pd.Series({"Balls": b, "Runs": r, "Wkts": w, "Econ": 6 * r / max(b, 1), "SR": b / w if w else np.nan,
                      "Dot%": 100 * g.is_dot.sum() / max(b, 1), "Bdry%": 100 * (g.is_four.sum() + g.is_six.sum()) / max(b, 1),
                      "Avg kph": g.speed_kph.mean()})
def kpis(s, keys):
    cols = st.columns(len(keys))
    for c, k in zip(cols, keys): c.metric(k, "–" if pd.isna(s[k]) else f"{s[k]:,.1f}" if s[k] % 1 else f"{int(s[k]):,}")
def grid(g, val, agg):
    p = g.pivot_table(index="ball_length", columns="ball_line", values=val, aggfunc=agg)
    return p.reindex(index=[x for x in LENS if x in p.index], columns=[x for x in LINES if x in p.columns])
def heat(p, title, scale="RdYlGn", rev=False):
    f = px.imshow(p, text_auto=".0f", aspect="auto", color_continuous_scale=scale + ("_r" if rev else ""), title=title)
    f.update_layout(height=380, margin=dict(t=40, b=0)); return f
def pitch_map(g, n=4000):
    g = g.dropna(subset=["pitch_x", "pitch_y"]); g = g.sample(min(len(g), n), random_state=1)
    f = px.scatter(g, x="pitch_x", y="pitch_y", color="outcome", color_discrete_map=COL, opacity=.7, hover_data=["batsman_name", "bowler_name", "speed_kph"])
    f.update_yaxes(autorange="reversed"); f.update_layout(height=520, title="Pitch map (raw Hawk-Eye pitch coordinates)"); return f

# ---------- sidebar filters ----------
st.sidebar.title("🏏 Filters")
if st.session_state.get("auth"): st.sidebar.caption(f"Signed in as **{st.session_state.auth}**")
seasons = st.sidebar.multiselect("Season", sorted(D.season.unique()), default=sorted(D.season.unique()))
phases = st.sidebar.multiselect("Phase", list(D.phase.dropna().unique()), default=list(D.phase.dropna().unique()))
inns = st.sidebar.multiselect("Innings", [1, 2], default=[1, 2])
venue = st.sidebar.multiselect("Venue (blank = all)", sorted(D.ground.dropna().unique()))
F = D[D.season.isin(seasons) & D.phase.isin(phases) & D.innings.isin(inns)]
if venue: F = F[F.ground.isin(venue)]
st.sidebar.caption(f"{len(F):,} deliveries · {F.match_id.nunique()} matches")

tabs = st.tabs(["📊 Overview", "🏏 Batter Lab", "🎯 Bowler Lab", "⚔️ Head-to-Head", "📍 Ball Tracking", "🏆 Leaderboards", "💾 Data"])

with tabs[0]:
    st.header("League overview")
    L = F[F.legal == 1]
    c = st.columns(5)
    c[0].metric("Matches", F.match_id.nunique()); c[1].metric("Runs", f"{int(F.total_runs.sum()):,}")
    c[2].metric("Run rate", f"{6 * F.total_runs.sum() / max(len(L), 1):.2f}"); c[3].metric("Sixes", int(F.is_six.sum())); c[4].metric("Wickets", int(F.is_wicket.sum()))
    a, b = st.columns(2)
    s = F.groupby("season").apply(lambda g: pd.Series({"Run rate": 6 * g.total_runs.sum() / max(g.legal.sum(), 1), "Sixes/match": g.is_six.sum() / g.match_id.nunique(),
                                                      "Avg pace kph": g.loc[g.delivery_type == "Seam", "speed_kph"].mean()}), include_groups=False).reset_index()
    a.plotly_chart(px.line(s.melt("season"), x="season", y="value", facet_row="variable", markers=True, height=520).update_yaxes(matches=None), width="stretch")
    ph = F.groupby(["season", "phase"]).apply(lambda g: 6 * g.total_runs.sum() / max(g.legal.sum(), 1), include_groups=False).reset_index(name="RR")
    b.plotly_chart(px.bar(ph, x="season", y="RR", color="phase", barmode="group", title="Run rate by phase", height=520), width="stretch")
    t = F.groupby("batting_team").apply(bat, include_groups=False).round(1).sort_values("SR", ascending=False)
    t2 = F.groupby("bowling_team").apply(bowl, include_groups=False).round(1).sort_values("Econ")
    x, y = st.columns(2); x.subheader("Team batting"); x.dataframe(t, width="stretch"); y.subheader("Team bowling"); y.dataframe(t2, width="stretch")
    ov = F.groupby("over").apply(lambda g: pd.Series({"Run rate": 6 * g.total_runs.sum() / max(g.legal.sum(), 1), "Wkts/match": g.is_wicket.sum() / g.match_id.nunique()}), include_groups=False).reset_index()
    st.plotly_chart(px.bar(ov, x="over", y="Run rate", color="Wkts/match", color_continuous_scale="Reds", title="Over-by-over scoring & wicket pressure"), width="stretch")

with tabs[1]:
    st.header("Batter Lab")
    pl = F.groupby("batsman_name").faced.sum().sort_values(ascending=False); p = st.selectbox("Batter", pl.index, key="bp")
    g = F[F.batsman_name == p]; kpis(bat(g), ["Balls", "Runs", "SR", "Avg", "Dot%", "Bdry%", "Attack%"])
    a, b = st.columns(2)
    for col, key, ttl in [(a, "delivery_type", "vs Pace / Spin"), (b, "phase", "By phase")]:
        t = g.groupby(key).apply(bat, include_groups=False).reset_index(); t = t[t.Balls > 0]
        col.plotly_chart(px.bar(t, x=key, y="SR", color="Dot%", text=t.SR.round(0), title=ttl, color_continuous_scale="RdYlGn_r"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(heat(grid(g, "bat_runs", lambda s: 100 * s.sum() / max(len(s), 1)), "Strike rate by line × length"), width="stretch")
    b.plotly_chart(heat(grid(g, "bat_out", lambda s: 100 * s.sum() / max(len(s), 1)), "Dismissal % by line × length", "Reds"), width="stretch")
    a, b = st.columns(2)
    sh = g.groupby("shot_type_b").apply(bat, include_groups=False).query("Balls>=10").sort_values("Runs").reset_index()
    a.plotly_chart(px.bar(sh, x="Runs", y="shot_type_b", color="SR", orientation="h", title="Shot productivity (min 10 balls)", height=520, color_continuous_scale="RdYlGn"), width="stretch")
    bt = g.groupby("ball_type").apply(bat, include_groups=False).query("Balls>=15").reset_index()
    b.plotly_chart(px.scatter(bt, x="SR", y="Dot%", size="Balls", text="ball_type", title="Matchup vs delivery type (min 15 balls)", height=520), width="stretch")
    sp = g.groupby("season").apply(bat, include_groups=False).reset_index()
    st.plotly_chart(px.line(sp, x="season", y=["SR", "Avg"], markers=True, title="Season trend"), width="stretch")
    st.plotly_chart(pitch_map(g), width="stretch")

with tabs[2]:
    st.header("Bowler Lab")
    pl = F.groupby("bowler_name").legal.sum().sort_values(ascending=False); p = st.selectbox("Bowler", pl.index, key="bw")
    g = F[F.bowler_name == p]; kpis(bowl(g), ["Balls", "Runs", "Wkts", "Econ", "SR", "Dot%", "Bdry%", "Avg kph"])
    a, b = st.columns(2)
    a.plotly_chart(heat(grid(g, "total_runs", lambda s: 6 * s.sum() / max(len(s), 1)), "Economy by line × length", "RdYlGn", True), width="stretch")
    b.plotly_chart(heat(grid(g, "is_bowler_wicket", "sum"), "Wickets by line × length", "Reds"), width="stretch")
    a, b = st.columns(2)
    vt = g.groupby("ball_type").apply(bowl, include_groups=False).query("Balls>=10").reset_index()
    a.plotly_chart(px.bar(vt, x="ball_type", y="Balls", color="Econ", hover_data=["Wkts", "Dot%"], title="Variation mix (colour = economy)", color_continuous_scale="RdYlGn_r"), width="stretch")
    b.plotly_chart(px.histogram(g.dropna(subset=["speed_kph"]), x="speed_kph", color="outcome", color_discrete_map=COL, nbins=40, title="Release speed distribution by outcome"), width="stretch")
    ph = g.groupby("phase").apply(bowl, include_groups=False).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.bar(ph, x="phase", y="Econ", color="Wkts", title="Economy by phase"), width="stretch")
    hand = g.assign(bh=g.batsman_is_rhb.map({"True": "RHB", "False": "LHB"})).groupby("bh").apply(bowl, include_groups=False).reset_index()
    b.plotly_chart(px.bar(hand, x="bh", y="Econ", color="Dot%", title="vs batter handedness"), width="stretch")
    st.plotly_chart(pitch_map(g), width="stretch")

with tabs[3]:
    st.header("Head-to-Head")
    a, b = st.columns(2)
    bp = a.selectbox("Batter", F.groupby("batsman_name").faced.sum().sort_values(ascending=False).index, key="h1")
    bw = b.selectbox("Bowler", F.groupby("bowler_name").legal.sum().sort_values(ascending=False).index, key="h2")
    g = F[(F.batsman_name == bp) & (F.bowler_name == bw)]
    if g.empty: st.info("These two haven't faced each other with the current filters.")
    else:
        kpis(bat(g), ["Balls", "Runs", "Outs", "SR", "Dot%", "Bdry%"])
        a, b = st.columns(2)
        a.plotly_chart(px.pie(g, names="outcome", color="outcome", color_discrete_map=COL, hole=.5, title="Outcomes"), width="stretch")
        b.plotly_chart(heat(grid(g, "bat_runs", "sum"), "Runs scored by line × length", "Blues"), width="stretch")
        st.plotly_chart(pitch_map(g), width="stretch")
        st.dataframe(g[["date", "over", "ball", "ball_type", "ball_line", "ball_length", "speed_kph", "shot_type_b", "outcome"]].sort_values(["date", "over", "ball"]), width="stretch")

with tabs[4]:
    st.header("Ball-tracking explorer")
    a, b, c = st.columns(3)
    dt = a.multiselect("Delivery", ["Seam", "Spin"], default=["Seam", "Spin"]); bt = b.multiselect("Ball type", sorted(F.ball_type.dropna().unique()))
    hd = c.radio("Batter hand", ["Both", "RHB", "LHB"], horizontal=True)
    g = F[F.delivery_type.isin(dt)]
    if bt: g = g[g.ball_type.isin(bt)]
    if hd != "Both": g = g[g.batsman_is_rhb == str(hd == "RHB")]
    st.plotly_chart(pitch_map(g, 6000), width="stretch")
    a, b = st.columns(2)
    sp = g.dropna(subset=["speed_kph"]).assign(band=lambda x: pd.cut(x.speed_kph, range(60, 170, 5)).astype(str))
    t = sp.groupby("band").apply(lambda x: pd.Series({"Balls": len(x), "Wicket%": 100 * x.is_wicket.mean(), "Boundary%": 100 * (x.is_four.sum() + x.is_six.sum()) / len(x)}), include_groups=False).query("Balls>=100").reset_index()
    a.plotly_chart(px.line(t, x="band", y=["Wicket%", "Boundary%"], markers=True, title="Speed band impact"), width="stretch")
    sw = g[g.swing.between(-8, 8)].dropna(subset=["swing", "deviation"])
    b.plotly_chart(px.density_heatmap(sw.sample(min(len(sw), 20000), random_state=1), x="swing", y="deviation", nbinsx=50, nbinsy=50, title="Swing vs seam deviation density"), width="stretch")
    lt = g.groupby(["ball_length", "delivery_type"]).apply(lambda x: pd.Series({"Econ": 6 * x.total_runs.sum() / max(x.legal.sum(), 1), "Wkt%": 100 * x.is_bowler_wicket.mean()}), include_groups=False).reset_index()
    st.plotly_chart(px.bar(lt, x="ball_length", y="Econ", color="delivery_type", barmode="group", hover_data=["Wkt%"], title="Economy by length"), width="stretch")

with tabs[5]:
    st.header("Leaderboards")
    m = st.slider("Minimum balls", 30, 600, 120, 10)
    a, b = st.columns(2)
    t = F.groupby("batsman_name").apply(bat, include_groups=False).query("Balls>=@m").round(1).sort_values("SR", ascending=False)
    a.subheader("Batters"); a.dataframe(t, width="stretch", height=600)
    t = F.groupby("bowler_name").apply(bowl, include_groups=False).query("Balls>=@m").round(1).sort_values("Econ")
    b.subheader("Bowlers"); b.dataframe(t, width="stretch", height=600)

with tabs[6]:
    st.header("Filtered data")
    st.dataframe(F.head(2000), width="stretch")
    st.download_button("⬇️ Download filtered CSV", F.to_csv(index=False).encode(), "ipl_hawkeye_filtered.csv", "text/csv")
    st.caption("Notes: batter runs exclude wides/byes/leg-byes; dismissals exclude run-outs & retirements; speed converted from mph; pitch-map units are raw Hawk-Eye coordinates.")
