"""FraudLens: Streamlit dashboard for the fraud detection model.

Run from inside the ui/ folder:   streamlit run app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model_adapter as ma

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="FraudLens", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{(HERE / 'styles.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

INK, MUTED, LINE = "#13293D", "#5F7285", "#DCE2E8"
RED, GREEN, GREY = "#C62828", "#1A7F52", "#B8C4CF"
PALETTE = [INK, RED, "#1A7F52", "#D97706", "#2563EB", "#7C3AED", "#0891B2"]


# ---------------------------------------------------------------- helpers
def stretch(fn, *args, **kwargs):
    """Full-width element that works on old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def md(text: str):
    st.markdown(text, unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {kind}">{html.escape(str(text))}</span>'


def style(fig, height=340, margin=None):
    m = margin or dict(l=28, r=28, t=44, b=40)
    fig.update_layout(height=height, margin=m,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, automargin=True)
    return fig


def show(fig):
    try:
        stretch(st.plotly_chart, fig, theme=None, config={"displayModeBar": False})
    except Exception:
        stretch(st.plotly_chart, fig, config={"displayModeBar": False})


def kpi(label, value, note="", cls="", primary=False):
    return (f'<div class="kpi{" primary" if primary else ""}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="d {cls}">{note}</div></div>')


def delta_note(delta, at_deployed):
    if at_deployed:
        return "Deployed cut-off", "flat"
    if abs(delta) < 0.0005:
        return "Same as deployed", "flat"
    return f"{delta:+.3f} vs deployed", ("up" if delta > 0 else "down")


def render_checks(checks: list[dict]):
    for c in checks:
        ic, mark = ("pass", "✓") if c["ok"] else ("fail", "✕")
        md(f'<div class="check"><span class="ic {ic}">{mark}</span>{html.escape(c["name"])}'
           f'<span class="dt">{html.escape(c["detail"])}</span></div>')


# ---------------------------------------------------------------- backend
@st.cache_resource(show_spinner="Loading model files...")
def get_backend(model_source: str = "auto"):
    return ma.Backend(model_source=model_source)


@st.cache_data(show_spinner=False)
def score_cached(_be, df, cutoff, model_source, winner):
    return _be.score_batch(df)


sources = ma.available_model_sources()
st.session_state.setdefault("model_source", "auto")
if st.session_state["model_source"] not in ("auto", *sources):
    st.session_state["model_source"] = "auto"

be = get_backend(st.session_state["model_source"])
sc, cats = be.schema, be.cats

# ---------------------------------------------------------------- header
SHIELD = ('<svg viewBox="0 0 24 24"><path d="M12 2l8 3v6c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5l8-3z" '
          'fill="white"/></svg>')
if be.model_source == "demo_saved":
    mode = pill("Saved demo model", "live")
elif be.has_model:
    mode = pill("Live model", "live")
else:
    mode = pill("Demo model", "demo")

md(f"""<div class="hdr">
  <div class="brand"><div class="logo">{SHIELD}</div>
    <div><div class="brand-name">FraudLens</div>
    <div class="brand-sub">Fraud detection for ZERO DAY Quantum Hack 2026</div></div></div>
  <div class="pills">{mode}{pill("Model: " + be.winner)}{pill(f"Cut-off: {be.threshold:.2f}")}</div>
</div>""")

if not be.has_model:
    md('<div class="notice"><b>Demo mode.</b> The trained model was not found in <code>outputs/</code>, '
       'so the numbers below are sample values. Merge the ML branch, then press '
       '<b>Reload files</b> at the bottom of the page.</div>')
if be.notes:
    with st.expander("Details about the files"):
        for n in be.notes:
            st.write("- " + n)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Check a transaction",
    "Performance",
    "Batch scoring",
    "Models and data",
    "Demo tools",
])

# ================================================================ TAB 1
def slider_bounds():
    b = {"transaction_hour": (0, 23)}
    for k in ("failed_attempts", "transactions_last_1h"):
        b[k] = (0, max(int(np.ceil(sc[k]["max"])), 5))
    for k in ("location_risk", "merchant_risk"):
        lo, hi = np.floor(sc[k]["min"] * 100) / 100, np.ceil(sc[k]["max"] * 100) / 100
        b[k] = (float(lo), float(hi if hi > lo else lo + 1.0))
    return b


BOUNDS = slider_bounds()


def pick(options, *prefs):
    for p in prefs:
        if p in options:
            return p
    return options[0]


def clip(v, key):
    lo, hi = BOUNDS[key]
    return min(max(v, lo), hi)


def make_presets():
    avg = float(max(round(sc["average_transaction_amount"]["median"], 2), 1.0))
    risk = lambda k, q: float(round(clip(sc[k][q], k), 2))
    normal = dict(
        amount=avg, average_transaction_amount=avg,
        transaction_type=pick(cats["transaction_type"], "Card"), transaction_hour=14,
        device_type=pick(cats["device_type"], "Android"), new_device=False,
        international_transaction=False, failed_attempts=0,
        transactions_last_1h=int(clip(round(sc["transactions_last_1h"]["q25"]), "transactions_last_1h")),
        location_risk=risk("location_risk", "q25"), merchant_risk=risk("merchant_risk", "q25"),
        account_age_days=int(round(sc["account_age_days"]["median"])),
        previous_transactions=int(round(sc["previous_transactions"]["median"])),
    )
    risky = dict(
        amount=float(round(avg * 4, 2)), average_transaction_amount=avg,
        transaction_type=pick(cats["transaction_type"], "Wallet", "UPI"), transaction_hour=2,
        device_type=pick(cats["device_type"], "Other"), new_device=True,
        international_transaction=True, failed_attempts=int(clip(3, "failed_attempts")),
        transactions_last_1h=int(clip(max(round(sc["transactions_last_1h"]["q90"]), 4), "transactions_last_1h")),
        location_risk=risk("location_risk", "q90"), merchant_risk=risk("merchant_risk", "q90"),
        account_age_days=int(round(sc["account_age_days"]["q10"])),
        previous_transactions=int(round(sc["previous_transactions"]["q10"])),
    )
    return {"normal": normal, "risky": risky}


PRESETS = make_presets()
for k, v in PRESETS["normal"].items():
    st.session_state.setdefault(f"in_{k}", v)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v


def current_row():
    s = st.session_state
    row = {k: s[f"in_{k}"] for k in ma.RAW_COLUMNS}
    row["new_device"] = int(bool(row["new_device"]))
    row["international_transaction"] = int(bool(row["international_transaction"]))
    return row


def risk_step(key):
    lo, hi = BOUNDS[key]
    return 0.01 if hi - lo <= 2 else max(round((hi - lo) / 100, 2), 0.01)


def gauge(prob, thr):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number={"suffix": "%", "valueformat": ".0f", "font": {"size": 46, "color": INK}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 0, "tickfont": {"size": 11, "color": MUTED}},
               "bar": {"color": RED if prob >= thr else GREEN, "thickness": 0.3},
               "bgcolor": "white", "borderwidth": 0,
               "steps": [{"range": [0, thr * 100], "color": "#E6F4EC"},
                         {"range": [thr * 100, 100], "color": "#FDECEA"}],
               "threshold": {"line": {"color": INK, "width": 3}, "thickness": 0.9, "value": thr * 100}}))
    fig.update_layout(height=220, margin=dict(l=24, r=24, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
    return fig


with tab1:
    md('<div class="sec-title">Check a transaction</div>'
       '<div class="sec-sub">Fill in the details, or load an example. The verdict updates as you type.</div>')
    b1, b2, _sp = st.columns([1, 1, 3])
    b1.button("Load normal example", on_click=apply_preset, args=("normal",), key="btn_normal")
    b2.button("Load high-risk example", on_click=apply_preset, args=("risky",), key="btn_risky")

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            md('<div class="small-title">Payment</div>')
            c1, c2 = st.columns(2)
            c1.number_input("Amount", min_value=0.0, step=10.0, format="%.2f", key="in_amount")
            c2.number_input("Usual average amount", min_value=0.0, step=10.0, format="%.2f",
                            key="in_average_transaction_amount",
                            help="The customer's average transaction amount.")
            c3, c4 = st.columns(2)
            c3.selectbox("Payment type", cats["transaction_type"], key="in_transaction_type")
            c4.slider("Hour of day (0 to 23)", 0, 23, key="in_transaction_hour")
        with st.container(border=True):
            md('<div class="small-title">Device and behaviour</div>')
            d1, d2 = st.columns(2)
            d1.selectbox("Device type", cats["device_type"], key="in_device_type")
            with d2:
                st.toggle("New device", key="in_new_device")
                st.toggle("International transaction", key="in_international_transaction")
            d3, d4 = st.columns(2)
            d3.slider("Failed attempts", *BOUNDS["failed_attempts"], key="in_failed_attempts")
            d4.slider("Transactions in the last hour", *BOUNDS["transactions_last_1h"],
                      key="in_transactions_last_1h")
        with st.container(border=True):
            md('<div class="small-title">Account and risk scores</div>')
            e1, e2 = st.columns(2)
            e1.number_input("Account age (days)", min_value=0, step=1, key="in_account_age_days")
            e2.number_input("Previous transactions", min_value=0, step=1, key="in_previous_transactions")
            e3, e4 = st.columns(2)
            e3.slider("Location risk", *BOUNDS["location_risk"], step=risk_step("location_risk"),
                      key="in_location_risk")
            e4.slider("Merchant risk", *BOUNDS["merchant_risk"], step=risk_step("merchant_risk"),
                      key="in_merchant_risk")

    with right:
        md('<span class="sticky-anchor"></span>')
        row = current_row()
        try:
            res = be.predict_single(row)
        except Exception as exc:
            res = None
            st.error("The model could not score this transaction.")
            st.code(str(exc))
        if res:
            prob, thr = res["prob"], res["threshold"]
            kind, text = ("fraud", "Fraud") if res["is_fraud"] else ("legit", "Legitimate")
            gap = abs(prob - thr) * 100
            side = "above" if res["is_fraud"] else "below"
            md(f'<div class="verdict {kind}"><div class="v-text">{text}</div>'
               f'<div class="v-sub">Risk score {prob:.0%}, which is {gap:.0f} points {side} '
               f'the {thr:.0%} cut-off.</div></div>')
            show(gauge(prob, thr))
            md('<div class="gauge-note">The dark line is the cut-off. Scores to the right of it are called fraud.</div>')
            chips = "".join(f'<span class="chip warn">{html.escape(f)}</span>' for f in res["flags"]) \
                or '<span class="chip ok">No warning signs found</span>'
            md(f'<div class="small-title">Warning signs</div>{chips}')
            st.caption("Warning signs are simple rule checks on the inputs. The risk score comes from the model.")

# ================================================================ TAB 2
with tab2:
    data = be.threshold_data()
    md('<div class="sec-title">How well does the model work?</div>'
       '<div class="sec-sub">Move the cut-off and watch the scores change. Judges rank teams by F1, '
       'then Recall, then Precision.</div>')
    if data["y"] is None:
        st.warning(data["note"])
    else:
        y, p = data["y"], data["p"]
        if data["source"] == "demo":
            md(pill("Sample data", "demo"))
        dep_t = float(min(max(round(be.threshold, 2), 0.05), 0.95))
        t = st.slider("Cut-off: a transaction at or above this risk score is called fraud",
                      0.05, 0.95, dep_t, 0.01, key="cut")
        m, dep = ma.metrics_at(y, p, t), ma.metrics_at(y, p, dep_t)
        at_dep = abs(t - dep_t) < 1e-9
        cols = st.columns(4)
        specs = [("F1 score", "f1", True), ("Recall", "recall", False), ("Precision", "precision", False)]
        for col, (label, key, prim) in zip(cols, specs):
            note, cls = delta_note(m[key] - dep[key], at_dep)
            col.markdown(kpi(label, f"{m[key]:.3f}", note, cls, primary=prim), unsafe_allow_html=True)
        cols[3].markdown(kpi("Flagged as fraud", f"{m['flagged']:,}", f"out of {len(y):,} transactions", "flat"),
                         unsafe_allow_html=True)
        st.write("")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            md('<div class="small-title">What the model got right and wrong</div>')
            z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            total = len(y)
            text = [[f"{v:,}<br>{v / total:.1%}" for v in r] for r in z]
            cm = go.Figure(go.Heatmap(z=[[0, 1], [1, 0]], x=["Called legitimate", "Called fraud"],
                                      y=["Really legitimate", "Really fraud"], text=text,
                                      texttemplate="%{text}", showscale=False,
                                      colorscale=[[0, "#E6F4EC"], [1, "#FDECEA"]], xgap=4, ygap=4,
                                      hoverinfo="skip", textfont=dict(size=15, color=INK)))
            cm.update_yaxes(autorange="reversed")
            show(style(cm, 320))
            st.caption("Top left: correct. Top right: false alarms. Bottom left: missed fraud. Bottom right: caught fraud.")
        with g2:
            md('<div class="small-title">Scores at every cut-off</div>')
            cv = ma.metric_curve(y, p)
            fig = go.Figure()
            for name, key, color, w in [("F1", "f1", INK, 3.5), ("Recall", "recall", RED, 2),
                                        ("Precision", "precision", GREY, 2)]:
                fig.add_trace(go.Scatter(x=cv["threshold"], y=cv[key], name=name, mode="lines",
                                         line=dict(color=color, width=w)))
            fig.add_vline(x=t, line_dash="dash", line_color=INK)
            if not at_dep:
                fig.add_vline(x=dep_t, line_dash="dot", line_color=MUTED)
            fig.update_xaxes(title="Cut-off")
            show(style(fig, 320))
            st.caption("Dashed line: your cut-off. Dotted line: the deployed cut-off.")

        md('<div class="small-title" style="margin-top:8px">Why we tuned the cut-off</div>')
        d50 = ma.metrics_at(y, p, 0.50)
        rows = [("Default cut-off", 0.50, d50, False), ("Deployed cut-off", dep_t, dep, True)]
        if not at_dep and abs(t - 0.50) > 1e-9:
            rows.append(("Your cut-off", t, m, False))
        body = "".join(
            f'<tr class="{"hl" if hl else ""}"><td>{n}</td><td>{c:.2f}</td><td>{r["f1"]:.3f}</td>'
            f'<td>{r["recall"]:.3f}</td><td>{r["precision"]:.3f}</td><td>{r["tp"]:,} of {r["tp"] + r["fn"]:,}</td></tr>'
            for n, c, r, hl in rows)
        md(f'<table class="tbl"><tr><th>Setting</th><th>Cut-off</th><th>F1</th><th>Recall</th>'
           f'<th>Precision</th><th>Fraud caught</th></tr>{body}</table>')
        st.write("")
        md(f'<div class="callout"><b>Why not accuracy?</b> Calling every transaction legitimate is '
           f'{1 - y.mean():.1%} accurate, yet it catches no fraud at all (F1 = 0). '
           f'That is why we judge the model by F1, Recall and Precision.</div>')
        st.caption("These scores come from cross-validation on the training data. "
                   "The hidden test score is only known to the organisers.")

# ================================================================ TAB 3
with tab3:
    md('<div class="sec-title">Score a whole file</div>'
       '<div class="sec-sub">Upload test.csv to get a prediction for every row, and check the file '
       'before you submit it.</div>')
    up = st.file_uploader("Upload test.csv", type="csv", label_visibility="collapsed")
    local = ma.ROOT / "test.csv"
    use_local = False
    if up is None and local.exists():
        use_local = st.checkbox("Use test.csv from the project folder", value=False)

    df_in = None
    try:
        if up is not None:
            df_in = pd.read_csv(up)
        elif use_local:
            df_in = pd.read_csv(local)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")

    if df_in is None:
        md('<div class="empty"><div class="small-title">No file yet</div>'
           '<ol><li>Upload test.csv above.</li><li>See which transactions look riskiest.</li>'
           '<li>Download predictions.csv and check that it passes all six tests.</li></ol></div>')
    else:
        try:
            scored = score_cached(be, df_in, be.threshold, be.model_source, be.winner)
        except Exception as exc:
            scored = None
            st.error(str(exc))
        if scored is not None:
            sub = scored[["transaction_id", "fraud"]].copy()
            n, flagged = len(scored), int(scored["fraud"].sum())
            k = st.columns(4)
            k[0].markdown(kpi("Transactions scored", f"{n:,}", "", "flat"), unsafe_allow_html=True)
            k[1].markdown(kpi("Flagged as fraud", f"{flagged:,}", "", "flat", primary=True), unsafe_allow_html=True)
            k[2].markdown(kpi("Share flagged", f"{flagged / n:.1%}", "", "flat"), unsafe_allow_html=True)
            k[3].markdown(kpi("Cut-off used", f"{be.threshold:.2f}", "", "flat"), unsafe_allow_html=True)
            st.write("")

            h1, h2 = st.columns([1.2, 1], gap="large")
            with h1:
                md('<div class="small-title">Risk scores across the file</div>')
                hist = go.Figure(go.Histogram(x=scored["risk"] * 100, nbinsx=40, marker_color=INK))
                hist.add_vline(x=be.threshold * 100, line_dash="dash", line_color=RED,
                               annotation_text="cut-off", annotation_font_color=RED)
                hist.update_xaxes(title="Risk score (%)")
                hist.update_yaxes(title="Transactions")
                show(style(hist, 320))
            with h2:
                md('<div class="small-title">Submission check</div>')
                render_checks(be.validate(sub, df_in))
                team = be.compare_with_team(sub)
                if team:
                    same = team["different"] == 0
                    msg = (f"Matches the team's predictions.csv on all {team['compared']:,} rows."
                           if same else
                           f"{team['different']:,} rows differ from the team's predictions.csv "
                           f"({team['ui_flagged']:,} flagged here, {team['team_flagged']:,} there).")
                    md(f'<div class="callout">{msg}</div>')

            md('<div class="small-title" style="margin-top:14px">Highest-risk transactions</div>')
            top = scored.sort_values("risk", ascending=False).head(15).copy()
            top["Risk"] = top["risk"] * 100
            top["Verdict"] = np.where(top["fraud"] == 1, "Fraud", "Legitimate")
            stretch(st.dataframe, top[["transaction_id", "Risk", "Verdict"]], hide_index=True,
                    column_config={"transaction_id": "Transaction ID",
                                   "Risk": st.column_config.ProgressColumn(
                                       "Risk score", min_value=0, max_value=100, format="%.1f%%")})
            stretch(st.download_button, "Download predictions.csv", data=sub.to_csv(index=False).encode(),
                    file_name="predictions.csv", mime="text/csv", type="primary")

# ================================================================ TAB 4
with tab4:
    md('<div class="sec-title">Models we compared</div>'
       '<div class="sec-sub">Every model was scored the same way, and the best one is deployed.</div>')
    board, src = be.leaderboard()
    if src == "demo":
        md(pill("Sample data", "demo"))
    board = board.copy()
    board["Deployed"] = np.where(board["model"] == be.winner, "Yes", "")
    stretch(st.dataframe, board, hide_index=True, column_config={
        "model": "Model",
        "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
        "best_f1": st.column_config.NumberColumn("Best F1", format="%.3f"),
        "threshold": st.column_config.NumberColumn("Best-F1 cut-off", format="%.2f"),
        "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
        "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
        "Deployed": "Deployed"})
    win = board[board["model"] == be.winner]
    if len(win) and pd.notna(win.iloc[0]["threshold"]) and abs(win.iloc[0]["threshold"] - be.threshold) > 1e-9:
        st.caption(f"The table shows each model's best-F1 cut-off ({win.iloc[0]['threshold']:.2f} for {be.winner}). "
                   f"The deployed cut-off is {be.threshold:.2f}: the highest-recall cut-off whose F1 is within 0.005 of the best.")
    max_f1 = float(board["best_f1"].max()) if len(board) else 0.1
    bar = go.Figure(go.Bar(
        x=board["best_f1"][::-1],
        y=board["model"][::-1],
        orientation="h",
        marker_color=[INK if m == be.winner else GREY for m in board["model"][::-1]],
        text=[f"{v:.3f}" for v in board["best_f1"][::-1]],
        textposition="outside",
        cliponaxis=False,
    ))
    bar.update_xaxes(title="Best F1", range=[0, max(max_f1 * 1.3, 0.1)])
    show(style(bar, height=max(260, 48 * len(board) + 80), margin=dict(l=24, r=48, t=24, b=44)))

    md('<div class="sec-title" style="margin-top:18px">What the data shows</div>'
       '<div class="sec-sub">Fraud is rare, and some signals make it more likely.</div>')
    ins = be.insights()
    if ins is None:
        st.info("Put train.csv in the project folder to see these charts.")
    else:
        i1, i2, i3 = st.columns(3, gap="medium")
        with i1:
            md('<div class="small-title">Only a few transactions are fraud</div>')
            pie = go.Figure(go.Pie(
                labels=["Legitimate", "Fraud"],
                values=[ins["n"] - ins["n_fraud"], ins["n_fraud"]],
                hole=0.62,
                marker_colors=[GREY, RED],
                textinfo="percent",
                sort=False,
            ))
            style(pie, height=340, margin=dict(l=20, r=20, t=54, b=24))
            pie.update_layout(showlegend=True, legend=dict(orientation="h", y=1.14, x=0.5, xanchor="center"))
            show(pie)
        with i2:
            md('<div class="small-title">Fraud rate by flag</div>')
            if ins["flag_rates"]:
                labels, vals = zip(*ins["flag_rates"])
                ymax = max(max(vals) * 100 * 1.32, 5.0)
                f = go.Figure(go.Bar(
                    x=list(labels),
                    y=[v * 100 for v in vals],
                    marker_color=INK,
                    text=[f"{v:.1%}" for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                ))
                f.update_xaxes(tickangle=-18)
                f.update_yaxes(title="Fraud rate (%)", range=[0, ymax])
                show(style(f, height=340, margin=dict(l=36, r=24, t=42, b=64)))
        with i3:
            md('<div class="small-title">Fraud rate by amount vs usual</div>')
            if ins["ratio_rows"]:
                labels, vals = zip(*ins["ratio_rows"])
                ymax = max(max(vals) * 100 * 1.32, 5.0)
                f = go.Figure(go.Bar(
                    x=list(labels),
                    y=[v * 100 for v in vals],
                    marker_color=INK,
                    text=[f"{v:.1%}" for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                ))
                f.update_xaxes(title="Amount quintile (1 = low, 5 = high)")
                f.update_yaxes(title="Fraud rate (%)", range=[0, ymax])
                show(style(f, height=340, margin=dict(l=36, r=24, t=42, b=56)))

# ================================================================ TAB 5 (Demo tools)
with tab5:
    md('<div class="sec-title">Demo tools</div>'
       '<div class="sec-sub">Interactive tools built from the <code>demo/</code> scripts: '
       'transaction explanations, model curves, feature importance, consistency checks, training, and tuning.</div>')

    # --- 1. Model source & trainer (demo/train_save.py) ---
    with st.container(border=True):
        md('<div class="small-title">1. Active scoring model &amp; demo model trainer (<code>train_save.py</code>)</div>')
        if len(sources) > 1:
            src_labels = {"outputs": "Deployed pipeline (outputs/model.joblib)",
                          "demo_saved": "Demo model (demo/models/fraud_model.joblib)"}
            cur_idx = 1 if st.session_state["model_source"] == "demo_saved" else 0
            picked_src = st.radio(
                "Active scoring model across the app",
                options=sources,
                index=cur_idx,
                format_func=lambda s: src_labels.get(s, s),
                horizontal=True,
                key="src_radio",
            )
            if picked_src != be.model_source and not (picked_src == "outputs" and st.session_state["model_source"] == "auto"):
                st.session_state["model_source"] = picked_src
                st.rerun()

        tc1, tc2 = st.columns([2, 1])
        has_best = (ma.DEMO_MODELS / "best_params.json").exists()
        model_opts = ["lgbm", "logreg", "xgb"] + (["lgbm_tuned"] if has_best else [])
        m_choice = tc1.selectbox("Model type to train on full training data", model_opts, key="demo_train_type")
        tc2.write("")
        if tc2.button("Train & save demo model", key="btn_train_demo", type="primary"):
            with st.spinner(f"Training {m_choice} and saving to demo/models/fraud_model.joblib..."):
                try:
                    info = be.train_demo_model(model_type=m_choice)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success(f"Saved {info['model_type']} (threshold {info['threshold']:.2f}, {info['n_features']} features).")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    st.write("")

    # --- 2. Test-set single transaction demo & explanations (demo/predict_demo.py + demo/predictor.py) ---
    with st.container(border=True):
        md('<div class="small-title">2. Inspect a test.csv transaction &amp; feature drivers (<code>predict_demo.py</code> &amp; <code>predictor.py</code>)</div>')
        test_ids = be.test_transaction_ids()
        if not test_ids:
            st.info("Put test.csv in the project folder to inspect real test transactions.")
        else:
            def _pick_random_demo_id():
                seed = int(st.session_state.get("demo_rand_seed", 42))
                res_rand = be.get_test_row(seed=seed)
                st.session_state["demo_rand_seed"] = seed + 1
                if res_rand is not None:
                    st.session_state["demo_pick_id"] = res_rand[0]

            dc1, dc2 = st.columns([2, 1])
            st.session_state.setdefault("demo_pick_id", test_ids[0])
            dc2.write("")
            dc2.button("Pick random test.csv row", on_click=_pick_random_demo_id, key="btn_demo_rand")
            picked_id = dc1.selectbox("Transaction ID from test.csv", test_ids, key="demo_pick_id")
            loaded = be.get_test_row(tx_id=picked_id)
            if loaded is not None:
                tid, trow = loaded
                try:
                    dres = be.predict_single(trow, top_k=6)
                except Exception as exc:
                    dres = None
                    st.error(f"Could not score {tid}: {exc}")
                if dres:
                    dl, dr = st.columns([1.1, 1], gap="large")
                    with dl:
                        prob, thr = dres["prob"], dres["threshold"]
                        kind, text = ("fraud", "Fraud") if dres["is_fraud"] else ("legit", "Legitimate")
                        md(f'<div class="verdict {kind}"><div class="v-text">{html.escape(tid)}: {text}</div>'
                           f'<div class="v-sub">Fraud probability {prob:.2%} (cut-off {thr:.0%}).</div></div>')
                        if dres.get("reasons"):
                            md('<div class="small-title" style="margin-top:10px">Top model drivers</div>')
                            for r in dres["reasons"]:
                                cls = "up" if r["strength"] > 0 else "dn"
                                sign = "+" if r["strength"] > 0 else ""
                                md(f'<div class="driver"><span><span class="fname">{html.escape(r["feature"])}</span>'
                                   f'<span class="fval">val {r["value"]:g}</span></span>'
                                   f'<span class="badge {cls}">{html.escape(r["effect"])} ({sign}{r["strength"]:.3f})</span></div>')
                    with dr:
                        md('<div class="small-title">Raw inputs &amp; JSON output</div>')
                        payload = {
                            "transaction_id": tid,
                            "fraud_probability": round(dres["prob"], 4),
                            "fraud": int(dres["is_fraud"]),
                            "threshold": dres["threshold"],
                            "top_reasons": dres["reasons"],
                        }
                        st.code(json.dumps(payload, indent=2), language="json")

    st.write("")

    # --- 3. Evaluation curves, feature importance & PNG export (demo/evaluate_plots.py) ---
    with st.container(border=True):
        md('<div class="small-title">3. Model evaluation curves, feature importance &amp; PNG plots (<code>evaluate_plots.py</code>)</div>')
        all_oof = be.all_oof_data()
        if all_oof["y"] is not None and all_oof["oof"]:
            c_pr, c_roc = st.columns(2, gap="large")
            pr_fig = go.Figure()
            roc_fig = go.Figure()
            for idx, (m_name, m_p) in enumerate(all_oof["oof"].items()):
                crv = ma.pr_roc_curves(all_oof["y"], m_p)
                color = PALETTE[idx % len(PALETTE)]
                width = 3.0 if m_name == be.winner else 1.8
                pr_fig.add_trace(go.Scatter(
                    x=crv["recall"], y=crv["precision"], mode="lines",
                    name=f"{m_name} ({crv['pr_auc']:.3f})",
                    line=dict(color=color, width=width),
                ))
                roc_fig.add_trace(go.Scatter(
                    x=crv["fpr"], y=crv["tpr"], mode="lines",
                    name=f"{m_name} ({crv['roc_auc']:.3f})",
                    line=dict(color=color, width=width),
                ))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                         line=dict(color=GREY, dash="dot", width=1.5), showlegend=False))
            pr_fig.update_xaxes(title="Recall", range=[0, 1.02])
            pr_fig.update_yaxes(title="Precision", range=[0, 1.05])
            roc_fig.update_xaxes(title="False positive rate", range=[0, 1.02])
            roc_fig.update_yaxes(title="True positive rate", range=[0, 1.05])
            with c_pr:
                md('<div class="small-title">Precision-Recall (AP)</div>')
                style(pr_fig, height=380, margin=dict(l=36, r=24, t=72, b=44))
                pr_fig.update_layout(legend=dict(orientation="h", y=1.22, x=0))
                show(pr_fig)
            with c_roc:
                md('<div class="small-title">ROC (AUC)</div>')
                style(roc_fig, height=380, margin=dict(l=36, r=24, t=72, b=44))
                roc_fig.update_layout(legend=dict(orientation="h", y=1.22, x=0))
                show(roc_fig)
        else:
            st.info(all_oof["note"] or "No out-of-fold score files available.")

        fi = be.feature_importance(15)
        if fi is not None and len(fi):
            md('<div class="small-title" style="margin-top:12px">Top 15 features in the active model</div>')
            max_imp = float(fi["importance"].max()) if len(fi) else 0.1
            fi_fig = go.Figure(go.Bar(
                x=fi["importance"][::-1],
                y=fi["feature"][::-1],
                orientation="h",
                marker_color=INK,
                text=[f"{v:.3f}" for v in fi["importance"][::-1]],
                textposition="outside",
                cliponaxis=False,
            ))
            fi_fig.update_xaxes(title="Importance", range=[0, max(max_imp * 1.25, 0.1)])
            show(style(fi_fig, height=max(320, 28 * len(fi) + 80), margin=dict(l=28, r=48, t=24, b=44)))

        if st.button("Generate & export matplotlib report PNGs (demo/plots/)", key="btn_gen_plots"):
            with st.spinner("Generating PNG plots in demo/plots/..."):
                try:
                    st.session_state["last_plot_res"] = be.generate_demo_plots()
                except Exception as exc:
                    st.error(f"Plot generation failed: {exc}")

        if "last_plot_res" in st.session_state:
            pr = st.session_state["last_plot_res"]
            st.success(f"Saved {len(pr['files'])} plots for {pr['chosen']} "
                       f"(F1={pr['f1']:.4f}, Precision={pr['precision']:.4f}, Recall={pr['recall']:.4f} @ {pr['threshold']:.2f}).")
            p_cols = st.columns(2)
            for idx, fpath in enumerate(pr["files"]):
                p = Path(fpath)
                if p.exists():
                    with p_cols[idx % 2]:
                        st.image(str(p), caption=p.name, use_container_width=True)
                        st.download_button(f"Download {p.name}", data=p.read_bytes(), file_name=p.name,
                                           mime="image/png", key=f"dl_plot_{p.name}")

    st.write("")

    # --- 4. Predictor verification & probability export (demo/check_predictor.py + predict_df) ---
    with st.container(border=True):
        md('<div class="small-title">4. Predictor consistency check &amp; probability export (<code>check_predictor.py</code>)</div>')
        cc1, cc2 = st.columns(2)
        if cc1.button("Run test.csv consistency check", key="btn_check_pred"):
            try:
                st.session_state["last_pred_checks"] = be.check_predictor()
                if be.test is not None:
                    st.session_state["last_demo_scored"] = be.score_batch(be.test)
            except Exception as exc:
                st.error(f"Check failed: {exc}")
        if "last_pred_checks" in st.session_state:
            render_checks(st.session_state["last_pred_checks"])
        if "last_demo_scored" in st.session_state:
            prob_df = st.session_state["last_demo_scored"][["transaction_id", "risk", "fraud"]].rename(
                columns={"risk": "fraud_probability"}
            )
            stretch(cc2.download_button, "Download predictions with probabilities",
                    data=prob_df.to_csv(index=False).encode(),
                    file_name="predictions_with_probabilities.csv", mime="text/csv")

    st.write("")

    # --- 5. LightGBM hyperparameter tuner (demo/tune_lgbm.py) ---
    with st.container(border=True):
        md('<div class="small-title">5. LightGBM hyperparameter tuner (<code>tune_lgbm.py</code>)</div>')
        n_trials = st.slider("Random search trials (5-fold StratifiedKFold)", 5, 25, 10, 5, key="tune_trials")
        if st.button("Run LightGBM random search", key="btn_tune_lgbm"):
            prog = st.progress(0.0, text="Running 5-fold cross-validation trials...")
            try:
                res_tune = be.tune_lgbm(n_trials=n_trials, progress_cb=lambda f: prog.progress(f, text=f"Progress: {f:.0%}"))
                st.session_state["last_tune_result"] = res_tune
                st.success(f"Best F1 = {res_tune['best_f1']:.4f} at threshold {res_tune['threshold']:.2f}. "
                           "Saved best_params.json and oof_lgbm_tuned.npy in demo/models/.")
            except Exception as exc:
                st.error(f"Tuning failed: {exc}")
        if "last_tune_result" in st.session_state:
            rt = st.session_state["last_tune_result"]
            st.json(rt["params"])
            stretch(st.dataframe, rt["trials"], hide_index=True)

# ---------------------------------------------------------------- footer
st.write("")
fa, fb = st.columns([1, 4])
if fa.button("Reload files", key="reload"):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()
fb.caption("Press Reload files after copying new files into outputs/ or demo/models/.")
