"""FraudLens: Streamlit dashboard for the fraud detection model.

Run from inside the ui/ folder:   streamlit run app.py
"""
from __future__ import annotations

import html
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


def style(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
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


# ---------------------------------------------------------------- backend
@st.cache_resource(show_spinner="Loading model files...")
def get_backend():
    return ma.Backend()


@st.cache_data(show_spinner=False)
def score_cached(_be, df, cutoff):
    return _be.score_batch(df)


be = get_backend()
sc, cats = be.schema, be.cats

# ---------------------------------------------------------------- header
SHIELD = ('<svg viewBox="0 0 24 24"><path d="M12 2l8 3v6c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5l8-3z" '
          'fill="white"/></svg>')
mode = pill("Live model", "live") if be.has_model else pill("Demo model", "demo")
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

tab1, tab2, tab3, tab4 = st.tabs(["Check a transaction", "Performance", "Batch scoring", "Models and data"])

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
            md(f'<div class="gauge-note">The dark line is the cut-off. Scores to the right of it are called fraud.</div>')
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
            show(style(cm, 300))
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
            show(style(fig, 300))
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
            scored = score_cached(be, df_in, be.threshold)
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
                show(style(hist, 300))
            with h2:
                md('<div class="small-title">Submission check</div>')
                for c in be.validate(sub, df_in):
                    ic, mark = ("pass", "✓") if c["ok"] else ("fail", "✕")
                    md(f'<div class="check"><span class="ic {ic}">{mark}</span>{html.escape(c["name"])}'
                       f'<span class="dt">{html.escape(c["detail"])}</span></div>')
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
    bar = go.Figure(go.Bar(x=board["best_f1"][::-1], y=board["model"][::-1], orientation="h",
                           marker_color=[INK if m == be.winner else GREY for m in board["model"][::-1]],
                           text=[f"{v:.3f}" for v in board["best_f1"][::-1]], textposition="outside"))
    bar.update_xaxes(title="Best F1", range=[0, max(float(board["best_f1"].max()) * 1.2, 0.1)])
    show(style(bar, 90 + 50 * len(board)))

    md('<div class="sec-title" style="margin-top:18px">What the data shows</div>'
       '<div class="sec-sub">Fraud is rare, and some signals make it more likely.</div>')
    ins = be.insights()
    if ins is None:
        st.info("Put train.csv in the project folder to see these charts.")
    else:
        i1, i2, i3 = st.columns(3, gap="large")
        with i1:
            md('<div class="small-title">Only a few transactions are fraud</div>')
            pie = go.Figure(go.Pie(labels=["Legitimate", "Fraud"], values=[ins["n"] - ins["n_fraud"], ins["n_fraud"]],
                                   hole=0.65, marker_colors=[GREY, RED], textinfo="percent", sort=False))
            pie.update_layout(showlegend=True)
            show(style(pie, 280))
        with i2:
            md('<div class="small-title">Fraud rate by flag</div>')
            if ins["flag_rates"]:
                labels, vals = zip(*ins["flag_rates"])
                f = go.Figure(go.Bar(x=list(labels), y=[v * 100 for v in vals], marker_color=INK,
                                     text=[f"{v:.1%}" for v in vals], textposition="outside"))
                f.update_yaxes(title="Fraud rate (%)", rangemode="tozero")
                show(style(f, 280))
        with i3:
            md('<div class="small-title">Fraud rate by amount vs usual</div>')
            if ins["ratio_rows"]:
                labels, vals = zip(*ins["ratio_rows"])
                f = go.Figure(go.Bar(x=list(labels), y=[v * 100 for v in vals], marker_color=INK,
                                     text=[f"{v:.1%}" for v in vals], textposition="outside"))
                f.update_xaxes(title="Amount compared with usual (1 = lowest fifth, 5 = highest)")
                f.update_yaxes(title="Fraud rate (%)", rangemode="tozero")
                show(style(f, 280))

# ---------------------------------------------------------------- footer
st.write("")
fa, fb = st.columns([1, 4])
if fa.button("Reload files", key="reload"):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()
fb.caption("Press Reload files after copying new files into outputs/.")