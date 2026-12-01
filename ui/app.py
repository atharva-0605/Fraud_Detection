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

INK, MUTED, LINE = "#0F2438", "#55697D", "#DCE5EF"
RED, GREEN, GREY = "#D63946", "#149661", "#B8C6D4"
TEAL, INDIGO, AMBER = "#0D8A9E", "#5558D9", "#D98E04"
PALETTE = [TEAL, INDIGO, AMBER, RED, GREEN, "#7C4DFF", "#0891B2"]


# ---------------------------------------------------------------- helpers
def stretch(fn, *args, **kwargs):
    """Full-width element that works on old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def md(text: str):
    st.markdown(text, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def pill(text: str, kind: str = "", tip: str = "") -> str:
    t = f' title="{esc(tip)}"' if tip else ""
    return f'<span class="pill {kind}"{t}>{esc(text)}</span>'


def info(text: str, kind: str = ""):
    """Small blue 'what does this do' note. `text` may contain simple HTML."""
    md(f'<div class="tip {kind}"><span class="i">i</span><span>{text}</span></div>')


def heading(title: str, sub: str = ""):
    md(f'<div class="sec-title">{title}</div><div class="sec-sub">{sub}</div>')


def small(title: str):
    md(f'<div class="small-title">{title}</div>')


def style(fig, height=340, margin=None):
    m = margin or dict(l=28, r=28, t=44, b=40)
    grid = "rgba(15, 36, 56, 0.08)"
    fig.update_layout(height=height, margin=m,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=13),
                      hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=LINE),
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(gridcolor=grid, zeroline=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=grid, zeroline=False, linecolor=LINE, automargin=True)
    return fig


def show(fig):
    try:
        stretch(st.plotly_chart, fig, theme=None, config={"displayModeBar": False})
    except Exception:
        stretch(st.plotly_chart, fig, config={"displayModeBar": False})


def kpi(label, value, note="", cls="", primary=False, tone="", tip=""):
    extra = (" primary" if primary else "") + (f" {tone}" if tone else "")
    t = f' title="{esc(tip)}"' if tip else ""
    return (f'<div class="kpi{extra}"{t}><div class="l">{label}</div>'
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
        md(f'<div class="check"><span class="ic {ic}">{mark}</span>{esc(c["name"])}'
           f'<span class="dt">{esc(c["detail"])}</span></div>')


def scoreboard_html(m: dict, total: int, scope: str) -> str:
    """Big 'correct out of total' card with a hoverable 4-part bar."""
    correct = m["tp"] + m["tn"]
    acc = correct / total if total else 0.0
    parts = [("tn", m["tn"], "Legitimate, correctly cleared"),
             ("tp", m["tp"], "Fraud, correctly caught"),
             ("fp", m["fp"], "Legitimate, wrongly flagged (false alarm)"),
             ("fn", m["fn"], "Fraud, missed")]
    segs = "".join(
        f'<span class="seg {k}" style="flex:{v}" title="{esc(lbl)}: {v:,} ({v / total:.1%})"></span>'
        for k, v, lbl in parts if v > 0 and total)
    legend = "".join(f'<span><i class="dot {k}"></i>{esc(lbl)}: <b>&nbsp;{v:,}</b></span>'
                     for k, v, lbl in parts)
    return (f'<div class="score"><div class="big">{correct:,}<span>of {total:,} correct</span></div>'
            f'<div class="lab"><b>{acc:.1%}</b> of {esc(scope)} were predicted correctly. '
            f'{m["fp"] + m["fn"]:,} were wrong.</div>'
            f'<div class="segbar">{segs}</div><div class="legend">{legend}</div></div>')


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
    mode = pill("Saved demo model", "live", "A model trained from the Advanced tools tab is being used.")
elif be.has_model:
    mode = pill("Live model", "live", "The real trained model (outputs/model.joblib) is loaded.")
else:
    mode = pill("Demo model", "demo", "No trained model found. Numbers on screen are sample values.")

md(f"""<div class="hdr">
  <div class="brand"><div class="logo">{SHIELD}</div>
    <div><div class="brand-name">FraudLens</div>
    <div class="brand-sub">Fraud detection for ZERO DAY Quantum Hack 2026</div></div></div>
  <div class="pills">{mode}
    {pill("Model: " + be.winner, "model", "The model that makes every prediction in this app.")}
    {pill(f"Cut-off: {be.threshold:.2f}", "cutoff", "A transaction scoring at or above this risk is called fraud.")}</div>
</div>""")

if not be.has_model:
    md('<div class="notice"><b>Demo mode.</b> The trained model was not found in <code>outputs/</code>, '
       'so the numbers below are sample values. Merge the ML branch, then press '
       '<b>Reload files</b> at the bottom of the page.</div>')
if be.notes:
    with st.expander("Details about the files"):
        for n in be.notes:
            st.write("- " + n)

with st.expander("New here? 30-second guide"):
    st.markdown(
        "- **Check a transaction**: type in one payment and see if the model calls it fraud, and why.\n"
        "- **Performance**: how many predictions were right, and how F1, Recall and Precision change with the cut-off.\n"
        "- **Batch scoring**: upload `test.csv`, check the file, and **download `predictions.csv`**.\n"
        "- **Models & data**: compare the models we trained and see what the data says about fraud.\n"
        "- **Advanced tools**: retrain, tune, export plots and run consistency checks.\n\n"
        "Hover over most cards, buttons and chart points for a short explanation.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Check a transaction",
    "Performance",
    "Batch scoring",
    "Models & data",
    "Advanced tools",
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
st.session_state.setdefault("history", [])


def apply_row(row: dict):
    for k, v in row.items():
        st.session_state[f"in_{k}"] = clip(v, k) if k in BOUNDS else v


def apply_preset(name):
    st.session_state.pop("loaded_id", None)
    apply_row(PRESETS[name])


def load_random_test():
    seed = int(st.session_state.get("rand_seed", 7))
    st.session_state["rand_seed"] = seed + 1
    got = be.get_test_row(seed=seed)
    if got is not None:
        st.session_state["loaded_id"] = got[0]
        apply_row(got[1])


def save_check(entry: dict):
    hist = st.session_state.setdefault("history", [])
    hist.insert(0, entry)
    del hist[10:]


def clear_history():
    st.session_state["history"] = []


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
               "steps": [{"range": [0, thr * 100], "color": "#E6F5EC"},
                         {"range": [thr * 100, 100], "color": "#FDECEA"}],
               "threshold": {"line": {"color": INK, "width": 3}, "thickness": 0.9, "value": thr * 100}}))
    fig.update_layout(height=210, margin=dict(l=24, r=24, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
    return fig


def drivers_fig(reasons: list[dict]):
    rs = reasons[::-1]
    fig = go.Figure(go.Bar(
        x=[r["strength"] for r in rs], y=[r["feature"] for r in rs], orientation="h",
        marker_color=[RED if r["strength"] > 0 else GREEN for r in rs],
        customdata=[[r["value"], r["effect"]] for r in rs],
        hovertemplate="<b>%{y}</b><br>value: %{customdata[0]:g}<br>%{customdata[1]}<extra></extra>"))
    fig.update_xaxes(title="← lowers risk   |   raises risk →", zeroline=True, zerolinecolor=MUTED)
    return style(fig, height=max(190, 38 * len(rs) + 70), margin=dict(l=10, r=14, t=8, b=50))


with tab1:
    heading("Check a transaction",
            "Describe one payment and the model tells you if it looks like fraud. "
            "The answer updates as soon as you change any field.")
    info("<b>Quick start:</b> press <b>Load high-risk example</b> and watch the verdict flip. "
         "The dark line on the gauge is the cut-off. Hover over any field's <b>?</b> for help.")

    b1, b2, b3, _sp = st.columns([1, 1, 1.15, 1.6])
    b1.button("Load normal example", on_click=apply_preset, args=("normal",), key="btn_normal",
              help="Fills the form with an everyday, low-risk payment.")
    b2.button("Load high-risk example", on_click=apply_preset, args=("risky",), key="btn_risky",
              help="Fills the form with a suspicious payment: big amount, night time, new device, foreign.")
    b3.button("Load random test.csv row", on_click=load_random_test, key="btn_rand_row",
              disabled=be.test is None,
              help="Picks a real transaction from test.csv and fills the form with it."
              if be.test is not None else "Needs test.csv in the project folder.")
    if st.session_state.get("loaded_id"):
        st.caption(f"Loaded transaction **{st.session_state['loaded_id']}** from test.csv.")

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            small('<span class="card-tag teal"></span>Payment')
            c1, c2 = st.columns(2)
            c1.number_input("Amount", min_value=0.0, step=10.0, format="%.2f", key="in_amount",
                            help="How much this payment is for.")
            c2.number_input("Usual average amount", min_value=0.0, step=10.0, format="%.2f",
                            key="in_average_transaction_amount",
                            help="The customer's average transaction amount. Much bigger payments look riskier.")
            c3, c4 = st.columns(2)
            c3.selectbox("Payment type", cats["transaction_type"], key="in_transaction_type",
                         help="How the customer paid.")
            c4.slider("Hour of day (0 to 23)", 0, 23, key="in_transaction_hour",
                      help="Late-night hours (0 to 5) are more often fraud.")
        with st.container(border=True):
            small('<span class="card-tag indigo"></span>Device and behaviour')
            d1, d2 = st.columns(2)
            d1.selectbox("Device type", cats["device_type"], key="in_device_type",
                         help="The kind of device used for this payment.")
            with d2:
                st.toggle("New device", key="in_new_device",
                          help="Turn on if the customer has never used this device before.")
                st.toggle("International transaction", key="in_international_transaction",
                          help="Turn on if the payment goes outside the customer's country.")
            d3, d4 = st.columns(2)
            d3.slider("Failed attempts", *BOUNDS["failed_attempts"], key="in_failed_attempts",
                      help="Failed payment or login tries just before this one.")
            d4.slider("Transactions in the last hour", *BOUNDS["transactions_last_1h"],
                      key="in_transactions_last_1h",
                      help="A burst of payments in a short time is a common fraud pattern.")
        with st.container(border=True):
            small('<span class="card-tag amber"></span>Account and risk scores')
            e1, e2 = st.columns(2)
            e1.number_input("Account age (days)", min_value=0, step=1, key="in_account_age_days",
                            help="Very new accounts are riskier.")
            e2.number_input("Previous transactions", min_value=0, step=1, key="in_previous_transactions",
                            help="How many payments this account made before.")
            e3, e4 = st.columns(2)
            e3.slider("Location risk", *BOUNDS["location_risk"], step=risk_step("location_risk"),
                      key="in_location_risk", help="Risk score of where the payment came from (0 low, 1 high).")
            e4.slider("Merchant risk", *BOUNDS["merchant_risk"], step=risk_step("merchant_risk"),
                      key="in_merchant_risk", help="Risk score of the shop or service being paid (0 low, 1 high).")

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
            kind, text, ic = ("fraud", "Fraud", "!") if res["is_fraud"] else ("legit", "Legitimate", "✓")
            gap = abs(prob - thr) * 100
            side = "above" if res["is_fraud"] else "below"
            md(f'<div class="verdict {kind}" title="The model\'s answer for the details on the left.">'
               f'<div class="v-ic">{ic}</div><div><div class="v-text">{text}</div>'
               f'<div class="v-sub">Risk score {prob:.0%}, which is {gap:.0f} points {side} '
               f'the {thr:.0%} cut-off.</div></div></div>')
            show(gauge(prob, thr))
            md('<div class="gauge-note">The dark line is the cut-off. Scores to the right of it are called fraud.</div>')
            chips = "".join(f'<span class="chip warn">{esc(f)}</span>' for f in res["flags"]) \
                or '<span class="chip ok">No warning signs found</span>'
            md(f'<div class="small-title">Warning signs</div>{chips}')
            st.caption("Warning signs are simple rule checks on your inputs. The risk score comes from the model.")
            if res.get("reasons"):
                md('<div class="small-title" style="margin-top:8px">Why the model said this</div>')
                show(drivers_fig(res["reasons"]))
                st.caption("Red bars pushed the score up, green bars pushed it down. Hover a bar for details.")
            entry = {"Amount": row["amount"], "Type": row["transaction_type"],
                     "Hour": row["transaction_hour"], "Risk": round(prob * 100, 1),
                     "Verdict": text, "Warning signs": ", ".join(res["flags"]) or "None"}
            st.button("+ Save this check to compare", on_click=save_check, args=(entry,), key="btn_save",
                      help="Adds this result to the history table below so you can compare scenarios.")

    if st.session_state["history"]:
        st.write("")
        small("Saved checks")
        stretch(st.dataframe, pd.DataFrame(st.session_state["history"]), hide_index=True,
                column_config={"Risk": st.column_config.ProgressColumn(
                    "Risk score", min_value=0, max_value=100, format="%.0f%%")})
        st.button("Clear saved checks", on_click=clear_history, key="btn_clear_hist")

# ================================================================ TAB 2
with tab2:
    data = be.threshold_data()
    heading("How well does the model work?",
            "See how many predictions were right and where it went wrong. "
            "Move the cut-off to see the trade-off. Judges rank teams by F1, then Recall, then Precision.")
    if data["y"] is None:
        st.warning(data["note"])
    else:
        y, p = data["y"], data["p"]
        total = len(y)
        if data["source"] == "demo":
            md(pill("Sample data", "demo", "These numbers are made up so the page can be previewed."))
        info("<b>How this is measured:</b> the model predicted every training transaction without having "
             "seen it (cross-validation), then we compared each prediction with the real answer. "
             "The real test.csv answers are hidden, so they cannot be scored here.")

        dep_t = float(min(max(round(be.threshold, 2), 0.05), 0.95))
        st.session_state.setdefault("cut", dep_t)
        cv = ma.metric_curve(y, p)
        best_t = float(cv.loc[cv["f1"].idxmax(), "threshold"])

        def _set_cut(v):
            st.session_state["cut"] = float(v)

        s1, s2, s3 = st.columns([4, 1.3, 1.3])
        t = s1.slider("Cut-off: a transaction at or above this risk score is called fraud",
                      0.05, 0.95, step=0.01, key="cut",
                      help="Lower = catch more fraud but raise more false alarms. Higher = fewer alarms but more missed fraud.")
        s2.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
        s2.button("Use deployed", on_click=_set_cut, args=(dep_t,), key="btn_cut_dep",
                  help=f"Jump to the cut-off we submit with ({dep_t:.2f}).")
        s3.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
        s3.button("Find best F1", on_click=_set_cut, args=(best_t,), key="btn_cut_best",
                  help=f"Jump to the cut-off with the highest F1 on this data ({best_t:.2f}).")

        t = float(t)
        m, dep = ma.metrics_at(y, p, t), ma.metrics_at(y, p, dep_t)
        at_dep = abs(t - dep_t) < 1e-6

        md(scoreboard_html(m, total, "training transactions"))

        n_fraud, n_legit = m["tp"] + m["fn"], m["tn"] + m["fp"]
        r = st.columns(4)
        r[0].markdown(kpi("Fraud caught", f"{m['tp']:,}", f"of {n_fraud:,} real fraud cases", "flat", tone="good",
                          tip="Fraud that the model correctly flagged (true positives)."), unsafe_allow_html=True)
        r[1].markdown(kpi("Fraud missed", f"{m['fn']:,}", "slipped through", "flat", tone="bad",
                          tip="Real fraud that the model called legitimate (false negatives). Lowers Recall."),
                      unsafe_allow_html=True)
        r[2].markdown(kpi("False alarms", f"{m['fp']:,}", f"of {n_legit:,} legitimate", "flat", tone="warn",
                          tip="Legitimate payments wrongly flagged (false positives). Lowers Precision."),
                      unsafe_allow_html=True)
        r[3].markdown(kpi("Legitimate cleared", f"{m['tn']:,}", "correctly passed", "flat", tone="good",
                          tip="Legitimate payments correctly left alone (true negatives)."), unsafe_allow_html=True)
        st.write("")

        cols = st.columns(4)
        specs = [("F1 score", "f1", True, "Balance of Precision and Recall. This is the main ranking score."),
                 ("Recall", "recall", False, "Share of real fraud we caught. Tie-breaker 1."),
                 ("Precision", "precision", False, "Share of flagged transactions that really were fraud. Tie-breaker 2.")]
        for col, (label, key, prim, tip) in zip(cols, specs):
            note, cls = delta_note(m[key] - dep[key], at_dep)
            col.markdown(kpi(label, f"{m[key]:.3f}", note, cls, primary=prim, tip=tip), unsafe_allow_html=True)
        cols[3].markdown(kpi("Flagged as fraud", f"{m['flagged']:,}", f"out of {total:,} transactions", "flat",
                             tone="info", tip="How many transactions the model calls fraud at this cut-off."),
                         unsafe_allow_html=True)
        st.write("")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            small("What the model got right and wrong")
            z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            text = [[f"{v:,}<br>{v / total:.1%}" for v in rw] for rw in z]
            names = [["Legitimate, correctly cleared", "False alarm"], ["Fraud missed", "Fraud caught"]]
            hover = [[f"<b>{names[i][j]}</b><br>{z[i][j]:,} transactions ({z[i][j] / total:.1%})"
                      for j in range(2)] for i in range(2)]
            cm = go.Figure(go.Heatmap(z=[[0, 1], [1, 0]], x=["Called legitimate", "Called fraud"],
                                      y=["Really legitimate", "Really fraud"], text=text,
                                      texttemplate="%{text}", showscale=False,
                                      colorscale=[[0, "#E6F5EC"], [1, "#FDECEA"]], xgap=4, ygap=4,
                                      hovertext=hover, hoverinfo="text", textfont=dict(size=15, color=INK)))
            cm.update_yaxes(autorange="reversed")
            show(style(cm, 320))
            st.caption("Green boxes are correct. Red boxes are mistakes: top right = false alarms, bottom left = missed fraud.")
        with g2:
            small("Scores at every cut-off")
            fig = go.Figure()
            for name, key, color, w in [("F1", "f1", TEAL, 3.5), ("Recall", "recall", RED, 2),
                                        ("Precision", "precision", INDIGO, 2)]:
                extra = dict(fill="tozeroy", fillcolor="rgba(13, 138, 158, 0.10)") if key == "f1" else {}
                fig.add_trace(go.Scatter(x=cv["threshold"], y=cv[key], name=name, mode="lines",
                                         line=dict(color=color, width=w),
                                         hovertemplate=name + " %{y:.3f}<extra></extra>", **extra))
            fig.add_vline(x=t, line_dash="dash", line_color=INK)
            if not at_dep:
                fig.add_vline(x=dep_t, line_dash="dot", line_color=MUTED)
            fig.update_xaxes(title="Cut-off")
            fig.update_layout(hovermode="x unified")
            show(style(fig, 320))
            st.caption("Dashed line: your cut-off. Dotted line: the deployed cut-off. Hover to read values.")

        small("Why we tuned the cut-off")
        d50 = ma.metrics_at(y, p, 0.50)
        rows = [("Default cut-off", 0.50, d50, False), ("Deployed cut-off", dep_t, dep, True)]
        if not at_dep and abs(t - 0.50) > 1e-9:
            rows.append(("Your cut-off", t, m, False))
        body = "".join(
            f'<tr class="{"hl" if hl else ""}"><td>{n}</td><td>{c:.2f}</td><td>{rr["f1"]:.3f}</td>'
            f'<td>{rr["recall"]:.3f}</td><td>{rr["precision"]:.3f}</td><td>{rr["tp"]:,} of {rr["tp"] + rr["fn"]:,}</td></tr>'
            for n, c, rr, hl in rows)
        md(f'<table class="tbl"><tr><th>Setting</th><th>Cut-off</th><th>F1</th><th>Recall</th>'
           f'<th>Precision</th><th>Fraud caught</th></tr>{body}</table>')
        st.write("")
        md(f'<div class="callout"><b>Why not just accuracy?</b> Calling every transaction legitimate is '
           f'{1 - y.mean():.1%} accurate, yet it catches no fraud at all (F1 = 0). '
           f'That is why we judge the model by F1, Recall and Precision.</div>')
        st.caption("These scores come from cross-validation on the training data. "
                   "The hidden test score is only known to the organisers.")

        cv_df = pd.DataFrame({"actual_fraud": y, "risk_score": np.round(p, 4),
                              "predicted_fraud": (p >= t).astype(int)})
        cv_df["correct"] = (cv_df["actual_fraud"] == cv_df["predicted_fraud"]).astype(int)
        st.write("")
        stretch(st.download_button, "⬇ Download these results (CSV)", data=cv_df.to_csv(index=False).encode(),
                file_name="cross_validated_results.csv", mime="text/csv", key="dl_cv",
                help="One row per training transaction: the real answer, the risk score, the prediction at "
                     "your cut-off, and whether it was correct. This is not the submission file.")

# ================================================================ TAB 3
with tab3:
    heading("Score a whole file",
            "Upload test.csv to get a prediction for every row, check the file before you submit it, "
            "and download predictions.csv.")
    up = st.file_uploader("Upload test.csv", type="csv", label_visibility="collapsed",
                          help="A CSV with transaction_id and the 13 transaction columns.")
    local = ma.ROOT / "test.csv"
    use_local = False
    if up is None and local.exists():
        use_local = st.checkbox("Use test.csv from the project folder", value=False,
                                help="Skips the upload and reads test.csv that sits in the project folder.")

    df_in = None
    try:
        if up is not None:
            df_in = pd.read_csv(up)
        elif use_local:
            df_in = pd.read_csv(local)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")

    if df_in is None:
        md('<div class="steps">'
           '<div class="step"><div class="n">1</div><div class="t">Upload test.csv</div>'
           '<div class="s">Drop the file in the box above, or tick the project-folder option.</div></div>'
           '<div class="step"><div class="n">2</div><div class="t">Review the results</div>'
           '<div class="s">See how many transactions are flagged and which look riskiest.</div></div>'
           '<div class="step"><div class="n">3</div><div class="t">Download predictions.csv</div>'
           '<div class="s">Make sure all six submission checks pass, then submit the file.</div></div></div>')
    else:
        try:
            scored = score_cached(be, df_in, be.threshold, be.model_source, be.winner)
        except Exception as exc:
            scored = None
            st.error(str(exc))
        if scored is not None:
            sub = scored[["transaction_id", "fraud"]].copy()
            n, flagged = len(scored), int(scored["fraud"].sum())

            has_labels = "fraud" in df_in.columns
            y_true = None
            if has_labels:
                y_true = pd.to_numeric(df_in["fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
                scored = scored.assign(actual=y_true)

            k = st.columns(4)
            k[0].markdown(kpi("Transactions scored", f"{n:,}", "rows in the file", "flat",
                              tip="Every row of the uploaded file received a prediction."), unsafe_allow_html=True)
            k[1].markdown(kpi("Flagged as fraud", f"{flagged:,}", "predicted fraud", "flat", primary=True,
                              tip="Rows where the risk score reached the cut-off."), unsafe_allow_html=True)
            k[2].markdown(kpi("Share flagged", f"{flagged / n:.1%}", "of all rows", "flat", tone="info",
                              tip="Flagged rows divided by all rows."), unsafe_allow_html=True)
            k[3].markdown(kpi("Cut-off used", f"{be.threshold:.2f}", "deployed cut-off", "flat", tone="info",
                              tip="The risk score at or above which a row is called fraud."), unsafe_allow_html=True)
            st.write("")

            d1, d2, _sp = st.columns([1.3, 1.7, 2])
            stretch(d1.download_button, "⬇ Download predictions.csv", data=sub.to_csv(index=False).encode(),
                    file_name="predictions.csv", mime="text/csv", type="primary", key="dl_pred",
                    help="The submission file: exactly two columns, transaction_id and fraud (0 or 1).")
            prob_df = scored[["transaction_id", "risk", "fraud"]].rename(columns={"risk": "fraud_probability"})
            stretch(d2.download_button, "⬇ Download with probabilities", data=prob_df.to_csv(index=False).encode(),
                    file_name="predictions_with_probabilities.csv", mime="text/csv", key="dl_prob",
                    help="Same rows, plus the risk score. For checking only, do not submit this one.")
            st.write("")

            if has_labels:
                mm = ma.metrics_at(y_true, scored["risk"].to_numpy(), be.threshold)
                small("Correct predictions in this file")
                info("This file has a <b>fraud</b> column, so every prediction can be checked against the real answer. "
                     "If this is train.csv, the final model has already seen these rows, so the scores look "
                     "better than they will on the hidden test data.", "indigo")
                md(scoreboard_html(mm, n, "rows in this file"))
                st.write("")

            h1, h2 = st.columns([1.2, 1], gap="large")
            with h1:
                small("Risk scores across the file")
                risk_pct = scored["risk"] * 100
                is_f = scored["fraud"] == 1
                hist = go.Figure()
                hist.add_trace(go.Histogram(x=risk_pct[~is_f], name="Called legitimate", marker_color=TEAL,
                                            xbins=dict(start=0, end=100, size=2.5)))
                hist.add_trace(go.Histogram(x=risk_pct[is_f], name="Called fraud", marker_color=RED,
                                            xbins=dict(start=0, end=100, size=2.5)))
                hist.update_layout(barmode="stack", bargap=0.04)
                hist.add_vline(x=be.threshold * 100, line_dash="dash", line_color=INK,
                               annotation_text="cut-off", annotation_font_color=INK)
                hist.update_xaxes(title="Risk score (%)")
                hist.update_yaxes(title="Transactions")
                show(style(hist, 320))
            with h2:
                small("Submission check")
                render_checks(be.validate(sub, df_in))
                team = be.compare_with_team(sub)
                if team:
                    same = team["different"] == 0
                    msg = (f"Matches the team's predictions.csv on all {team['compared']:,} rows."
                           if same else
                           f"{team['different']:,} rows differ from the team's predictions.csv "
                           f"({team['ui_flagged']:,} flagged here, {team['team_flagged']:,} there).")
                    md(f'<div class="callout">{msg}</div>')

            st.write("")
            small("Explore every prediction")
            f1c, f2c = st.columns([1.3, 1.2])
            view = f1c.radio("Show", ["All", "Fraud only", "Legitimate only"], horizontal=True, key="batch_view",
                             help="Filter the table by the model's verdict.")
            q = f2c.text_input("Find a transaction ID", key="batch_q", placeholder="Type part of an ID",
                               help="Shows only rows whose ID contains what you type.")
            tbl = scored.copy()
            tbl["Risk"] = tbl["risk"] * 100
            tbl["Verdict"] = np.where(tbl["fraud"] == 1, "Fraud", "Legitimate")
            if has_labels:
                tbl["Result"] = np.where(tbl["fraud"] == tbl["actual"], "Correct", "Wrong")
            if view == "Fraud only":
                tbl = tbl[tbl["fraud"] == 1]
            elif view == "Legitimate only":
                tbl = tbl[tbl["fraud"] == 0]
            if q.strip():
                tbl = tbl[tbl["transaction_id"].astype(str).str.contains(q.strip(), case=False, regex=False)]
            tbl = tbl.sort_values("Risk", ascending=False)
            show_cols = ["transaction_id", "Risk", "Verdict"] + (["Result"] if has_labels else [])
            st.caption(f"Showing {len(tbl):,} of {n:,} rows, highest risk first.")
            stretch(st.dataframe, tbl[show_cols], hide_index=True,
                    column_config={"transaction_id": "Transaction ID",
                                   "Risk": st.column_config.ProgressColumn(
                                       "Risk score", min_value=0, max_value=100, format="%.1f%%")})

# ================================================================ TAB 4
with tab4:
    heading("Models and data",
            "Compare the models we trained, see which signals matter, and what the data says about fraud.")
    t_lb, t_cv, t_ft, t_dt = st.tabs(["Leaderboard", "Curves", "What drives fraud", "Data insights"])

    with t_lb:
        info("Every model was scored the same way. The highlighted one is deployed. "
             "<b>Best F1</b> is the highest F1 that model reaches at its best cut-off.")
        board, src = be.leaderboard()
        if src == "demo":
            md(pill("Sample data", "demo", "These numbers are made up so the page can be previewed."))
        board = board.copy()
        board["Deployed"] = np.where(board["model"] == be.winner, "Yes", "")
        stretch(st.dataframe, board, hide_index=True, column_config={
            "model": "Model",
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f",
                                                    help="Area under the Precision-Recall curve. Higher is better."),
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
            x=board["best_f1"][::-1], y=board["model"][::-1], orientation="h",
            marker_color=[TEAL if mname == be.winner else GREY for mname in board["model"][::-1]],
            text=[f"{v:.3f}" for v in board["best_f1"][::-1]], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Best F1 %{x:.3f}<extra></extra>"))
        bar.update_xaxes(title="Best F1", range=[0, max(max_f1 * 1.3, 0.1)])
        show(style(bar, height=max(260, 48 * len(board) + 80), margin=dict(l=24, r=48, t=24, b=44)))

    with t_cv:
        info("<b>Precision-Recall</b> shows how many flagged transactions are real fraud as you try to catch more of it. "
             "<b>ROC</b> compares the catch rate with the false-alarm rate. Curves closer to the top-right "
             "(PR) or top-left (ROC) are better. Numbers in brackets are the area under each curve.")
        all_oof = be.all_oof_data()
        if all_oof["y"] is not None and all_oof["oof"]:
            c_pr, c_roc = st.columns(2, gap="large")
            pr_fig, roc_fig = go.Figure(), go.Figure()
            for idx, (m_name, m_p) in enumerate(all_oof["oof"].items()):
                crv = ma.pr_roc_curves(all_oof["y"], m_p)
                color = PALETTE[idx % len(PALETTE)]
                width = 3.2 if m_name == be.winner else 1.8
                pr_fig.add_trace(go.Scatter(x=crv["recall"], y=crv["precision"], mode="lines",
                                            name=f"{m_name} ({crv['pr_auc']:.3f})", line=dict(color=color, width=width)))
                roc_fig.add_trace(go.Scatter(x=crv["fpr"], y=crv["tpr"], mode="lines",
                                             name=f"{m_name} ({crv['roc_auc']:.3f})", line=dict(color=color, width=width)))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                         line=dict(color=GREY, dash="dot", width=1.5), showlegend=False))
            pr_fig.update_xaxes(title="Recall", range=[0, 1.02])
            pr_fig.update_yaxes(title="Precision", range=[0, 1.05])
            roc_fig.update_xaxes(title="False positive rate", range=[0, 1.02])
            roc_fig.update_yaxes(title="True positive rate", range=[0, 1.05])
            with c_pr:
                small("Precision-Recall (AP)")
                style(pr_fig, height=380, margin=dict(l=36, r=24, t=72, b=44))
                pr_fig.update_layout(legend=dict(orientation="h", y=1.22, x=0))
                show(pr_fig)
            with c_roc:
                small("ROC (AUC)")
                style(roc_fig, height=380, margin=dict(l=36, r=24, t=72, b=44))
                roc_fig.update_layout(legend=dict(orientation="h", y=1.22, x=0))
                show(roc_fig)
            st.caption("Tip: click a name in the legend to hide or show that model.")
        else:
            st.info(all_oof["note"] or "No out-of-fold score files available.")

    with t_ft:
        info("A longer bar means the active model relies on that signal more when deciding.")
        fi = be.feature_importance(15)
        if fi is not None and len(fi):
            max_imp = float(fi["importance"].max()) if len(fi) else 0.1
            fi_fig = go.Figure(go.Bar(
                x=fi["importance"][::-1], y=fi["feature"][::-1], orientation="h", marker_color=TEAL,
                text=[f"{v:.3f}" for v in fi["importance"][::-1]], textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>importance %{x:.3f}<extra></extra>"))
            fi_fig.update_xaxes(title="Importance", range=[0, max(max_imp * 1.25, 0.1)])
            show(style(fi_fig, height=max(320, 28 * len(fi) + 80), margin=dict(l=28, r=48, t=24, b=44)))
        else:
            st.info("Feature importance is not available for this model.")

    with t_dt:
        info("Fraud is rare, and some signals make it more likely. These charts use <code>train.csv</code>.")
        ins = be.insights()
        if ins is None:
            st.info("Put train.csv in the project folder to see these charts.")
        else:
            i1, i2, i3 = st.columns(3, gap="medium")
            with i1:
                small("Only a few transactions are fraud")
                pie = go.Figure(go.Pie(
                    labels=["Legitimate", "Fraud"], values=[ins["n"] - ins["n_fraud"], ins["n_fraud"]],
                    hole=0.62, marker_colors=[TEAL, RED], textinfo="percent", sort=False,
                    hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
                style(pie, height=340, margin=dict(l=20, r=20, t=54, b=24))
                pie.update_layout(showlegend=True, legend=dict(orientation="h", y=1.14, x=0.5, xanchor="center"))
                show(pie)
            with i2:
                small("Fraud rate by flag")
                if ins["flag_rates"]:
                    labels, vals = zip(*ins["flag_rates"])
                    ymax = max(max(vals) * 100 * 1.32, 5.0)
                    bar_colors = [TEAL if str(l).endswith("No") else INDIGO for l in labels]
                    f = go.Figure(go.Bar(x=list(labels), y=[v * 100 for v in vals], marker_color=bar_colors,
                                         text=[f"{v:.1%}" for v in vals], textposition="outside", cliponaxis=False,
                                         hovertemplate="%{x}<br>fraud rate %{y:.1f}%<extra></extra>"))
                    f.update_xaxes(tickangle=-18)
                    f.update_yaxes(title="Fraud rate (%)", range=[0, ymax])
                    show(style(f, height=340, margin=dict(l=36, r=24, t=42, b=64)))
            with i3:
                small("Fraud rate by amount vs usual")
                if ins["ratio_rows"]:
                    labels, vals = zip(*ins["ratio_rows"])
                    ymax = max(max(vals) * 100 * 1.32, 5.0)
                    q_colors = [TEAL, "#2A7EB3", INDIGO, AMBER, RED]
                    f = go.Figure(go.Bar(x=list(labels), y=[v * 100 for v in vals],
                                         marker_color=[q_colors[idx % len(q_colors)] for idx in range(len(labels))],
                                         text=[f"{v:.1%}" for v in vals], textposition="outside", cliponaxis=False,
                                         hovertemplate="Group %{x}<br>fraud rate %{y:.1f}%<extra></extra>"))
                    f.update_xaxes(title="Amount group (1 = low, 5 = high)")
                    f.update_yaxes(title="Fraud rate (%)", range=[0, ymax])
                    show(style(f, height=340, margin=dict(l=36, r=24, t=42, b=56)))

# ================================================================ TAB 5 (Advanced tools)
with tab5:
    heading("Advanced tools",
            "For the ML team: switch the scoring model, retrain, inspect single test rows, export report plots, "
            "run consistency checks and tune LightGBM.")

    # --- 1. Model source & trainer (demo/train_save.py) ---
    with st.container(border=True):
        small("1. Active scoring model &amp; demo model trainer (<code>train_save.py</code>)")
        info("Choose which saved model the whole app uses, or train a fresh demo model on the full training data.")
        if len(sources) > 1:
            src_labels = {"outputs": "Deployed pipeline (outputs/model.joblib)",
                          "demo_saved": "Demo model (demo/models/fraud_model.joblib)"}
            cur_idx = 1 if st.session_state["model_source"] == "demo_saved" else 0
            picked_src = st.radio(
                "Active scoring model across the app", options=sources, index=cur_idx,
                format_func=lambda s: src_labels.get(s, s), horizontal=True, key="src_radio",
                help="Every tab switches to the model you pick here.")
            if picked_src != be.model_source and not (picked_src == "outputs" and st.session_state["model_source"] == "auto"):
                st.session_state["model_source"] = picked_src
                st.rerun()

        tc1, tc2 = st.columns([2, 1])
        has_best = (ma.DEMO_MODELS / "best_params.json").exists()
        model_opts = ["lgbm", "logreg", "xgb"] + (["lgbm_tuned"] if has_best else [])
        m_choice = tc1.selectbox("Model type to train on full training data", model_opts, key="demo_train_type",
                                 help="lgbm and xgb are tree models, logreg is a simple linear model.")
        tc2.write("")
        if tc2.button("Train & save demo model", key="btn_train_demo", type="primary",
                      help="Trains on all of train.csv and saves it to demo/models/."):
            with st.spinner(f"Training {m_choice} and saving to demo/models/fraud_model.joblib..."):
                try:
                    info_t = be.train_demo_model(model_type=m_choice)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success(f"Saved {info_t['model_type']} (threshold {info_t['threshold']:.2f}, "
                               f"{info_t['n_features']} features).")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    st.write("")

    # --- 2. Test-set single transaction demo & explanations (demo/predict_demo.py + demo/predictor.py) ---
    with st.container(border=True):
        small("2. Inspect a test.csv transaction &amp; feature drivers (<code>predict_demo.py</code> &amp; <code>predictor.py</code>)")
        info("Pick any transaction from test.csv to see the verdict, the top reasons, and the JSON the model returns.")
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
            dc2.button("Pick random test.csv row", on_click=_pick_random_demo_id, key="btn_demo_rand",
                       help="Jumps to a random transaction ID.")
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
                        kind, text, ic = ("fraud", "Fraud", "!") if dres["is_fraud"] else ("legit", "Legitimate", "✓")
                        md(f'<div class="verdict {kind}"><div class="v-ic">{ic}</div><div>'
                           f'<div class="v-text">{esc(tid)}: {text}</div>'
                           f'<div class="v-sub">Fraud probability {prob:.2%} (cut-off {thr:.0%}).</div></div></div>')
                        if dres.get("reasons"):
                            md('<div class="small-title" style="margin-top:10px">Top model drivers</div>')
                            for r in dres["reasons"]:
                                cls = "up" if r["strength"] > 0 else "dn"
                                sign = "+" if r["strength"] > 0 else ""
                                md(f'<div class="driver"><span><span class="fname">{esc(r["feature"])}</span>'
                                   f'<span class="fval">val {r["value"]:g}</span></span>'
                                   f'<span class="badge {cls}">{esc(r["effect"])} ({sign}{r["strength"]:.3f})</span></div>')
                    with dr:
                        small("Raw output (JSON)")
                        payload = {
                            "transaction_id": tid,
                            "fraud_probability": round(dres["prob"], 4),
                            "fraud": int(dres["is_fraud"]),
                            "threshold": dres["threshold"],
                            "top_reasons": dres["reasons"],
                        }
                        st.code(json.dumps(payload, indent=2), language="json")

    st.write("")

    # --- 3. PNG export (demo/evaluate_plots.py) ---
    with st.container(border=True):
        small("3. Export report plots as PNG (<code>evaluate_plots.py</code>)")
        info("Creates four ready-to-use images (curves, confusion matrix, cut-off curve, feature importance) "
             "for slides or a report. The live versions of these charts are on the <b>Models &amp; data</b> tab.")
        if st.button("Generate & export report PNGs (demo/plots/)", key="btn_gen_plots",
                     help="Saves the images into demo/plots/ and shows them here."):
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
                p_img = Path(fpath)
                if p_img.exists():
                    with p_cols[idx % 2]:
                        stretch(st.image, str(p_img), caption=p_img.name)
                        st.download_button(f"Download {p_img.name}", data=p_img.read_bytes(), file_name=p_img.name,
                                           mime="image/png", key=f"dl_plot_{p_img.name}")

    st.write("")

    # --- 4. Predictor verification & probability export (demo/check_predictor.py + predict_df) ---
    with st.container(border=True):
        small("4. Predictor consistency check &amp; probability export (<code>check_predictor.py</code>)")
        info("Re-scores test.csv and compares the result with the saved files from the ML team. "
             "A red cross means something does not match.")
        cc1, cc2 = st.columns(2)
        if cc1.button("Run test.csv consistency check", key="btn_check_pred",
                      help="Compares row order, probabilities and labels with the saved files."):
            try:
                st.session_state["last_pred_checks"] = be.check_predictor()
                if be.test is not None:
                    st.session_state["last_demo_scored"] = be.score_batch(be.test)
            except Exception as exc:
                st.error(f"Check failed: {exc}")
        if "last_pred_checks" in st.session_state:
            render_checks(st.session_state["last_pred_checks"])
        if "last_demo_scored" in st.session_state:
            prob_df2 = st.session_state["last_demo_scored"][["transaction_id", "risk", "fraud"]].rename(
                columns={"risk": "fraud_probability"})
            stretch(cc2.download_button, "⬇ Download predictions with probabilities",
                    data=prob_df2.to_csv(index=False).encode(),
                    file_name="predictions_with_probabilities.csv", mime="text/csv", key="dl_prob_adv")

    st.write("")

    # --- 5. LightGBM hyperparameter tuner (demo/tune_lgbm.py) ---
    with st.container(border=True):
        small("5. LightGBM hyperparameter tuner (<code>tune_lgbm.py</code>)")
        info("Tries random LightGBM settings with 5-fold cross-validation and keeps the best one. "
             "More trials take longer but may find a better model.")
        n_trials = st.slider("Random search trials (5-fold StratifiedKFold)", 5, 25, 10, 5, key="tune_trials",
                             help="Each trial trains 5 models, so 25 trials can take a few minutes.")
        if st.button("Run LightGBM random search", key="btn_tune_lgbm", type="primary",
                     help="Saves best_params.json and oof_lgbm_tuned.npy in demo/models/."):
            prog = st.progress(0.0, text="Running 5-fold cross-validation trials...")
            try:
                res_tune = be.tune_lgbm(n_trials=n_trials,
                                        progress_cb=lambda f: prog.progress(f, text=f"Progress: {f:.0%}"))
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
if fa.button("Reload files", key="reload",
             help="Clears the cache and reloads the model and data files from disk."):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()
fb.caption("Press Reload files after copying new files into outputs/ or demo/models/.")