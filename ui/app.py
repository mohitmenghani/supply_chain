"""
SupplyMind — Main Dashboard v2
Premium dark UI with glassmorphism cards, animated gradients,
micro-interactions, and a completely restructured layout.
"""
import sys, os, time, json, math, random
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime

st.set_page_config(
    page_title="SupplyMind AI",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── PREMIUM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-base:     #070b12;
  --bg-card:     #0d1421;
  --bg-card2:    #111827;
  --border:      #1a2744;
  --border-glow: #1e3a6e;
  --text-primary:#e6edf3;
  --text-muted:  #8b949e;
  --text-faint:  #3d4f6b;
  --amd-red:     #ED1C24;
  --amd-orange:  #FF6B35;
  --green:       #3fb950;
  --blue:        #58a6ff;
  --yellow:      #e3b341;
  --red:         #f85149;
  --orange:      #ff8c00;
  --purple:      #bc8cff;
}

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--bg-base); color: var(--text-primary); }
.block-container { padding: 0 1.5rem 2rem; max-width: 1600px; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: #1e2d4a; border-radius: 3px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #080d18 0%, #0a1020 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown p { color: var(--text-muted); font-size:.8rem; }

/* ── Header banner ── */
.sm-banner {
  background: linear-gradient(135deg, #0d1829 0%, #0f2040 50%, #0d1829 100%);
  border: 1px solid var(--border-glow);
  border-radius: 16px;
  padding: 1.2rem 1.8rem;
  margin: 1rem 0 1.2rem;
  display: flex; align-items: center; gap: 1.2rem;
  position: relative; overflow: hidden;
}
.sm-banner::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent, #3a6ecc, transparent);
}
.sm-banner-title { font-size: 1.5rem; font-weight: 800; color: var(--text-primary); }
.sm-banner-sub   { font-size: .75rem; color: var(--text-muted); font-family: 'JetBrains Mono'; margin-top: 2px; }
.amd-chip {
  display: inline-flex; align-items: center; gap: 5px;
  background: linear-gradient(135deg, #2d0505, #4d0a0a);
  border: 1px solid var(--amd-red); border-radius: 20px;
  padding: 4px 14px; font-size: .72rem; font-weight: 700;
  color: var(--amd-red); letter-spacing: .08em; font-family: 'JetBrains Mono';
}
.heal-chip {
  display: inline-flex; align-items: center; gap: 5px;
  background: linear-gradient(135deg, #0d2818, #0a3d1f);
  border: 1px solid var(--green); border-radius: 20px;
  padding: 4px 14px; font-size: .72rem; font-weight: 700;
  color: var(--green); font-family: 'JetBrains Mono';
}

/* ── KPI cards ── */
.kpi-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 1rem; }
.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: .9rem 1rem;
  position: relative; overflow: hidden;
  transition: border-color .2s, transform .15s;
}
.kpi-card:hover { border-color: var(--border-glow); transform: translateY(-1px); }
.kpi-card::after {
  content: ''; position: absolute;
  bottom: 0; left: 0; right: 0; height: 2px;
  background: var(--accent-color, var(--blue));
  opacity: .5;
}
.kpi-label { font-size: .65rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: .1em; font-weight: 500; margin-bottom: 4px; }
.kpi-value { font-size: 1.55rem; font-weight: 700; font-family: 'JetBrains Mono'; line-height: 1; }
.kpi-delta { font-size: .68rem; margin-top: 4px; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--bg-card); border-radius: 10px;
  padding: 3px; gap: 1px; border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
  color: var(--text-muted); border-radius: 8px;
  font-size: .8rem; font-weight: 500;
  padding: .45rem .9rem;
  transition: all .15s;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, #0f2040, #1a3560) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-glow) !important;
}

/* ── Chart containers ── */
.chart-box {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 12px; padding: 1rem; margin-bottom: .8rem;
}
.chart-title { font-size: .78rem; font-weight: 600; color: var(--text-muted); margin-bottom: .6rem; text-transform: uppercase; letter-spacing: .06em; }

/* ── Analysis box ── */
.ai-box {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-left: 3px solid var(--blue);
  border-radius: 0 10px 10px 0;
  padding: .8rem 1rem; margin-top: .6rem;
}
.ai-label { font-size: .68rem; color: var(--blue); font-weight: 600; text-transform: uppercase; letter-spacing: .08em; margin-bottom: 5px; }
.ai-text  { font-size: .8rem; color: #c9d1d9; line-height: 1.7; }

/* ── Disruption cards ── */
.dis-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px; padding: .8rem 1rem; margin-bottom: .5rem;
  transition: border-color .2s;
}
.dis-card:hover { border-color: var(--border-glow); }

/* ── Action cards ── */
.act-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px; padding: .85rem 1rem; margin-bottom: .55rem;
  border-left: 3px solid var(--accent, var(--blue));
}

/* ── Status dots ── */
.dot-green  { display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);margin-right:5px;animation:pulse 2s infinite; }
.dot-red    { display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--red);margin-right:5px; }
.dot-yellow { display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--yellow);margin-right:5px; }
.dot-gray   { display:inline-block;width:7px;height:7px;border-radius:50%;background:#484f58;margin-right:5px; }
@keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:.4;} }

/* ── GPU sidebar panel ── */
.gpu-panel {
  background: linear-gradient(135deg, #150305, #200508);
  border: 1px solid #ED1C2444; border-radius: 12px;
  padding: .9rem 1rem; margin-bottom: .8rem;
}
.gpu-panel-title { font-size: .68rem; color: var(--amd-red); font-weight: 700; text-transform: uppercase; letter-spacing: .12em; margin-bottom: 8px; }
.gpu-stat { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.gpu-item-label { font-size: .65rem; color: #484f58; }
.gpu-item-val   { font-size: 1.1rem; font-weight: 600; color: var(--amd-orange); font-family: 'JetBrains Mono'; }
.bench-row {
  background: #0d1421; border: 1px solid #1a2033; border-radius: 8px;
  padding: .55rem .8rem; margin-top: .5rem; display: flex; justify-content: space-between; align-items: center;
}

/* ── Agent status ── */
.agent-item {
  display: flex; align-items: center; gap: 7px;
  padding: .3rem 0; border-bottom: 1px solid #0f1929;
}
.agent-name  { font-size: .78rem; color: var(--text-muted); flex:1; }
.agent-tok   { font-size: .7rem; color: #3d4f6b; font-family:'JetBrains Mono'; }

/* ── Token counter ── */
.tok-box {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px; padding: .7rem .9rem; margin-top: .6rem;
}

/* ── Bus messages ── */
.bus-msg {
  background: var(--bg-base); border: 1px solid var(--border);
  border-radius: 6px; padding: .35rem .7rem; margin-bottom: .25rem;
  font-size: .7rem; font-family: 'JetBrains Mono'; color: var(--text-muted);
}

/* ── Buttons ── */
.stButton > button {
  background: linear-gradient(135deg, #1a4a2e, #236b3d);
  color: white; border: 1px solid #3fb95055; border-radius: 8px;
  font-weight: 600; font-size: .82rem; padding: .45rem 1rem;
  transition: all .2s;
}
.stButton > button:hover {
  background: linear-gradient(135deg, #236b3d, #2d8a4e);
  border-color: #3fb950; transform: translateY(-1px);
  box-shadow: 0 4px 16px rgba(63,185,80,.25);
}

/* ── Selectbox / slider ── */
.stSelectbox > div > div { background: var(--bg-card); border-color: var(--border); }
.stSlider > div > div { background: var(--border); }

/* ── Dataframe ── */
.stDataFrame { background: var(--bg-card); border-radius: 8px; }

/* ── Progress bars ── */
.stProgress > div > div { border-radius: 4px; }

/* ── Inventory heatmap tooltip ── */
.heat-label {
  font-size: .7rem; color: var(--text-muted); text-align:center;
  margin-top: 4px;
}

/* ── Footer ── */
.sm-footer {
  text-align: center; margin-top: 2.5rem; padding: 1.2rem;
  border-top: 1px solid var(--border);
  font-size: .7rem; color: var(--text-faint);
}
</style>
""", unsafe_allow_html=True)


# ─── SESSION STATE ────────────────────────────────────────────────────────────
def init_state():
    for k, v in {
        "pipeline_results": None,
        "sales_df": None, "inv_df": None,
        "data_loaded": False, "rag_ready": False,
        "chat_history": [], "gpu_history": [],
        "run_count": 0,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v
init_state()


# ─── DATA ─────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    data_dir = os.path.join(os.path.dirname(__file__), "../data")
    sp = os.path.join(data_dir, "m5_sales_sample.csv")
    ip = os.path.join(data_dir, "inventory.csv")
    if not os.path.exists(sp):
        from data.generate_data import (generate_sales_data, generate_inventory_data,
            generate_supplier_graph, generate_disruption_events)
        generate_sales_data(); generate_inventory_data()
        generate_supplier_graph(); generate_disruption_events()
    return (pd.read_csv(sp, parse_dates=["date"]),
            pd.read_csv(ip))

@st.cache_data(ttl=600)
def load_events():
    p = os.path.join(os.path.dirname(__file__), "../data/disruption_events.jsonl")
    evts = []
    if os.path.exists(p):
        for line in open(p):
            try: evts.append(json.loads(line.strip()))
            except: pass
    return evts

def get_gpu():
    try:
        from amd.gpu_monitor import monitor
        return monitor.get_stats(), monitor.get_inference_benchmark()
    except:
        return None, {"gpu_ms":320,"cpu_ms":2800,"speedup":8.75}


# ─── PLOTLY THEME ─────────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(7,11,18,1)",
    font=dict(family="Inter", color="#8b949e", size=11),
    margin=dict(l=8, r=8, t=36, b=8),
    xaxis=dict(gridcolor="#1a2744", zeroline=False, tickfont=dict(size=10)),
    yaxis=dict(gridcolor="#1a2744", zeroline=False, tickfont=dict(size=10)),
    legend=dict(orientation="h", y=1.08, font=dict(size=10)),
    hoverlabel=dict(bgcolor="#0d1421", bordercolor="#1a2744",
                    font=dict(family="JetBrains Mono", size=11)),
)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        stats, bench = get_gpu()
        g = stats.gpus[0] if (stats and stats.gpus) else None

        # GPU Panel
        if g:
            util = g.utilization_pct
            st.markdown(f"""
            <div class="gpu-panel">
              <div class="gpu-panel-title">🔴 AMD GPU · ROCm {g.rocm_version}</div>
              <div style="font-size:.72rem;color:#FF6B35;margin-bottom:8px;font-weight:500">{g.name[:36]}</div>
              <div class="gpu-stat">
                <div><div class="gpu-item-label">GPU Util</div><div class="gpu-item-val">{g.utilization_pct:.0f}%</div></div>
                <div><div class="gpu-item-label">VRAM</div><div class="gpu-item-val">{g.vram_pct:.0f}%</div></div>
                <div><div class="gpu-item-label">Temp</div><div class="gpu-item-val">{g.temperature_c:.0f}°C</div></div>
                <div><div class="gpu-item-label">Power</div><div class="gpu-item-val">{g.power_watts:.0f}W</div></div>
              </div>
              <div class="bench-row">
                <div>
                  <div style="font-size:.65rem;color:#484f58">Inference</div>
                  <div style="font-size:.9rem;font-weight:600;color:var(--green);font-family:'JetBrains Mono'">{bench['speedup']:.1f}× CPU</div>
                </div>
                <div style="text-align:right">
                  <div style="font-size:.65rem;color:#484f58">AMD</div>
                  <div style="font-size:.9rem;font-family:'JetBrains Mono';color:#ED1C24">{bench['gpu_ms']:.0f}ms</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.session_state.gpu_history.append(util)
            st.session_state.gpu_history = st.session_state.gpu_history[-30:]
            if len(st.session_state.gpu_history) > 2:
                spark_y = st.session_state.gpu_history
                spark_x = list(range(len(spark_y)))
                fig_s = go.Figure(go.Scatter(
                    x=spark_x, y=spark_y, mode="lines",
                    line=dict(color="#ED1C24", width=1.5),
                    fill="tozeroy", fillcolor="rgba(237,28,36,.12)"))
                fig_s.update_layout(height=45, margin=dict(l=0,r=0,t=0,b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(visible=False), yaxis=dict(visible=False,range=[0,100]))
                st.plotly_chart(fig_s, use_container_width=True, config={"displayModeBar":False})
        else:
            st.info("GPU monitor unavailable")

        st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

        # Agent status
        res = st.session_state.pipeline_results
        agents = [("Orchestrator","orchestrator"),("Demand Forecast","demand"),
                  ("Disruption","disruption"),("Inventory Opt.","inventory"),
                  ("Recommender","actions")]
        st.markdown('<div style="font-size:.65rem;color:#3d4f6b;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px">Agent Status</div>', unsafe_allow_html=True)
        for name, key in agents:
            active = res is not None and key in res
            dot    = '<span class="dot-green"></span>' if active else '<span class="dot-gray"></span>'
            tok    = res.get(key,{}).get("tokens",0) if (res and key in res) else 0
            tok_str= f"{tok} tok" if tok else "idle"
            st.markdown(f"""
            <div class="agent-item">
              {dot}<span class="agent-name">{name}</span>
              <span class="agent-tok">{tok_str}</span>
            </div>""", unsafe_allow_html=True)

        if res:
            total_tok = res.get("total_tokens", 0)
            latency   = res.get("pipeline_latency_ms", 0)
            st.markdown(f"""
            <div class="tok-box">
              <div style="font-size:.65rem;color:#3d4f6b;text-transform:uppercase;letter-spacing:.1em">Total</div>
              <div style="font-family:'JetBrains Mono';font-size:1rem;color:var(--blue);font-weight:600">{total_tok:,} tokens</div>
              <div style="font-family:'JetBrains Mono';font-size:.8rem;color:var(--green);margin-top:2px">⚡ {latency:.0f}ms pipeline</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

        # Controls
        st.markdown('<div style="font-size:.65rem;color:#3d4f6b;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px">Focus</div>', unsafe_allow_html=True)
        skus    = ["SKU-ELEC-001","SKU-ELEC-002","SKU-ELEC-003","SKU-MECH-001",
                   "SKU-MECH-002","SKU-CHEM-001","SKU-CHEM-002","SKU-PACK-001","SKU-PACK-002","SKU-FOOD-001"]
        regions = ["North","South","East","West","Central"]
        sel_sku = st.selectbox("SKU", skus, index=2)
        sel_reg = st.selectbox("Region", regions, index=2)
        return sel_sku, sel_reg


# ─── HEADER ───────────────────────────────────────────────────────────────────
def render_header():
    run_count = st.session_state.run_count
    st.markdown(f"""
    <div class="sm-banner">
      <div style="font-size:2rem;filter:drop-shadow(0 0 8px #1e3a6e)">🔗</div>
      <div style="flex:1">
        <div class="sm-banner-title">SupplyMind</div>
        <div class="sm-banner-sub">Intelligent Supply Chain · Multi-Agent AI · AMD ROCm</div>
      </div>
      <span class="heal-chip">⚙️ Self-Healing ON</span>
      <span class="amd-chip" style="margin-left:8px">🔴 AMD GPU</span>
      {f'<span style="font-size:.7rem;color:#3d4f6b;margin-left:12px">Run #{run_count}</span>' if run_count else ''}
    </div>
    """, unsafe_allow_html=True)


# ─── KPI ROW ─────────────────────────────────────────────────────────────────
def render_kpis(res, inv_df):
    r  = res or {}
    d  = r.get("demand",{})
    di = r.get("disruption",{})
    iv = r.get("inventory",{})
    ac = r.get("actions",{})
    pct   = d.get("pct_change",0)
    crit  = di.get("critical_count",0)
    icrit = iv.get("critical_count",0)
    sigs  = iv.get("reorder_signals",0)
    exp   = di.get("total_financial_exposure",0)
    n_act = len(ac.get("recommendations",[]))

    kpis = [
        ("Demand Δ",    f"{pct:+.1f}%",    "#f85149" if pct>20 else "#3fb950" if pct<0 else "#e3b341", "#f85149" if pct>20 else "#3fb950","spike detected" if pct>20 else "vs 30-day avg"),
        ("Disruptions", str(crit),          "#f85149" if crit>0 else "#3fb950","#f85149","critical active"),
        ("Crit. Inv.",  str(icrit),         "#ff8c00" if icrit>5 else "#e3b341","#ff8c00","SKU-regions"),
        ("Reorders",    str(sigs),          "#f85149" if sigs>10 else "#e3b341","#f85149","signals now"),
        ("Exposure",    f"${exp/1e6:.1f}M", "#e3b341","#e3b341","at financial risk"),
        ("Actions",     str(n_act),         "#3fb950","#3fb950","recommendations"),
    ]
    cols = st.columns(6)
    for col,(lbl,val,color,accent,sub) in zip(cols,kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="--accent-color:{accent}">
              <div class="kpi-label">{lbl}</div>
              <div class="kpi-value" style="color:{color}">{val}</div>
              <div class="kpi-delta" style="color:#484f58">{sub}</div>
            </div>""", unsafe_allow_html=True)


# ─── TAB 1: DEMAND ────────────────────────────────────────────────────────────
def render_demand(res, sales_df, sku, region):
    d = (res or {}).get("demand",{})
    st.markdown(f'<div class="chart-title">📈 Demand Forecast — {sku} / {region}</div>', unsafe_allow_html=True)

    if sales_df is None:
        st.info("Load data first."); return

    df = sales_df[(sales_df["sku"]==sku)&(sales_df["region"]==region)].sort_values("date")
    hist = df.tail(90)
    fdf  = d.get("forecast_df")

    col_chart, col_side = st.columns([3,1])
    with col_chart:
        fig = go.Figure()
        # History fill
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["demand"], name="History",
            mode="lines", line=dict(color="#58a6ff", width=2),
            fill="tozeroy", fillcolor="rgba(88,166,255,.06)",
        ))
        if fdf is not None and not fdf.empty:
            fig.add_trace(go.Scatter(x=fdf["date"],y=fdf["upper"],mode="lines",
                line=dict(width=0),showlegend=False))
            fig.add_trace(go.Scatter(x=fdf["date"],y=fdf["lower"],mode="lines",
                fill="tonexty",fillcolor="rgba(63,185,80,.08)",
                line=dict(width=0),name="95% Band"))
            fig.add_trace(go.Scatter(
                x=fdf["date"],y=fdf["forecast"],name="LSTM Forecast",
                mode="lines",line=dict(color="#3fb950",width=2.5,dash="dot"),
            ))
        fig.update_layout(**CHART_LAYOUT, height=280,
            title=dict(text="90-day history + 30-day LSTM+Prophet ensemble forecast",
                       font=dict(size=11,color="#3d4f6b")))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

    with col_side:
        # Regional heatmap
        ragg = (sales_df[sales_df["sku"]==sku]
                .groupby("region")["demand"].mean().reset_index()
                .sort_values("demand",ascending=True))
        fig2 = go.Figure(go.Bar(
            x=ragg["demand"], y=ragg["region"], orientation="h",
            marker=dict(color=ragg["demand"],
                        colorscale=[[0,"#0d1a30"],[1,"#58a6ff"]]),
            text=[f"{v:.0f}" for v in ragg["demand"]],
            textposition="outside", textfont=dict(size=9,color="#8b949e"),
        ))
        fig2.update_layout(**CHART_LAYOUT, height=180,
            title=dict(text="Avg demand by region",font=dict(size=10,color="#3d4f6b")),
            xaxis=dict(gridcolor="#1a2744"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            margin=dict(l=4,r=40,t=30,b=4))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})

        pct = d.get("pct_change",0)
        clr = "#f85149" if pct>20 else "#3fb950" if pct<0 else "#e3b341"
        st.markdown(f"""
        <div class="kpi-card" style="--accent-color:{clr};margin-top:4px">
          <div class="kpi-label">Forecast Δ</div>
          <div class="kpi-value" style="color:{clr};font-size:1.4rem">{pct:+.1f}%</div>
          <div class="kpi-delta" style="color:#484f58">{'⚠️ Spike → bus alert sent' if pct>20 else '✅ Normal range'}</div>
        </div>""", unsafe_allow_html=True)

    # LLM analysis
    if d.get("analysis"):
        st.markdown(f"""
        <div class="ai-box">
          <div class="ai-label">🤖 Demand Forecast Agent · Llama 3.1 8B · {d.get('tokens',0)} tokens · {d.get('latency_ms',0):.0f}ms</div>
          <div class="ai-text">{d["analysis"]}</div>
        </div>""", unsafe_allow_html=True)

    # All-SKU comparison
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    agg = sales_df.groupby(["sku","category"])["demand"].mean().reset_index()
    fig3 = px.bar(agg.sort_values("demand",ascending=False),
                  x="sku",y="demand",color="category",
                  color_discrete_sequence=["#58a6ff","#3fb950","#e3b341","#f85149","#bc8cff"],
                  height=220)
    fig3.update_layout(**CHART_LAYOUT,
        title=dict(text="All SKUs — Average Daily Demand by Category",font=dict(size=11,color="#3d4f6b")),
        xaxis=dict(gridcolor="#1a2744",tickangle=-20),
        margin=dict(l=8,r=8,t=36,b=8))
    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar":False})


# ─── TAB 2: DISRUPTIONS ───────────────────────────────────────────────────────
def render_disruptions(res, events):
    di = (res or {}).get("disruption",{})
    scored = di.get("events", events or [])
    st.markdown('<div class="chart-title">⚠️ Disruption Intelligence — RAG-Powered</div>', unsafe_allow_html=True)

    if not scored:
        st.info("No events. Run the pipeline."); return

    col_evts, col_viz = st.columns([1,1])
    sev_map = {"critical":"#f85149","high":"#ff8c00","medium":"#e3b341","low":"#3fb950"}

    with col_evts:
        for ev in scored:
            sev   = ev.get("severity","low")
            color = sev_map.get(sev,"#8b949e")
            risk  = ev.get("risk_score",0.25)
            imp_m = ev.get("financial_impact_usd",0)/1e6
            etype = ev.get("type","").replace("_"," ").title()
            st.markdown(f"""
            <div class="dis-card" style="border-left:3px solid {color}">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                <span style="font-size:.72rem;font-weight:700;color:{color}">{sev.upper()} · {etype}</span>
                <span style="font-size:.7rem;color:{color};font-family:'JetBrains Mono'">Risk {risk:.0%}</span>
              </div>
              <div style="font-size:.82rem;font-weight:600;color:#e6edf3;margin-bottom:4px">{ev.get('title','')}</div>
              <div style="font-size:.72rem;color:#484f58">
                Delay: {ev.get('estimated_delay_days',0)}d ·
                Impact: <span style="color:{color}">${imp_m:.1f}M</span> ·
                SKUs: {', '.join(ev.get('affected_skus',[])[:3])}
              </div>
            </div>""", unsafe_allow_html=True)

    with col_viz:
        df_ev = pd.DataFrame([{
            "label": e.get("title","")[:28],
            "risk":  e.get("risk_score",0.25),
            "delay": e.get("estimated_delay_days",0),
            "impact":e.get("financial_impact_usd",0)/1e6,
            "sev":   e.get("severity","low"),
        } for e in scored])
        df_ev["color"] = df_ev["sev"].map(sev_map).fillna("#8b949e")

        fig = go.Figure()
        for _, row in df_ev.iterrows():
            fig.add_trace(go.Scatter(
                x=[row["delay"]], y=[row["risk"]], mode="markers+text",
                marker=dict(size=max(row["impact"]*14,10), color=row["color"],
                            opacity=.85, line=dict(width=1.5,color=row["color"])),
                text=[row["label"]], textposition="top center",
                textfont=dict(size=8,color="#8b949e"),
                showlegend=False,
            ))
        fig.update_layout(**CHART_LAYOUT, height=280,
            title=dict(text="Risk matrix — bubble = financial impact $M",font=dict(size=11,color="#3d4f6b")),
            xaxis=dict(title="Delay (days)",gridcolor="#1a2744"),
            yaxis=dict(title="Risk Score",gridcolor="#1a2744",range=[0,1.1]))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

    if di.get("analysis"):
        st.markdown(f"""
        <div class="ai-box">
          <div class="ai-label">🤖 Disruption Detector Agent · Llama 3.1 8B + ChromaDB RAG · {di.get('tokens',0)} tokens</div>
          <div class="ai-text">{di["analysis"]}</div>
        </div>""", unsafe_allow_html=True)


# ─── TAB 3: INVENTORY ─────────────────────────────────────────────────────────
def render_inventory(res, inv_df):
    iv   = (res or {}).get("inventory",{})
    preds= iv.get("predictions")
    df   = preds if preds is not None else inv_df
    st.markdown('<div class="chart-title">📦 Inventory Optimization — XGBoost + EOQ</div>', unsafe_allow_html=True)

    if df is None:
        st.info("Run the pipeline."); return

    stat_counts = df["status"].value_counts() if "status" in df.columns else {}
    c1,c2,c3,c4 = st.columns(4)
    for col,(s,color) in zip([c1,c2,c3,c4],[
        ("critical","#f85149"),("low","#ff8c00"),("optimal","#3fb950"),("overstock","#58a6ff")]):
        with col:
            cnt = stat_counts.get(s,0)
            st.markdown(f"""
            <div class="kpi-card" style="--accent-color:{color}">
              <div class="kpi-label">{s.title()} Stock</div>
              <div class="kpi-value" style="color:{color}">{cnt}</div>
              <div class="kpi-delta" style="color:#484f58">SKU-region combos</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    col_heat, col_gauge = st.columns([3,2])

    with col_heat:
        if "current_stock" in df.columns and "reorder_point" in df.columns:
            df2 = df.copy()
            df2["ratio"] = df2["current_stock"]/df2["reorder_point"].clip(lower=1)
            pivot = df2.pivot_table(values="ratio",index="sku",columns="region",aggfunc="mean")
            fig = px.imshow(pivot,
                color_continuous_scale=[[0,"#f85149"],[.5,"#e3b341"],[1,"#3fb950"],[2,"#0d4f1c"]],
                zmin=0,zmax=2,aspect="auto",height=300)
            fig.update_layout(**CHART_LAYOUT,
                title=dict(text="Stock ratio heatmap (current ÷ reorder point)",font=dict(size=11,color="#3d4f6b")),
                coloraxis_colorbar=dict(len=.8,title="Ratio",tickfont=dict(size=9)),
                margin=dict(l=8,r=8,t=36,b=8))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

    with col_gauge:
        sigs  = iv.get("reorder_signals",0)
        total = max(len(df),1)
        fig2  = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=sigs,
            delta={"reference":total*0.2,"valueformat":".0f",
                   "increasing":{"color":"#f85149"},"decreasing":{"color":"#3fb950"}},
            title={"text":"Reorder Signals","font":{"size":12,"color":"#8b949e"}},
            number={"font":{"size":36,"color":"#f85149","family":"JetBrains Mono"}},
            gauge={
                "axis":{"range":[0,total],"tickcolor":"#3d4f6b","tickwidth":1},
                "bar":{"color":"#f85149","thickness":.25},
                "bgcolor":"#0d1421","bordercolor":"#1a2744","borderwidth":1,
                "steps":[
                    {"range":[0,total*.15],"color":"#0d2818"},
                    {"range":[total*.15,total*.35],"color":"#2d1800"},
                    {"range":[total*.35,total],"color":"#2d0a00"},
                ],
                "threshold":{"line":{"color":"#e3b341","width":3},"thickness":.75,"value":total*.2},
            }
        ))
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(7,11,18,1)",height=220,
            margin=dict(l=20,r=20,t=30,b=10))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})

        # Critical table
        if "status" in df.columns:
            crit = df[df["status"]=="critical"].sort_values("current_stock").head(5)
            if not crit.empty:
                cols_show = [c for c in ["sku","region","current_stock","reorder_point","lead_time_days"] if c in crit.columns]
                st.dataframe(crit[cols_show], use_container_width=True, hide_index=True, height=140)

    if iv.get("analysis"):
        st.markdown(f"""
        <div class="ai-box">
          <div class="ai-label">🤖 Inventory Optimizer · XGBoost + EOQ · Deepseek-R1 8B · {iv.get('tokens',0)} tokens</div>
          <div class="ai-text">{iv["analysis"]}</div>
        </div>""", unsafe_allow_html=True)


# ─── TAB 4: ACTIONS ───────────────────────────────────────────────────────────
def render_actions(res):
    ac  = (res or {}).get("actions",{})
    recs= ac.get("recommendations",[])
    st.markdown('<div class="chart-title">⚡ Recommended Actions — Graph AI + Qwen2.5</div>', unsafe_allow_html=True)

    if ac.get("synthesis"):
        st.markdown(f"""
        <div class="ai-box" style="border-left-color:var(--purple);margin-bottom:1rem">
          <div class="ai-label" style="color:var(--purple)">🤖 Orchestrator Executive Summary · {ac.get('tokens',0)} tokens · {ac.get('latency_ms',0):.0f}ms</div>
          <div class="ai-text">{ac["synthesis"]}</div>
        </div>""", unsafe_allow_html=True)

    if not recs:
        st.info("Run the pipeline to generate recommendations."); return

    priority_colors = {"🔴 Critical":"#f85149","🟡 High":"#ff8c00","🟢 Medium":"#3fb950"}
    for rec in recs:
        sku_label = rec.get("sku","")
        st.markdown(f'<div style="font-size:.8rem;font-weight:600;color:#8b949e;margin:.6rem 0 .3rem">SKU: {sku_label}</div>', unsafe_allow_html=True)
        for action in rec.get("actions",[]):
            pri   = action.get("priority","🟢 Medium")
            color = next((v for k,v in priority_colors.items() if k in pri),"#3fb950")
            st.markdown(f"""
            <div class="act-card" style="--accent:{color}">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <span style="font-weight:700;font-size:.85rem;color:#e6edf3">{pri} — {action.get('title','')}</span>
                <span style="font-size:.7rem;color:#484f58;font-family:'JetBrains Mono'">{action.get('timeline','')}</span>
              </div>
              <div style="font-size:.77rem;color:#c9d1d9;margin-top:5px">{action.get('rationale','')}</div>
              <div style="display:flex;gap:14px;margin-top:7px;flex-wrap:wrap">
                <span style="font-size:.7rem;color:#ff8c00">💰 {action.get('cost_impact','')}</span>
                <span style="font-size:.7rem;color:#3fb950">📊 {action.get('service_impact','')}</span>
                <span style="font-size:.7rem;color:#484f58">👤 {action.get('owner','')}</span>
              </div>
            </div>""", unsafe_allow_html=True)

        alts = rec.get("alternate_suppliers",[])
        if alts:
            alt_df = pd.DataFrame(alts)[["name","country","reliability","lead_time_days","cost_index","risk_score"]].head(3)
            alt_df.columns = ["Supplier","Country","Reliability","Lead Time (d)","Cost Index","Risk"]
            st.dataframe(alt_df, use_container_width=True, hide_index=True, height=110)

    res2 = ac.get("resilience",{})
    if res2:
        st.markdown("---")
        st.markdown('<div class="chart-title">🕸️ Supply Network Resilience</div>', unsafe_allow_html=True)
        rc1,rc2,rc3,rc4 = st.columns(4)
        for col,(lbl,val,color) in zip([rc1,rc2,rc3,rc4],[
            ("Total Suppliers",   res2.get("total_suppliers",0),  "#58a6ff"),
            ("Single-Source SKUs",res2.get("single_source_skus",0),"#f85149"),
            ("Avg Reliability",   f"{res2.get('avg_reliability',0):.1%}","#3fb950"),
            ("Top Country Conc.", f"{res2.get('top_country_pct',0):.0f}%","#e3b341"),
        ]):
            with col:
                st.markdown(f"""
                <div class="kpi-card" style="--accent-color:{color}">
                  <div class="kpi-label">{lbl}</div>
                  <div class="kpi-value" style="color:{color};font-size:1.3rem">{val}</div>
                </div>""", unsafe_allow_html=True)


# ─── TAB 5: CHAT ──────────────────────────────────────────────────────────────
def render_chat(res):
    st.markdown('<div class="chart-title">💬 Agent Chat — Ask Anything</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:.78rem;color:#484f58;margin-bottom:.8rem">Questions are routed to the most relevant specialist agent. Answers use live pipeline context.</div>', unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"]=="user" else "🤖"):
            st.markdown(msg["content"])

    if not st.session_state.chat_history:
        st.markdown("**Suggested:**")
        qs = ["What's the biggest risk right now?","Which SKUs need reordering?",
              "Best alternate suppliers for SKU-ELEC-001?","How does the Shanghai closure affect us?"]
        cols = st.columns(2)
        for i,(col,q) in enumerate(zip(cols*2, qs)):
            with col:
                if st.button(q, key=f"sq_{i}", use_container_width=True):
                    st.session_state.chat_history.append({"role":"user","content":q})
                    _do_answer(q, res)
                    st.rerun()

    if prompt := st.chat_input("Ask the SupplyMind AI..."):
        st.session_state.chat_history.append({"role":"user","content":prompt})
        _do_answer(prompt, res)
        st.rerun()

def _do_answer(q, res):
    try:
        from agents.orchestrator import orchestrator
        ans = orchestrator.answer_question(q, res or {})
    except Exception as e:
        ans = f"Pipeline not run yet or error: {e}. Please run the full pipeline first."
    st.session_state.chat_history.append({"role":"assistant","content":ans})


# ─── TAB 6: MESSAGE BUS ───────────────────────────────────────────────────────
def render_bus(res):
    st.markdown('<div class="chart-title">📡 Agent Message Bus — Inter-Agent Communication</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:.78rem;color:#484f58;margin-bottom:.8rem">Real-time log of every message passed between agents. Priority 3 = critical alert.</div>', unsafe_allow_html=True)

    msgs = (res or {}).get("message_log",[])
    if not msgs:
        st.info("No messages. Run the pipeline to see agent communication.")
        return

    pcol = {3:"#f85149",2:"#ff8c00",1:"#58a6ff"}
    tico = {"alert":"🚨","result":"✅","request":"📤"}
    for msg in reversed(msgs):
        color = pcol.get(msg.get("priority",1),"#58a6ff")
        icon  = tico.get(msg.get("type",""),"📨")
        ts    = datetime.fromtimestamp(msg.get("timestamp",0)).strftime("%H:%M:%S")
        pri_lbl = {3:"CRITICAL",2:"HIGH",1:"NORMAL"}.get(msg.get("priority",1),"")
        st.markdown(f"""
        <div class="bus-msg" style="border-left:3px solid {color};padding-left:10px">
          <span style="color:{color};font-weight:600">{icon} {msg.get('sender','')}</span>
          <span style="color:#3d4f6b"> → </span>
          <span style="color:#8b949e">{msg.get('recipient','')}</span>
          <span style="float:right;color:#1e2d3d">{ts}</span><br>
          <span style="font-size:.65rem;color:{color}">{pri_lbl}</span>
          <span style="font-size:.65rem;color:#3d4f6b"> · {msg.get('type','').upper()} · {msg.get('summary','')[:100]}</span>
        </div>""", unsafe_allow_html=True)


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    render_header()
    sel_sku, sel_reg = render_sidebar()

    if not st.session_state.data_loaded:
        with st.spinner("Loading supply chain data..."):
            try:
                s, i = load_data()
                st.session_state.sales_df = s
                st.session_state.inv_df   = i
                st.session_state.data_loaded = True
            except Exception as e:
                st.error(f"Data load failed: {e}"); return

    if not st.session_state.rag_ready:
        try:
            from rag.pipeline import rag_pipeline
            rag_pipeline.ingest_documents()
            st.session_state.rag_ready = True
        except Exception:
            st.session_state.rag_ready = True

    sales_df = st.session_state.sales_df
    inv_df   = st.session_state.inv_df
    events   = load_events()

    render_kpis(st.session_state.pipeline_results, inv_df)

    # Run button row
    col_run, col_info = st.columns([1,4])
    with col_run:
        run_clicked = st.button("🚀 Run Full Pipeline", use_container_width=True)
    with col_info:
        if st.session_state.pipeline_results:
            r   = st.session_state.pipeline_results
            lat = r.get("pipeline_latency_ms",0)
            tok = r.get("total_tokens",0)
            st.markdown(f'<div style="padding:8px 0;font-size:.77rem;color:#3d4f6b">Last run: <span style="color:#8b949e">{lat:.0f}ms</span> · <span style="color:#8b949e">{tok:,} tokens</span> · 5 agents · AMD GPU · {datetime.now().strftime("%H:%M:%S")}</div>', unsafe_allow_html=True)

    if run_clicked:
        prog = st.progress(0,"Starting pipeline...")
        try:
            from agents.orchestrator import orchestrator
            steps = [
                (15,"📈 Demand Forecast Agent (LSTM)..."),
                (35,"⚠️ Disruption Detector (RAG + Llama 3.1)..."),
                (58,"📦 Inventory Optimizer (XGBoost + EOQ)..."),
                (78,"⚡ Action Recommender (Graph AI + Qwen2.5)..."),
                (92,"🧠 Orchestrator synthesizing..."),
            ]
            for pct, msg in steps:
                prog.progress(pct, msg); time.sleep(0.18)
            results = orchestrator.run_full_pipeline(
                sales_df, inv_df,
                sku=sel_sku, region=sel_reg,
                query=f"disruptions affecting {sel_sku}",
            )
            st.session_state.pipeline_results = results
            st.session_state.run_count += 1
            prog.progress(100,"✅ Pipeline complete!"); time.sleep(0.4)
            prog.empty(); st.rerun()
        except Exception as e:
            prog.empty(); st.error(f"Pipeline error: {e}")

    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    tabs = st.tabs(["📈 Demand","⚠️ Disruptions","📦 Inventory","⚡ Actions","💬 Agent Chat","📡 Message Bus"])
    res = st.session_state.pipeline_results
    with tabs[0]: render_demand(res, sales_df, sel_sku, sel_reg)
    with tabs[1]: render_disruptions(res, events)
    with tabs[2]: render_inventory(res, inv_df)
    with tabs[3]: render_actions(res)
    with tabs[4]: render_chat(res)
    with tabs[5]: render_bus(res)

    st.markdown("""
    <div class="sm-footer">
      SupplyMind · AMD Hackathon ·
      Llama 3.1 · Deepseek-R1 · Qwen2.5 · LSTM · XGBoost · Prophet · NetworkX · ChromaDB · ROCm
    </div>""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
