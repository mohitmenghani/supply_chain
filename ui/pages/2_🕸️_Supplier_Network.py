"""
SupplyMind — Supplier Network Graph Page
Interactive supply network visualization with risk overlays.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import networkx as nx

st.set_page_config(
    page_title="SupplyMind — Supplier Network",
    page_icon="🕸️",
    layout="wide",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400&display=swap');
  html,body,[class*="css"]{font-family:'Inter',sans-serif;}
  .stApp{background:#0d1117;color:#e6edf3;}
  .block-container{padding:1.5rem 2rem;max-width:1400px;}
  .info-card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:.9rem 1.1rem;margin-bottom:.6rem;}
  .info-label{font-size:.7rem;color:#8b949e;text-transform:uppercase;letter-spacing:.08em;}
  .info-value{font-size:1.1rem;font-weight:700;font-family:'JetBrains Mono';}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:#161b22;border:1px solid #30363d;border-radius:12px;
     padding:1.2rem 1.8rem;margin-bottom:1.5rem">
  <div style="font-size:1.3rem;font-weight:700">🕸️ Supplier Network Graph</div>
  <div style="font-size:.78rem;color:#8b949e">
    Interactive supply network — node size = PageRank centrality · color = risk score
  </div>
</div>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_graph():
    try:
        from models.graph_supplier import supplier_graph
        if not supplier_graph.loaded:
            supplier_graph.load()
        nodes_df, edges_df = supplier_graph.get_graph_dataframe()
        resilience = supplier_graph.get_network_resilience()
        return nodes_df, edges_df, resilience, supplier_graph.G
    except Exception as e:
        st.error(f"Graph load error: {e}")
        return None, None, {}, None


nodes_df, edges_df, resilience, G = load_graph()

# Sidebar filters
with st.sidebar:
    st.markdown("**🔍 Filters**")
    show_primary_only = st.checkbox("Primary edges only", value=False)
    highlight_risk_above = st.slider("Highlight risk above", 0.0, 1.0, 0.4, 0.05)
    selected_sku = st.selectbox(
        "Focus SKU",
        ["All"] + (nodes_df[nodes_df["type"]=="sku"]["id"].tolist()
                   if nodes_df is not None else []),
    )
    st.markdown("---")
    st.markdown("**📊 Resilience Metrics**")
    for k, v in resilience.items():
        if isinstance(v, (int, float, str)):
            st.markdown(f"""
            <div class="info-card">
              <div class="info-label">{k.replace('_',' ')}</div>
              <div class="info-value">{v if isinstance(v,str) else f'{v:.3g}'}</div>
            </div>
            """, unsafe_allow_html=True)

if G is None or nodes_df is None:
    st.warning("Supplier graph not loaded. Run `python data/generate_data.py` first.")
    st.stop()

# ─── Network Layout ──────────────────────────────────────────────────────────
# Filter if SKU selected
if selected_sku != "All":
    subG = nx.ego_graph(G, selected_sku, radius=2, undirected=True)
else:
    subG = G

# Compute spring layout
pos = nx.spring_layout(subG, seed=42, k=2.5)

# Separate supplier vs SKU nodes
sup_ids = [n for n, d in subG.nodes(data=True) if d.get("node_type") == "supplier"]
sku_ids = [n for n, d in subG.nodes(data=True) if d.get("node_type") == "sku"]

def node_color(node_id, data):
    if data.get("node_type") == "sku":
        return "#1f4e8a"
    risk = data.get("risk_score", 0)
    if risk >= highlight_risk_above:
        return f"rgb({int(248*risk+88*(1-risk))},{int(81*(1-risk)+180*risk)},{int(49*(1-risk))})"
    return "#2d5a2d"

def node_size(node_id, pr_dict):
    pr = pr_dict.get(node_id, 0.01)
    return max(12, min(40, pr * 1200))

try:
    pr = nx.pagerank(subG, alpha=0.85, max_iter=200)
except Exception:
    pr = {n: 0.02 for n in subG.nodes()}

# Build traces
fig = go.Figure()

# Edges
edge_traces = {"primary": [], "alternate": []}
for u, v, data in subG.edges(data=True):
    if u not in pos or v not in pos:
        continue
    etype = data.get("edge_type", "alternate")
    if show_primary_only and etype != "primary":
        continue
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    color = "#58a6ff" if etype == "primary" else "#30363d"
    width = 1.8 if etype == "primary" else 0.8
    fig.add_trace(go.Scatter(
        x=[x0, x1, None], y=[y0, y1, None],
        mode="lines",
        line=dict(width=width, color=color),
        hoverinfo="none",
        showlegend=False,
        opacity=0.7 if etype == "primary" else 0.3,
    ))

# Supplier nodes
if sup_ids:
    sx = [pos[n][0] for n in sup_ids if n in pos]
    sy = [pos[n][1] for n in sup_ids if n in pos]
    scolors = [node_color(n, dict(subG.nodes[n])) for n in sup_ids if n in pos]
    ssizes  = [node_size(n, pr) for n in sup_ids if n in pos]
    slabels = [subG.nodes[n].get("name", n)[:18] for n in sup_ids if n in pos]
    stexts  = [
        f"<b>{subG.nodes[n].get('name',n)}</b><br>"
        f"Country: {subG.nodes[n].get('country','?')}<br>"
        f"Tier: {subG.nodes[n].get('tier','?')}<br>"
        f"Reliability: {subG.nodes[n].get('reliability',0):.0%}<br>"
        f"Risk: {subG.nodes[n].get('risk_score',0):.2f}<br>"
        f"PageRank: {pr.get(n,0):.4f}"
        for n in sup_ids if n in pos
    ]
    fig.add_trace(go.Scatter(
        x=sx, y=sy, mode="markers+text",
        marker=dict(size=ssizes, color=scolors,
                    line=dict(width=1.5, color="#8b949e"), symbol="circle"),
        text=slabels, textposition="top center",
        textfont=dict(size=8, color="#c9d1d9"),
        hovertext=stexts, hoverinfo="text",
        name="Suppliers",
    ))

# SKU nodes
if sku_ids:
    kx = [pos[n][0] for n in sku_ids if n in pos]
    ky = [pos[n][1] for n in sku_ids if n in pos]
    klabels = [n for n in sku_ids if n in pos]
    fig.add_trace(go.Scatter(
        x=kx, y=ky, mode="markers+text",
        marker=dict(size=22, color="#1f4e8a",
                    line=dict(width=2, color="#58a6ff"), symbol="diamond"),
        text=klabels, textposition="bottom center",
        textfont=dict(size=8, color="#58a6ff"),
        hoverinfo="text", hovertext=klabels,
        name="SKUs",
    ))

fig.update_layout(
    template="plotly_dark", height=580,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,17,23,1)",
    margin=dict(l=10,r=10,t=50,b=10),
    title=dict(
        text=f"Supply Network Graph — {len(sup_ids)} Suppliers · {len(sku_ids)} SKUs"
             + (f" · Focus: {selected_sku}" if selected_sku != "All" else ""),
        font=dict(size=12, color="#8b949e"),
    ),
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    legend=dict(orientation="h", y=1.06,
                font=dict(size=11, color="#c9d1d9")),
    hovermode="closest",
)
st.plotly_chart(fig, use_container_width=True)

# ─── High-risk suppliers table ────────────────────────────────────────────────
st.markdown("#### ⚠️ High-Risk Suppliers")
try:
    from models.graph_supplier import supplier_graph as sg
    risk_rows = []
    for sup_id in sg.suppliers:
        r = sg.get_supplier_risk(sup_id)
        risk_rows.append(r)
    risk_df = pd.DataFrame(risk_rows).sort_values("risk_score", ascending=False)
    display = risk_df[["name","country","tier","reliability_factor","risk_score"]].copy()
    display.columns = ["Supplier","Country","Tier","Reliability Risk","Composite Risk"]
    st.dataframe(
        display.style.background_gradient(
            subset=["Composite Risk"], cmap="RdYlGn_r", vmin=0, vmax=1),
        use_container_width=True, hide_index=True, height=300,
    )
except Exception:
    st.info("Run generate_data.py to populate supplier data.")

# ─── Alternate supplier lookup ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🔄 Alternate Supplier Lookup")
col1, col2 = st.columns([1,2])
with col1:
    lookup_sku = st.selectbox(
        "Select SKU",
        nodes_df[nodes_df["type"]=="sku"]["id"].tolist() if nodes_df is not None else [],
        key="lookup_sku",
    )
    if st.button("Find Alternates", use_container_width=True):
        try:
            alts = sg.get_alternate_suppliers(lookup_sku, top_k=5)
            with col2:
                st.markdown(f"**Alternate suppliers for {lookup_sku}** (ranked by composite score):")
                alt_df = pd.DataFrame(alts)[[
                    "name","country","tier","reliability",
                    "lead_time_days","cost_index","risk_score","composite_score"
                ]]
                alt_df.columns = ["Supplier","Country","Tier","Reliability",
                                   "Lead Time (d)","Cost Index","Risk","Score"]
                st.dataframe(alt_df.style.background_gradient(
                    subset=["Score"], cmap="RdYlGn_r", vmin=0, vmax=1),
                    use_container_width=True, hide_index=True)
        except Exception as e:
            with col2:
                st.error(str(e))
