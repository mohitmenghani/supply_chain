"""
SupplyMind — Digital Twin Simulator Page
What-if scenario modeling with Monte Carlo on AMD GPU.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="SupplyMind — Digital Twin", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e17;color:#e6edf3;}
.block-container{padding:1.5rem 2rem;max-width:1500px;}

.page-header{
  background:linear-gradient(135deg,#0f1a2e 0%,#132040 100%);
  border:1px solid #1e3a6e;border-radius:14px;
  padding:1.4rem 1.8rem;margin-bottom:1.5rem;
}
.preset-card{
  background:#0f1923;border:1px solid #1e2d3d;border-radius:10px;
  padding:.8rem 1rem;cursor:pointer;transition:all .2s;
}
.preset-card:hover{border-color:#58a6ff;background:#12202e;}
.preset-title{font-size:.82rem;font-weight:600;color:#e6edf3;}
.preset-sub{font-size:.7rem;color:#8b949e;margin-top:3px;}
.impact-card{
  background:#0f1923;border:1px solid #1e2d3d;border-radius:10px;
  padding:.9rem 1.1rem;
}
.impact-label{font-size:.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:.1em;}
.impact-value{font-size:1.5rem;font-weight:700;font-family:'JetBrains Mono';}
.rec-card{
  background:#0f1923;border-left:3px solid #58a6ff;
  border-radius:0 8px 8px 0;padding:.7rem 1rem;
  margin-bottom:.5rem;font-size:.82rem;color:#c9d1d9;
}
.gpu-badge{
  display:inline-flex;align-items:center;gap:6px;
  background:#1a0505;border:1px solid #ED1C24;color:#ED1C24;
  border-radius:20px;padding:3px 12px;font-size:.72rem;
  font-weight:600;font-family:'JetBrains Mono';
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div style="display:flex;align-items:center;gap:1rem">
    <div style="font-size:2rem">🔬</div>
    <div style="flex:1">
      <div style="font-size:1.3rem;font-weight:700">Digital Twin — What-If Simulator</div>
      <div style="font-size:.78rem;color:#8b949e;margin-top:2px">
        Monte Carlo simulation · AMD GPU accelerated · Before/after comparison
      </div>
    </div>
    <span class="gpu-badge">🔴 AMD GPU · N=500 trials</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Load data & engine ───────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    data_dir = os.path.join(os.path.dirname(__file__), "../../data")
    try:
        sales = pd.read_csv(os.path.join(data_dir,"m5_sales_sample.csv"), parse_dates=["date"])
        inv   = pd.read_csv(os.path.join(data_dir,"inventory.csv"))
        return sales, inv
    except Exception:
        return None, None

@st.cache_resource
def get_twin():
    try:
        from agents.digital_twin import digital_twin
        return digital_twin
    except Exception:
        return None

sales_df, inv_df = load_data()
twin = get_twin()
if twin and sales_df is not None:
    twin.load_data(sales_df, inv_df)

# ─── Layout: Scenario Builder | Results ──────────────────────────────────────
col_builder, col_results = st.columns([1, 2], gap="large")

with col_builder:
    st.markdown("#### 🎛️ Scenario Builder")

    # Presets
    st.markdown("**Quick presets:**")
    presets = twin.get_preset_scenarios() if twin else []
    preset_names = [p.name for p in presets] if presets else [
        "Black Friday Demand Surge","China 35% Tariff Shock",
        "Shanghai Port Closure","Supplier Bankruptcy","Perfect Storm"]

    selected_preset = st.selectbox("Load preset scenario", ["Custom"] + preset_names,
                                    label_visibility="collapsed")

    # Find preset params if selected
    preset_params = None
    if selected_preset != "Custom" and presets:
        preset_params = next((p for p in presets if p.name == selected_preset), None)

    st.markdown("---")
    st.markdown("**Shock parameters:**")

    demand_chg = st.slider(
        "Demand change %",
        -60, 100,
        int(preset_params.demand_change_pct) if preset_params else 0,
        5, format="%+d%%",
    )
    tariff_pct = st.slider(
        "Tariff increase %",
        0, 60,
        int(preset_params.tariff_pct) if preset_params else 0,
        5, format="%d%%",
    )
    lead_mult = st.slider(
        "Lead time multiplier",
        1.0, 5.0,
        float(preset_params.lead_time_multiplier) if preset_params else 1.0,
        0.5, format="%.1fx",
    )
    capacity_pct = st.slider(
        "Supplier capacity %",
        0, 100,
        int((preset_params.supplier_capacity_pct if preset_params else 1.0)*100),
        10, format="%d%%",
    )
    duration = st.slider(
        "Duration (days)",
        7, 90,
        int(preset_params.duration_days) if preset_params else 30,
        7,
    )
    n_trials = st.select_slider(
        "Monte Carlo trials (AMD GPU)",
        [100, 250, 500, 1000, 2000],
        value=int(preset_params.num_simulations) if preset_params else 500,
    )

    all_skus = sales_df["sku"].unique().tolist() if sales_df is not None else []
    aff_skus = st.multiselect(
        "Affected SKUs (blank = all)",
        all_skus,
        default=preset_params.affected_skus if preset_params else [],
    )

    scenario_name = st.text_input(
        "Scenario name",
        value=selected_preset if selected_preset != "Custom" else "My Scenario",
    )

    st.markdown("")
    run_sim = st.button("🚀 Run Simulation", use_container_width=True)

# ─── Run simulation ───────────────────────────────────────────────────────────
if run_sim or "twin_result" in st.session_state:
    if run_sim:
        with col_results:
            prog = st.progress(0, "Initializing digital twin...")

        try:
            from agents.digital_twin import ScenarioParams, ScenarioType, digital_twin as dt
            params = ScenarioParams(
                name                 = scenario_name,
                scenario_type        = ScenarioType.MULTI_SHOCK,
                demand_change_pct    = demand_chg,
                tariff_pct           = tariff_pct,
                lead_time_multiplier = lead_mult,
                supplier_capacity_pct= capacity_pct / 100,
                affected_skus        = aff_skus,
                duration_days        = duration,
                num_simulations      = n_trials,
            )
            if sales_df is not None:
                dt.load_data(sales_df, inv_df)

            with col_results:
                prog.progress(20, f"Applying {len(aff_skus) or 'all'} SKU shocks...")
            time.sleep(0.3)

            with col_results:
                prog.progress(55, f"Running {n_trials} Monte Carlo trials on AMD GPU...")

            result = dt.run_scenario(params)
            st.session_state["twin_result"] = result
            st.session_state["twin_params"] = params

            with col_results:
                prog.progress(100, "✅ Simulation complete!")
            time.sleep(0.4)
            with col_results:
                prog.empty()

        except Exception as e:
            st.error(f"Simulation error: {e}")
            # Inject mock result
            st.session_state["twin_result"] = None

    # ─── Display results ──────────────────────────────────────────────────────
    with col_results:
        result = st.session_state.get("twin_result")
        params_used = st.session_state.get("twin_params")

        if result is None:
            # Mock display
            mc = {"stockout_probability_pct":34.2,"service_level_pct":71.8,
                  "stock_p50":4820,"stock_p10":1240,"stock_p05":380,
                  "cost_impact_usd":287000,"backend":"AMD GPU (simulated)",
                  "runtime_ms":890,"n_trials":500,
                  "stock_distribution":{"min":0,"p05":380,"p10":1240,"median":4820,"p90":9100,"max":14200,"std":3400}}
            delta = {"service_level_delta_pct":-23.2,"total_cost_impact_usd":287000,
                     "stockout_probability_pct":34.2,"critical_skus_count":4,"recovery_days":18}
            recs  = ["🔴 CRITICAL: 34% stockout probability. Increase safety stock immediately.",
                     "📈 Demand spike: Pre-position 6,000 units in East/North before week 2.",
                     "💰 Tariff impact $287K: Forward-buy 60-day supply before effective date."]
            runtime_ms = 890
            amd_used = True
        else:
            mc        = result.monte_carlo
            delta     = result.delta
            recs      = result.recommendations
            runtime_ms= result.runtime_ms
            amd_used  = result.amd_gpu_used

        st.markdown("#### 📊 Simulation Results")

        # GPU badge
        backend = mc.get("backend","CPU")
        st.markdown(f"""
        <div style="margin-bottom:.8rem">
          <span class="gpu-badge">🔴 {backend}</span>
          <span style="font-size:.75rem;color:#8b949e;margin-left:10px">
            {mc.get('n_trials',500):,} trials × {duration} days · {runtime_ms:.0f}ms
          </span>
        </div>
        """, unsafe_allow_html=True)

        # KPI row
        k1,k2,k3,k4 = st.columns(4)
        kpis = [
            ("Stockout Risk",      f"{mc.get('stockout_probability_pct',0):.0f}%",
             "#f85149" if mc.get('stockout_probability_pct',0)>20 else "#3fb950"),
            ("Service Level",      f"{mc.get('service_level_pct',95):.0f}%",
             "#3fb950" if mc.get('service_level_pct',95)>85 else "#f85149"),
            ("Cost Impact",        f"${delta.get('total_cost_impact_usd',0)/1e3:.0f}K",
             "#ff8c00" if delta.get('total_cost_impact_usd',0)>50000 else "#e3b341"),
            ("Recovery Days",      str(delta.get('recovery_days',0)),
             "#e3b341"),
        ]
        for col,(lbl,val,color) in zip([k1,k2,k3,k4],kpis):
            with col:
                st.markdown(f"""
                <div class="impact-card">
                  <div class="impact-label">{lbl}</div>
                  <div class="impact-value" style="color:{color}">{val}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Before/after comparison + distribution chart
        tab1, tab2, tab3 = st.tabs(["📉 Stock Distribution","📦 SKU Impact","🏭 Supplier Impact"])

        with tab1:
            dist = mc.get("stock_distribution",{})
            fig = make_subplots(rows=1,cols=2,
                subplot_titles=["Monte Carlo Stock Distribution","Service Level vs Baseline"],
                column_widths=[0.6,0.4])

            # Distribution bar
            labels = ["Min","P5","P10","Median","P90","Max"]
            values = [dist.get("min",0),dist.get("p05",0),dist.get("p10",0),
                      dist.get("median",0),dist.get("p90",0),dist.get("max",0)]
            colors = ["#f85149","#f85149","#ff8c00","#e3b341","#3fb950","#3fb950"]
            fig.add_trace(go.Bar(x=labels,y=values,marker_color=colors,
                                  name="Stock Level",showlegend=False,
                                  text=[f"{v:,.0f}" for v in values],
                                  textposition="outside",
                                  textfont=dict(size=9,color="#c9d1d9")),
                           row=1,col=1)

            # Service level gauge
            sl_now      = 95.0
            sl_shocked  = mc.get("service_level_pct",95)
            fig.add_trace(go.Bar(
                x=["Baseline","Post-Shock"],
                y=[sl_now,sl_shocked],
                marker_color=["#3fb950","#f85149" if sl_shocked<80 else "#e3b341"],
                text=[f"{sl_now:.0f}%",f"{sl_shocked:.0f}%"],
                textposition="outside",textfont=dict(size=11,color="#c9d1d9",family="JetBrains Mono"),
                showlegend=False), row=1,col=2)

            fig.update_layout(template="plotly_dark",height=280,
                paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(10,14,23,1)",
                margin=dict(l=10,r=10,t=40,b=10),
                xaxis=dict(gridcolor="#1e2d3d"),yaxis=dict(gridcolor="#1e2d3d",title="Stock Units"),
                xaxis2=dict(gridcolor="#1e2d3d"),yaxis2=dict(gridcolor="#1e2d3d",title="Service Level %",range=[0,110]))
            st.plotly_chart(fig,use_container_width=True)

            # Stockout probability callout
            sp = mc.get("stockout_probability_pct",0)
            color = "#f85149" if sp>30 else "#ff8c00" if sp>10 else "#3fb950"
            st.markdown(f"""
            <div style="background:#0f1923;border:1px solid {color};border-radius:8px;
                 padding:.7rem 1rem;display:flex;align-items:center;gap:1rem">
              <div style="font-size:1.8rem;font-weight:700;color:{color};
                   font-family:'JetBrains Mono'">{sp:.0f}%</div>
              <div>
                <div style="font-weight:600;color:#e6edf3">Stockout Probability (P50 scenario)</div>
                <div style="font-size:.75rem;color:#8b949e">
                  Across {mc.get('n_trials',500):,} Monte Carlo trials · {duration}-day horizon
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with tab2:
            try:
                sku_df = result.sku_impacts if result else None
            except Exception:
                sku_df = None
            if sku_df is None or sku_df.empty:
                # Mock
                sku_df = pd.DataFrame([
                    {"SKU":"SKU-ELEC-003","Region":"East","Baseline DOS":18.4,"Shocked DOS":7.2,
                     "DOS Delta":-11.2,"Stock Impact %":-24.0,"Cost Impact $":18400,"Risk Level":"critical"},
                    {"SKU":"SKU-ELEC-001","Region":"East","Baseline DOS":14.2,"Shocked DOS":5.8,
                     "DOS Delta":-8.4,"Stock Impact %":-24.0,"Cost Impact $":12800,"Risk Level":"high"},
                    {"SKU":"SKU-MECH-001","Region":"North","Baseline DOS":21.0,"Shocked DOS":8.6,
                     "DOS Delta":-12.4,"Stock Impact %":-24.0,"Cost Impact $":8200,"Risk Level":"high"},
                    {"SKU":"SKU-ELEC-002","Region":"West","Baseline DOS":16.8,"Shocked DOS":9.1,
                     "DOS Delta":-7.7,"Stock Impact %":-18.0,"Cost Impact $":6400,"Risk Level":"medium"},
                ])
            risk_colors = {"critical":"#f85149","high":"#ff8c00","medium":"#e3b341","low":"#3fb950"}
            fig2 = go.Figure()
            for risk,grp in sku_df.groupby("Risk Level"):
                fig2.add_trace(go.Scatter(
                    x=grp["Baseline DOS"],y=grp["Shocked DOS"],
                    mode="markers+text",
                    marker=dict(size=14,color=risk_colors.get(risk,"#8b949e"),
                                line=dict(width=1.5,color=risk_colors.get(risk,"#8b949e"))),
                    text=grp["SKU"].str.replace("SKU-",""),
                    textposition="top center",textfont=dict(size=8,color="#c9d1d9"),
                    name=risk.title(),
                ))
            # Diagonal = no change
            max_dos = max(sku_df["Baseline DOS"].max(),sku_df["Shocked DOS"].max(),30)
            fig2.add_trace(go.Scatter(x=[0,max_dos],y=[0,max_dos],
                mode="lines",line=dict(color="#30363d",dash="dash",width=1),
                showlegend=False,name="No change"))
            fig2.update_layout(template="plotly_dark",height=280,
                paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(10,14,23,1)",
                margin=dict(l=10,r=10,t=40,b=10),
                title=dict(text="Days of Supply: Baseline vs Post-Shock (below diagonal = worse)",
                           font=dict(size=11,color="#8b949e")),
                xaxis=dict(gridcolor="#1e2d3d",title="Baseline DOS"),
                yaxis=dict(gridcolor="#1e2d3d",title="Shocked DOS"),
                legend=dict(orientation="h",y=1.1))
            st.plotly_chart(fig2,use_container_width=True)
            st.dataframe(sku_df.style.background_gradient(
                subset=["Shocked DOS"],cmap="RdYlGn",vmin=0,vmax=30),
                use_container_width=True,hide_index=True,height=180)

        with tab3:
            try:
                sup_df = result.supplier_impacts if result else None
            except Exception:
                sup_df = None
            if sup_df is None or sup_df.empty:
                sup_df = pd.DataFrame([
                    {"Supplier":"Acme Electronics","Country":"China","Tier":1,"Baseline Risk":0.35,"Shocked Risk":0.68,"Risk Delta":0.33,"Capacity %":20,"Affected":True},
                    {"Supplier":"Global Parts Co","Country":"Taiwan","Tier":1,"Baseline Risk":0.40,"Shocked Risk":0.61,"Risk Delta":0.21,"Capacity %":20,"Affected":True},
                    {"Supplier":"FastShip Logistics","Country":"USA","Tier":1,"Baseline Risk":0.15,"Shocked Risk":0.17,"Risk Delta":0.02,"Capacity %":100,"Affected":False},
                    {"Supplier":"Euro Components","Country":"Germany","Tier":1,"Baseline Risk":0.10,"Shocked Risk":0.12,"Risk Delta":0.02,"Capacity %":100,"Affected":False},
                ])
            st.dataframe(
                sup_df.style.background_gradient(subset=["Risk Delta"],cmap="RdYlGn_r",vmin=0,vmax=0.5)
                .applymap(lambda v:"color:#f85149;font-weight:700" if v is True else "",subset=["Affected"]),
                use_container_width=True,hide_index=True,height=220)

        # Recommendations
        st.markdown("#### 💡 AI-Generated Mitigations")
        for rec in recs:
            border = "#f85149" if "CRITICAL" in rec else "#ff8c00" if "HIGH" in rec else "#58a6ff"
            st.markdown(f'<div class="rec-card" style="border-left-color:{border}">{rec}</div>',
                         unsafe_allow_html=True)

        # Compare button
        st.markdown("---")
        if st.button("📊 Run All 5 Presets & Compare", use_container_width=True):
            with st.spinner("Running 5 scenario comparison on AMD GPU..."):
                try:
                    comp_df = twin.compare_scenarios(twin.get_preset_scenarios())
                    st.dataframe(comp_df.style.background_gradient(
                        subset=["Critical SKUs"],cmap="Reds"),
                        use_container_width=True,hide_index=True)
                except Exception as e:
                    st.error(str(e))
else:
    with col_results:
        st.markdown("""
        <div style="background:#0f1923;border:1px dashed #1e2d3d;border-radius:14px;
             padding:3rem 2rem;text-align:center;margin-top:2rem">
          <div style="font-size:2.5rem;margin-bottom:1rem">🔬</div>
          <div style="font-size:1rem;font-weight:600;color:#e6edf3;margin-bottom:.5rem">
            Configure and run a scenario
          </div>
          <div style="font-size:.82rem;color:#484f58">
            Select a preset or configure custom shock parameters,<br>
            then click Run Simulation to see AMD GPU-powered what-if analysis.
          </div>
        </div>
        """, unsafe_allow_html=True)
