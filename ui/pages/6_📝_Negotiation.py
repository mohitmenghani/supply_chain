"""
SupplyMind — Supplier Negotiation Page
RFQ drafting, review, and 1-click send powered by Qwen2.5 on AMD GPU.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SupplyMind — Negotiation", page_icon="📝", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e17;color:#e6edf3;}
.block-container{padding:1.5rem 2rem;max-width:1400px;}
.page-header{
  background:linear-gradient(135deg,#0f1a2e,#13213d);
  border:1px solid #1e3a6e;border-radius:14px;
  padding:1.3rem 1.8rem;margin-bottom:1.5rem;
}
.email-card{
  background:#0d1421;border:1px solid #1a2744;border-radius:12px;
  padding:1.1rem 1.3rem;margin-bottom:.8rem;
}
.email-subject{font-size:.92rem;font-weight:700;color:#58a6ff;margin-bottom:6px;}
.email-meta{font-size:.72rem;color:#484f58;margin-bottom:10px;font-family:'JetBrains Mono';}
.email-body{
  background:#070b12;border:1px solid #1a2744;border-radius:8px;
  padding:.9rem 1rem;font-size:.8rem;color:#c9d1d9;
  line-height:1.75;white-space:pre-wrap;font-family:'JetBrains Mono';
  max-height:280px;overflow-y:auto;
}
.stat-card{background:#0d1421;border:1px solid #1a2744;border-radius:10px;padding:.85rem 1rem;}
.stat-label{font-size:.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:.1em;}
.stat-value{font-size:1.5rem;font-weight:700;font-family:'JetBrains Mono';}
.sent-badge{display:inline-block;background:#0d2818;color:#3fb950;border:1px solid #3fb950;
  border-radius:20px;padding:2px 10px;font-size:.7rem;font-weight:600;}
.draft-badge{display:inline-block;background:#1a2744;color:#58a6ff;border:1px solid #58a6ff;
  border-radius:20px;padding:2px 10px;font-size:.7rem;font-weight:600;}
.qwen-badge{display:inline-flex;align-items:center;gap:5px;
  background:#1a0505;border:1px solid #ED1C24;color:#ED1C24;
  border-radius:20px;padding:3px 12px;font-size:.7rem;font-weight:600;
  font-family:'JetBrains Mono';}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
  <div style="display:flex;align-items:center;gap:1rem">
    <div style="font-size:2rem">📝</div>
    <div style="flex:1">
      <div style="font-size:1.3rem;font-weight:700">Supplier Negotiation Agent</div>
      <div style="font-size:.78rem;color:#8b949e;margin-top:2px">
        LLM-powered RFQ drafting · Context-aware · 1-click send · Closes the loop
      </div>
    </div>
    <span class="qwen-badge">🔴 Qwen2.5 7B · AMD GPU</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Load agent & data ────────────────────────────────────────────────────────
@st.cache_resource
def get_agent():
    try:
        from agents.negotiation_agent import negotiation_agent
        return negotiation_agent
    except Exception:
        return None

@st.cache_data(ttl=300)
def load_inv():
    try:
        return pd.read_csv(os.path.join(os.path.dirname(__file__),"../../data/inventory.csv"))
    except:
        return None

@st.cache_data(ttl=300)
def load_suppliers():
    try:
        from models.graph_supplier import supplier_graph
        if not supplier_graph.loaded: supplier_graph.load()
        return supplier_graph.suppliers
    except:
        return {}

agent     = get_agent()
inv_df    = load_inv()
suppliers = load_suppliers()

# ─── Stats ────────────────────────────────────────────────────────────────────
drafts  = agent.get_drafts()  if agent else []
history = agent.get_history() if agent else []
c1,c2,c3,c4 = st.columns(4)
for col,(lbl,val,color) in zip([c1,c2,c3,c4],[
    ("Drafts Pending", len(drafts),  "#58a6ff"),
    ("RFQs Sent",      len(history), "#3fb950"),
    ("Suppliers Contacted", len(set(h.get("supplier_id","") for h in history)), "#e3b341"),
    ("Avg Tokens/RFQ", f"{sum(d.get('tokens_used',0) for d in drafts+history)//max(len(drafts+history),1)}", "#8b949e"),
]):
    with col:
        st.markdown(f"""
        <div class="stat-card">
          <div class="stat-label">{lbl}</div>
          <div class="stat-value" style="color:{color}">{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Layout: Builder | Drafts ────────────────────────────────────────────────
col_builder, col_drafts = st.columns([1, 2], gap="large")

with col_builder:
    st.markdown("#### ✍️ Draft New RFQ")

    # Supplier selector
    sup_options = {f"{v.get('name','?')} ({v.get('country','')}) [{k}]": k
                   for k, v in suppliers.items()} if suppliers else {
        "FastShip Logistics (USA) [SUP-003]": "SUP-003",
        "Euro Components (Germany) [SUP-004]": "SUP-004",
        "Pacific Mfg (Japan) [SUP-005]": "SUP-005",
    }
    sel_sups_labels = st.multiselect(
        "Select suppliers to RFQ",
        list(sup_options.keys()),
        default=list(sup_options.keys())[:1],
        max_selections=4,
    )
    sel_sup_ids = [sup_options[l] for l in sel_sups_labels]

    skus = ["SKU-ELEC-001","SKU-ELEC-002","SKU-ELEC-003",
            "SKU-MECH-001","SKU-MECH-002","SKU-CHEM-001",
            "SKU-CHEM-002","SKU-PACK-001","SKU-PACK-002","SKU-FOOD-001"]
    sku = st.selectbox("SKU", skus)

    # Auto-fill quantity from inventory
    if inv_df is not None:
        row = inv_df[inv_df["sku"]==sku]
        default_qty = int(row["reorder_qty"].mean()) if not row.empty else 500
    else:
        default_qty = 500

    qty     = st.number_input("Quantity needed", min_value=1, value=default_qty, step=100)
    urgency = st.select_slider("Urgency / tone",
                                ["partnership","standard","urgent"],
                                value="standard")
    req_by  = st.text_input("Required by date", value="Within 14 days")
    budget  = st.number_input("Budget ceiling (USD, 0=none)", min_value=0, value=0, step=1000)
    specs   = st.text_area("Quality specs (optional)",
                            placeholder="e.g. ISO 9001 certified, COA required, RoHS compliant",
                            height=68)

    disruption_ctx = st.text_area(
        "Disruption context (optional)",
        placeholder="e.g. Shanghai port closure — primary supplier SUP-001 offline for 5–7 days",
        height=68,
    )

    st.markdown("")
    draft_clicked = st.button("🤖 Draft RFQ with Qwen2.5", use_container_width=True,
                               disabled=not sel_sup_ids)

    if draft_clicked and agent and sel_sup_ids:
        from agents.negotiation_agent import RFQContext
        ctx = RFQContext(
            sku=sku, sku_description="", quantity_needed=qty,
            urgency=urgency, required_by_date=req_by,
            budget_ceiling=budget if budget > 0 else None,
            quality_specs=specs, disruption_reason=disruption_ctx,
        )
        with st.spinner(f"Drafting {len(sel_sup_ids)} RFQ(s) with Qwen2.5 on AMD GPU..."):
            new_rfqs = agent.draft_batch(sel_sup_ids, ctx)
        st.success(f"✅ {len(new_rfqs)} RFQ(s) drafted!")
        st.rerun()

with col_drafts:
    st.markdown("#### 📋 Draft Queue")

    # Refresh
    drafts = agent.get_drafts() if agent else []

    if not drafts:
        st.markdown("""
        <div style="background:#0d1421;border:1px dashed #1a2744;border-radius:12px;
             padding:2.5rem;text-align:center;color:#3d4f6b">
          <div style="font-size:1.5rem;margin-bottom:.5rem">📝</div>
          No drafts yet. Configure a supplier and SKU, then click Draft.
        </div>""", unsafe_allow_html=True)
    else:
        # Send all button
        send_all_col, _ = st.columns([1,2])
        with send_all_col:
            if st.button("📤 Send All (Dry Run)", use_container_width=True):
                results = agent.send_all(dry_run=True)
                ok = sum(1 for r in results if r.get("success"))
                st.success(f"✅ {ok}/{len(results)} RFQs sent (dry run)")
                st.rerun()

        for rfq in drafts:
            rfq_id   = rfq.get("rfq_id","")
            sup_name = rfq.get("supplier_name","")
            tok      = rfq.get("tokens_used",0)
            lat      = rfq.get("latency_ms",0)
            qty_r    = rfq.get("quantity",0)

            st.markdown(f"""
            <div class="email-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                <div>
                  <span class="draft-badge">DRAFT</span>
                  <span style="font-size:.72rem;color:#484f58;margin-left:8px;font-family:'JetBrains Mono'">{rfq_id}</span>
                </div>
                <span style="font-size:.72rem;color:#8b949e;font-family:'JetBrains Mono'">{tok} tokens · {lat:.0f}ms</span>
              </div>
              <div class="email-subject">To: {sup_name} &lt;{rfq.get('supplier_email','')}&gt;</div>
              <div class="email-meta">Subject: {rfq.get('subject','')}</div>
              <div style="font-size:.72rem;color:#3d4f6b;margin-bottom:8px">
                SKU: {rfq.get('sku','')} · Qty: {qty_r:,.0f} · Urgency: {rfq.get('urgency','')}
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"📖 View email — {sup_name}"):
                st.markdown(f'<div class="email-body">{rfq.get("body","")}</div>',
                            unsafe_allow_html=True)

                # Edit body
                edited = st.text_area("Edit before sending:", rfq.get("body",""),
                                       height=200, key=f"edit_{rfq_id}")
                if edited != rfq.get("body",""):
                    rfq_obj = agent.get_rfq(rfq_id)
                    if rfq_obj: rfq_obj.body = edited

                btn1, btn2, btn3 = st.columns(3)
                with btn1:
                    if st.button("📤 Send (Dry Run)", key=f"send_{rfq_id}", use_container_width=True):
                        result = agent.send(rfq_id, dry_run=True)
                        if result.get("success"):
                            st.success(f"✅ Sent to {result.get('to','')}")
                            st.rerun()
                        else:
                            st.error(result.get("error","Failed"))
                with btn2:
                    if st.button("🗑️ Discard", key=f"discard_{rfq_id}", use_container_width=True):
                        if agent:
                            agent.drafts = [d for d in agent.drafts if d.rfq_id != rfq_id]
                        st.rerun()
                with btn3:
                    st.download_button("⬇️ Download .txt", rfq.get("body",""),
                                        file_name=f"{rfq_id}.txt", key=f"dl_{rfq_id}",
                                        use_container_width=True)

# ─── Sent history ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📬 Sent RFQ History")
history = agent.get_history() if agent else []

if not history:
    st.info("No sent RFQs yet.")
else:
    hist_df = pd.DataFrame([{
        "RFQ ID":    h.get("rfq_id",""),
        "Supplier":  h.get("supplier_name",""),
        "SKU":       h.get("sku",""),
        "Quantity":  f"{h.get('quantity',0):,.0f}",
        "Status":    h.get("status","").title(),
        "Sent At":   pd.Timestamp(h.get("sent_at") or h.get("created_at",0), unit="s").strftime("%Y-%m-%d %H:%M"),
        "Tokens":    h.get("tokens_used",0),
    } for h in history])
    st.dataframe(hist_df, use_container_width=True, hide_index=True, height=200)

# ─── Quick demo trigger ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🎯 Demo: Auto-draft from Disruption Event")
if st.button("⚡ Trigger: Shanghai Port Closure → Draft 3 RFQs", use_container_width=False):
    if agent:
        from agents.negotiation_agent import RFQContext
        ev = {
            "id":"EVT-001","type":"port_closure","severity":"high",
            "title":"Shanghai Yangshan Port Closure — Typhoon",
            "affected_suppliers":["SUP-001","SUP-002"]
        }
        inv_row = {"sku":"SKU-ELEC-001","reorder_qty":2400,"unit_cost":45.0}
        alt_sups = [
            {"supplier_id":"SUP-003","name":"FastShip Logistics"},
            {"supplier_id":"SUP-004","name":"Euro Components"},
            {"supplier_id":"SUP-005","name":"Pacific Mfg"},
        ]
        with st.spinner("Drafting 3 RFQs triggered by disruption event..."):
            rfqs = agent.draft_from_disruption(ev, inv_row, alt_sups)
        st.success(f"✅ {len(rfqs)} RFQs auto-drafted from disruption context! See Draft Queue above.")
        st.rerun()

st.markdown("""
<div style="text-align:center;margin-top:2rem;padding:1rem;
  border-top:1px solid #1a2744;font-size:.7rem;color:#3d4f6b">
  SupplyMind Negotiation Agent · Qwen2.5 7B on AMD GPU · Context-aware RFQ generation
</div>
""", unsafe_allow_html=True)
