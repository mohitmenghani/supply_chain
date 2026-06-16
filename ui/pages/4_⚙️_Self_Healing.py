"""
SupplyMind — Self-Healing Execution Page
Approval queue, autonomous action log, policy controls, audit trail.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SupplyMind — Self-Healing", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e17;color:#e6edf3;}
.block-container{padding:1.5rem 2rem;max-width:1400px;}

.page-header{
  background:linear-gradient(135deg,#0f1923 0%,#162032 100%);
  border:1px solid #1e3a5f;border-radius:14px;
  padding:1.4rem 1.8rem;margin-bottom:1.5rem;
  display:flex;align-items:center;gap:1rem;
}
.heal-badge{
  background:linear-gradient(135deg,#0d3321,#1a5c38);
  color:#3fb950;border:1px solid #3fb950;
  border-radius:8px;padding:3px 12px;font-size:.72rem;
  font-weight:600;letter-spacing:.06em;font-family:'JetBrains Mono';
}
.action-card{
  background:#0f1923;border:1px solid #1e2d3d;
  border-radius:10px;padding:1rem 1.2rem;margin-bottom:.7rem;
  transition:border-color .2s;
}
.action-card:hover{border-color:#2d4a6b;}
.action-card.critical{border-left:3px solid #f85149;}
.action-card.high{border-left:3px solid #ff8c00;}
.action-card.medium{border-left:3px solid #e3b341;}
.action-card.low{border-left:3px solid #3fb950;}
.countdown{
  font-family:'JetBrains Mono';font-size:1.1rem;font-weight:600;
  color:#e3b341;
}
.stat-card{
  background:#0f1923;border:1px solid #1e2d3d;
  border-radius:10px;padding:.9rem 1.1rem;
}
.stat-label{font-size:.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:.1em;}
.stat-value{font-size:1.6rem;font-weight:700;font-family:'JetBrains Mono';}
.audit-row{
  background:#0a0e17;border:1px solid #1a2332;border-radius:6px;
  padding:.4rem .8rem;margin-bottom:.25rem;
  font-size:.72rem;font-family:'JetBrains Mono';color:#8b949e;
}
.policy-box{
  background:#0f1923;border:1px solid #1e2d3d;
  border-radius:10px;padding:1.1rem 1.3rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div style="font-size:2rem">⚙️</div>
  <div style="flex:1">
    <div style="font-size:1.3rem;font-weight:700">Self-Healing Supply Plan</div>
    <div style="font-size:.78rem;color:#8b949e;margin-top:2px">
      Autonomous execution engine · Approval queue · Audit trail
    </div>
  </div>
  <span class="heal-badge">✅ AUTONOMOUS MODE</span>
</div>
""", unsafe_allow_html=True)

# ─── Load engine ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    try:
        from agents.self_healing import healing_engine
        return healing_engine
    except Exception:
        return None

engine = get_engine()

# ─── Inject demo actions if queue empty ──────────────────────────────────────
def inject_demo_actions():
    if engine is None:
        return
    if len(engine.queue) == 0 and len(engine.history) == 0:
        import uuid, pandas as pd
        from agents.self_healing import ExecutionAction, ActionType, ActionStatus, RiskTier

        demos = [
            dict(action_id=str(uuid.uuid4()), action_type=ActionType.PURCHASE_ORDER,
                 sku="SKU-ELEC-003", region="East",
                 description="Emergency reorder: 2,400 units SKU-ELEC-003 from FastShip Logistics → East",
                 quantity=2400, unit_cost=45.0, total_value=108000,
                 supplier_id="SUP-003", supplier_name="FastShip Logistics",
                 confidence=0.947, risk_tier=RiskTier.HIGH,
                 trigger_reason="XGBoost confidence 94.7%. DOS 4.2 days vs lead time 7 days. Stock ratio 0.31x.",
                 auto_approve_at=time.time()+480),
            dict(action_id=str(uuid.uuid4()), action_type=ActionType.SUPPLIER_SWITCH,
                 sku="SKU-CHEM-001", region="North",
                 description="Activate Euro Components (SUP-004) for SKU-CHEM-001 — Atlas bankruptcy",
                 quantity=1800, unit_cost=12.5, total_value=22500,
                 supplier_id="SUP-004", supplier_name="Euro Components",
                 confidence=0.961, risk_tier=RiskTier.MEDIUM,
                 trigger_reason="Disruption EVT-002: Atlas Raw Materials Chapter 11. Primary supplier offline.",
                 auto_approve_at=time.time()+120),
            dict(action_id=str(uuid.uuid4()), action_type=ActionType.INVENTORY_TRANSFER,
                 sku="SKU-ELEC-001", region="West→East",
                 description="Transfer 1,200 units SKU-ELEC-001 West→East (West: 1.8x overstock)",
                 quantity=1200, unit_cost=38.0, total_value=4560,
                 supplier_id="INTERNAL", supplier_name="Internal Logistics",
                 confidence=0.982, risk_tier=RiskTier.LOW,
                 trigger_reason="West region DOS 32d (1.8x optimal). East region DOS 3.1d (critical). Zero procurement cost.",
                 auto_approve_at=time.time()+5),
        ]
        for d in demos:
            a = ExecutionAction(**d)
            a.add_audit("created", "system", f"Risk: {d['risk_tier'].value}")
            engine.queue.append(a)

inject_demo_actions()

# ─── Stats row ───────────────────────────────────────────────────────────────
stats = engine.get_stats() if engine else {"pending_approval":3,"auto_executed":12,
    "human_executed":4,"rejected":1,"rolled_back":0,"total_value_executed":487200,"avg_confidence":0.942}

c1,c2,c3,c4,c5 = st.columns(5)
for col,(label,val,color) in zip([c1,c2,c3,c4,c5],[
    ("Pending Approval", stats.get("pending_approval",0),   "#e3b341"),
    ("Auto-Executed",    stats.get("auto_executed",0),      "#3fb950"),
    ("Human-Executed",   stats.get("human_executed",0),     "#58a6ff"),
    ("Rejected",         stats.get("rejected",0),           "#f85149"),
    ("Value Executed",   f"${stats.get('total_value_executed',0)/1e3:.0f}K", "#c9d1d9"),
]):
    with col:
        st.markdown(f"""
        <div class="stat-card">
          <div class="stat-label">{label}</div>
          <div class="stat-value" style="color:{color}">{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Policy controls + Queue ──────────────────────────────────────────────────
col_pol, col_queue = st.columns([1, 2])

with col_pol:
    st.markdown("#### ⚙️ Execution Policy")
    st.markdown('<div class="policy-box">', unsafe_allow_html=True)

    auto_on = st.toggle("Autonomous execution ON", value=True)
    dry_run = st.toggle("Dry run (simulate only)", value=True)
    if engine:
        engine.policy.auto_execute_enabled = auto_on
        engine.policy.dry_run = dry_run

    st.markdown("**Confidence threshold**")
    conf_thresh = st.slider("Min confidence to act", .80, .99, .92, .01,
                            format="%.0f%%", label_visibility="collapsed")
    st.markdown("**Max auto-execute value**")
    max_val = st.select_slider("Max value", ["$10K","$25K","$50K","$100K","$250K"],
                                value="$100K", label_visibility="collapsed")
    st.markdown("**Auto-approve wait**")
    wait_min = st.slider("Minutes before auto-approve", 1, 30, 10,
                          label_visibility="collapsed")

    if engine:
        engine.policy.min_confidence        = conf_thresh
        engine.policy.auto_approve_wait_sec = wait_min * 60

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:.75rem;color:#8b949e;line-height:1.8">
      <div>🟢 LOW  (&lt;$10K) → instant execute</div>
      <div>🟡 MED  ($10K–$100K) → auto after {wait_min}m</div>
      <div>🟠 HIGH ($100K–$500K) → human required</div>
      <div>🔴 CRIT (&gt;$500K) → manager + human</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_queue:
    st.markdown("#### 📋 Approval Queue")
    queue = engine.get_queue() if engine else []

    if not queue:
        st.markdown("""
        <div style="background:#0f1923;border:1px dashed #1e2d3d;border-radius:10px;
             padding:2rem;text-align:center;color:#484f58">
          ✅ No pending actions — system is healthy
        </div>""", unsafe_allow_html=True)
    else:
        for action in queue:
            risk = action.get("risk_tier","medium")
            color_map = {"low":"#3fb950","medium":"#e3b341","high":"#ff8c00","critical":"#f85149"}
            color = color_map.get(risk,"#8b949e")
            tta   = action.get("time_to_auto")
            mins  = int(tta//60) if tta else None
            secs  = int(tta%60)  if tta else None

            st.markdown(f"""
            <div class="action-card {risk}">
              <div style="display:flex;justify-content:space-between;align-items:flex-start">
                <div style="flex:1">
                  <div style="font-weight:600;font-size:.88rem;color:#e6edf3;margin-bottom:4px">
                    {action.get('description','')}
                  </div>
                  <div style="font-size:.74rem;color:#8b949e;line-height:1.6">
                    <span style="color:{color};font-weight:600">{risk.upper()}</span> ·
                    Qty: {action.get('quantity',0):.0f} units ·
                    Value: <b style="color:#e6edf3">${action.get('total_value',0):,.0f}</b> ·
                    Confidence: <b style="color:#3fb950">{action.get('confidence',0):.0%}</b>
                  </div>
                  <div style="font-size:.7rem;color:#484f58;margin-top:4px">
                    {action.get('trigger','')}
                  </div>
                </div>
                <div style="text-align:right;flex-shrink:0;margin-left:1rem">
                  {'<div class="countdown">⏱ ' + str(mins) + 'm ' + str(secs) + 's</div><div style="font-size:.65rem;color:#484f58">until auto-approve</div>' if tta else '<div style="font-size:.72rem;color:#f85149;font-weight:600">Needs human</div>'}
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            btn_col1, btn_col2, btn_col3 = st.columns([1,1,3])
            with btn_col1:
                if st.button("✅ Approve", key=f"approve_{action['action_id'][:8]}",
                             use_container_width=True):
                    if engine:
                        engine.approve(action["action_id"], actor="human")
                    st.rerun()
            with btn_col2:
                if st.button("❌ Reject", key=f"reject_{action['action_id'][:8]}",
                             use_container_width=True):
                    if engine:
                        engine.reject(action["action_id"], actor="human")
                    st.rerun()

# ─── Execution History ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📜 Execution History & Audit Trail")

history = engine.get_history() if engine else []
if not history:
    st.info("No executed actions yet. Approve an action above to see it here.")
else:
    tab_hist, tab_audit = st.tabs(["Execution Log", "Full Audit Trail"])
    with tab_hist:
        rows = [{
            "Time":       pd.Timestamp(a.get("executed_at") or a.get("created_at"), unit="s").strftime("%H:%M:%S"),
            "Action":     a.get("description","")[:60],
            "Value":      f"${a.get('total_value',0):,.0f}",
            "Confidence": f"{a.get('confidence',0):.0%}",
            "Approved By":a.get("approved_by","?"),
            "Status":     a.get("status","?").replace("_"," ").title(),
            "Result":     (a.get("result") or {}).get("po_number","—"),
        } for a in history]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=220)

    with tab_audit:
        for action in history[-3:]:
            st.markdown(f"**{action.get('description','')[:70]}**")
            for evt in action.get("audit_trail",[]):
                st.markdown(f"""
                <div class="audit-row">
                  <span style="color:#58a6ff">{evt.get('timestamp','')}</span> ·
                  <span style="color:#e6edf3;font-weight:500">{evt.get('event','').upper()}</span> ·
                  <span style="color:#8b949e">actor={evt.get('actor','')} · {evt.get('detail','')}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("")

# Auto-refresh
if st.button("🔄 Refresh Queue", use_container_width=False):
    st.rerun()
if st.checkbox("Auto-refresh every 5s"):
    time.sleep(5); st.rerun()
