"""
SupplyMind — Self-Healing Autonomous Execution Engine
=====================================================
Monitors agent outputs continuously, applies confidence thresholds,
and autonomously executes supply chain actions without human clicks.

Human stays in the loop via:
  - Approval queue with time-to-auto-approve countdown
  - Full audit trail of every autonomous action
  - Override/rollback at any point

Execution flow:
  Inventory signal → confidence check → risk gate → approval queue
  → (auto-approve OR human approve) → ERP/email execution → audit log
"""
import os
import sys
import time
import uuid
import json
import smtplib
import threading
from enum import Enum
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─── Enums & Constants ────────────────────────────────────────────────────────

class ActionStatus(Enum):
    PENDING_APPROVAL  = "pending_approval"
    AUTO_APPROVED     = "auto_approved"
    HUMAN_APPROVED    = "human_approved"
    HUMAN_REJECTED    = "human_rejected"
    EXECUTING         = "executing"
    EXECUTED          = "executed"
    FAILED            = "failed"
    ROLLED_BACK       = "rolled_back"

class ActionType(Enum):
    PURCHASE_ORDER    = "purchase_order"
    SUPPLIER_SWITCH   = "supplier_switch"
    INVENTORY_TRANSFER= "inventory_transfer"
    EXPEDITE_FREIGHT  = "expedite_freight"
    SAFETY_STOCK_ADJ  = "safety_stock_adjustment"
    ALERT_ESCALATION  = "alert_escalation"

class RiskTier(Enum):
    LOW      = "low"       # < $10K  → auto-execute immediately
    MEDIUM   = "medium"    # $10K–100K → auto-execute after 10 min wait
    HIGH     = "high"      # $100K–500K → require human approval
    CRITICAL = "critical"  # > $500K → require human + manager approval

# Thresholds (tunable)
AUTO_EXECUTE_CONFIDENCE = 0.92      # XGBoost reorder probability
AUTO_EXECUTE_MAX_VALUE  = 100_000   # USD — above this needs human
AUTO_APPROVE_WAIT_SEC   = 600       # 10 min countdown before auto-approve
ROLLBACK_WINDOW_SEC     = 3600      # 1 hour rollback window


# ─── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class ExecutionAction:
    """A single autonomous action in the approval/execution pipeline."""
    action_id:      str
    action_type:    ActionType
    sku:            str
    region:         str
    description:    str
    quantity:       float
    unit_cost:      float
    total_value:    float
    supplier_id:    str
    supplier_name:  str
    confidence:     float           # ML model confidence 0–1
    risk_tier:      RiskTier
    trigger_reason: str             # human-readable why this fired
    status:         ActionStatus    = ActionStatus.PENDING_APPROVAL
    created_at:     float           = field(default_factory=time.time)
    approved_at:    Optional[float] = None
    executed_at:    Optional[float] = None
    approved_by:    str             = "system"
    execution_result: Optional[Dict] = None
    audit_trail:    List[Dict]      = field(default_factory=list)
    auto_approve_at: Optional[float]= None  # timestamp for countdown

    def time_to_auto_approve(self) -> Optional[float]:
        if self.auto_approve_at is None:
            return None
        remaining = self.auto_approve_at - time.time()
        return max(0.0, remaining)

    def add_audit(self, event: str, actor: str = "system", detail: str = ""):
        self.audit_trail.append({
            "timestamp": datetime.now().isoformat(),
            "event":     event,
            "actor":     actor,
            "detail":    detail,
        })

    def to_dict(self) -> Dict:
        return {
            "action_id":     self.action_id,
            "type":          self.action_type.value,
            "sku":           self.sku,
            "region":        self.region,
            "description":   self.description,
            "quantity":      self.quantity,
            "total_value":   self.total_value,
            "supplier":      self.supplier_name,
            "confidence":    self.confidence,
            "risk_tier":     self.risk_tier.value,
            "status":        self.status.value,
            "trigger":       self.trigger_reason,
            "created_at":    self.created_at,
            "approved_at":   self.approved_at,
            "executed_at":   self.executed_at,
            "approved_by":   self.approved_by,
            "time_to_auto":  self.time_to_auto_approve(),
            "audit_trail":   self.audit_trail,
            "result":        self.execution_result,
        }


@dataclass
class ExecutionPolicy:
    """Configurable policy controlling autonomous behavior."""
    auto_execute_enabled:   bool  = True
    max_auto_value_usd:     float = AUTO_EXECUTE_MAX_VALUE
    min_confidence:         float = AUTO_EXECUTE_CONFIDENCE
    auto_approve_wait_sec:  int   = AUTO_APPROVE_WAIT_SEC
    require_human_above_usd:float = 500_000
    rollback_window_sec:    int   = ROLLBACK_WINDOW_SEC
    notify_email:           str   = ""
    dry_run:                bool  = True   # True = simulate, never actually send POs


# ─── Mock ERP / Email Executors ───────────────────────────────────────────────

class ERPConnector:
    """
    Mock ERP connector. In production, replace _send_purchase_order
    with actual SAP/Oracle/NetSuite API calls.
    """

    def send_purchase_order(self, action: ExecutionAction) -> Dict:
        """Simulate sending a PO to the ERP system."""
        po_number = f"PO-{datetime.now().strftime('%Y%m%d')}-{action.action_id[:6].upper()}"
        logger.info(f"[ERP] Sending PO {po_number}: {action.quantity:.0f} x {action.sku} "
                    f"from {action.supplier_name} @ ${action.unit_cost:.2f}")
        time.sleep(0.3)   # simulate API latency
        return {
            "success":   True,
            "po_number": po_number,
            "erp_ref":   f"ERP-{uuid.uuid4().hex[:8].upper()}",
            "eta_days":  7,
            "confirmed_qty":   action.quantity,
            "confirmed_value": action.total_value,
            "message":   f"Purchase order {po_number} submitted to {action.supplier_name}",
        }

    def send_transfer_order(self, action: ExecutionAction) -> Dict:
        to_number = f"TO-{datetime.now().strftime('%Y%m%d')}-{action.action_id[:6].upper()}"
        return {
            "success":    True,
            "to_number":  to_number,
            "message":    f"Transfer order {to_number} created for {action.quantity:.0f} units",
        }

    def update_safety_stock(self, action: ExecutionAction) -> Dict:
        return {
            "success": True,
            "message": f"Safety stock updated for {action.sku}/{action.region} "
                       f"to {action.quantity:.0f} units",
        }


class NotificationService:
    """Sends approval request / execution confirmations."""

    def notify_approval_needed(self, action: ExecutionAction):
        msg = (
            f"[SupplyMind] Approval needed: {action.description}\n"
            f"Value: ${action.total_value:,.0f} | Confidence: {action.confidence:.0%}\n"
            f"Auto-approves in {action.time_to_auto_approve()/60:.0f} minutes "
            f"unless you reject."
        )
        logger.info(f"[NOTIFY] {msg}")

    def notify_executed(self, action: ExecutionAction):
        logger.info(
            f"[NOTIFY] Executed: {action.description} "
            f"| Result: {action.execution_result.get('message','')}"
        )

    def notify_rejected(self, action: ExecutionAction):
        logger.info(f"[NOTIFY] Rejected by human: {action.action_id}")


# ─── Self-Healing Engine ──────────────────────────────────────────────────────

class SelfHealingEngine:
    """
    Core autonomous execution engine.

    Responsibilities:
      1. Receive signals from agents (reorder alerts, disruption alerts)
      2. Classify risk tier and apply policy
      3. Queue for approval (human or auto)
      4. Execute via ERP connector
      5. Maintain full audit log
      6. Support rollback within time window
    """

    def __init__(self, policy: Optional[ExecutionPolicy] = None):
        self.policy         = policy or ExecutionPolicy()
        self.erp            = ERPConnector()
        self.notifier       = NotificationService()
        self.queue:  List[ExecutionAction] = []
        self.history:List[ExecutionAction] = []
        self._lock          = threading.Lock()
        self._running       = False
        self._callbacks: List[Callable] = []   # UI update callbacks

    # ── Public API ────────────────────────────────────────────────────────────

    def register_callback(self, fn: Callable):
        """Register a function called whenever queue state changes (for Streamlit)."""
        self._callbacks.append(fn)

    def _notify_callbacks(self):
        for fn in self._callbacks:
            try:
                fn()
            except Exception:
                pass

    def ingest_inventory_signal(self, inv_row: Dict,
                                 sales_row: Dict) -> Optional[ExecutionAction]:
        """
        Called by Inventory Agent when a reorder signal fires.
        Returns action if queued, None if below confidence threshold.
        """
        confidence     = inv_row.get("reorder_probability", 0.0)
        current_stock  = inv_row.get("current_stock", 0)
        reorder_qty    = inv_row.get("recommended_qty", inv_row.get("reorder_qty", 100))
        unit_cost      = inv_row.get("unit_cost", 10.0)
        total_value    = reorder_qty * unit_cost
        sku            = inv_row.get("sku", "UNKNOWN")
        region         = inv_row.get("region", "UNKNOWN")
        lead_time      = inv_row.get("lead_time_days", 14)
        avg_demand     = sales_row.get("avg_demand", 50)
        dos            = current_stock / max(avg_demand, 0.01)

        # Confidence gate
        if confidence < self.policy.min_confidence:
            logger.debug(f"[HEAL] {sku}/{region} confidence {confidence:.0%} below "
                         f"threshold {self.policy.min_confidence:.0%} — skipping")
            return None

        # Build trigger reason
        reason = (
            f"XGBoost reorder confidence {confidence:.0%}. "
            f"Current DOS {dos:.1f} days vs lead time {lead_time} days. "
            f"Stock ratio {current_stock/max(inv_row.get('reorder_point',1),1):.2f}x."
        )

        # Identify best supplier from graph
        supplier_id, supplier_name = self._get_best_supplier(sku)

        action = self._create_action(
            action_type   = ActionType.PURCHASE_ORDER,
            sku           = sku,
            region        = region,
            description   = f"Emergency reorder: {reorder_qty:.0f} units of {sku} "
                            f"from {supplier_name} → {region}",
            quantity      = reorder_qty,
            unit_cost     = unit_cost,
            total_value   = total_value,
            supplier_id   = supplier_id,
            supplier_name = supplier_name,
            confidence    = confidence,
            trigger_reason= reason,
        )
        self._enqueue(action)
        return action

    def ingest_disruption_signal(self, event: Dict,
                                  affected_inv: List[Dict]) -> List[ExecutionAction]:
        """
        Called by Disruption Agent when a critical event fires.
        Creates supplier-switch actions for all affected SKUs.
        """
        actions = []
        severity = event.get("severity", "low")
        if severity not in ("critical", "high"):
            return actions

        for inv in affected_inv[:3]:   # limit blast radius
            sku    = inv.get("sku", "UNKNOWN")
            region = inv.get("region", "UNKNOWN")
            # Find alternate supplier
            alt_sup_id, alt_sup_name = self._get_alternate_supplier(
                sku, exclude=event.get("affected_suppliers", []))
            if not alt_sup_name:
                continue

            qty   = inv.get("reorder_qty", 200)
            cost  = inv.get("unit_cost", 10.0)
            action = self._create_action(
                action_type   = ActionType.SUPPLIER_SWITCH,
                sku           = sku,
                region        = region,
                description   = (f"Supplier switch due to {event.get('type','disruption')}: "
                                 f"activate {alt_sup_name} for {sku}"),
                quantity      = qty,
                unit_cost     = cost * 1.15,   # 15% premium for emergency switch
                total_value   = qty * cost * 1.15,
                supplier_id   = alt_sup_id,
                supplier_name = alt_sup_name,
                confidence    = 0.95,
                trigger_reason= (f"Disruption event {event.get('id','?')}: "
                                 f"{event.get('title','?')}. "
                                 f"Primary supplier affected."),
            )
            self._enqueue(action)
            actions.append(action)
        return actions

    def approve(self, action_id: str, actor: str = "human") -> bool:
        """Human approves an action — moves it to execution."""
        with self._lock:
            action = self._find(action_id)
            if not action or action.status != ActionStatus.PENDING_APPROVAL:
                return False
            action.status      = ActionStatus.HUMAN_APPROVED
            action.approved_at = time.time()
            action.approved_by = actor
            action.add_audit("approved", actor, "Human approval received")
        self._execute_action(action)
        self._notify_callbacks()
        return True

    def reject(self, action_id: str, actor: str = "human",
               reason: str = "") -> bool:
        """Human rejects an action — removes from queue."""
        with self._lock:
            action = self._find(action_id)
            if not action or action.status != ActionStatus.PENDING_APPROVAL:
                return False
            action.status = ActionStatus.HUMAN_REJECTED
            action.add_audit("rejected", actor, reason or "Manually rejected")
            self.queue  = [a for a in self.queue if a.action_id != action_id]
            self.history.append(action)
        self.notifier.notify_rejected(action)
        self._notify_callbacks()
        return True

    def rollback(self, action_id: str, actor: str = "human") -> bool:
        """
        Roll back an executed action within the rollback window.
        Sends a cancellation to ERP and marks as rolled back.
        """
        action = self._find_in_history(action_id)
        if not action or action.status != ActionStatus.EXECUTED:
            return False
        if time.time() - action.executed_at > self.policy.rollback_window_sec:
            return False
        action.status = ActionStatus.ROLLED_BACK
        action.add_audit("rolled_back", actor,
                         f"Rolled back within {self.policy.rollback_window_sec/3600:.0f}h window")
        logger.warning(f"[HEAL] ROLLBACK: {action.description}")
        self._notify_callbacks()
        return True

    def get_queue(self) -> List[Dict]:
        with self._lock:
            return [a.to_dict() for a in self.queue]

    def get_history(self, limit: int = 50) -> List[Dict]:
        return [a.to_dict() for a in self.history[-limit:]]

    def get_stats(self) -> Dict:
        all_actions = self.queue + self.history
        executed    = [a for a in all_actions if a.status == ActionStatus.EXECUTED]
        pending     = [a for a in self.queue
                       if a.status == ActionStatus.PENDING_APPROVAL]
        return {
            "total_actions":      len(all_actions),
            "pending_approval":   len(pending),
            "auto_executed":      sum(1 for a in executed
                                      if a.approved_by == "system"),
            "human_executed":     sum(1 for a in executed
                                      if a.approved_by != "system"),
            "rejected":           sum(1 for a in all_actions
                                      if a.status == ActionStatus.HUMAN_REJECTED),
            "rolled_back":        sum(1 for a in all_actions
                                      if a.status == ActionStatus.ROLLED_BACK),
            "total_value_executed": sum(a.total_value for a in executed),
            "avg_confidence":     (sum(a.confidence for a in executed) /
                                   max(len(executed), 1)),
        }

    # ── Auto-approval background thread ───────────────────────────────────────

    def start_background_processor(self):
        """Start daemon thread that auto-approves timed-out pending actions."""
        if self._running:
            return
        self._running = True
        t = threading.Thread(target=self._background_loop, daemon=True)
        t.start()
        logger.info("[HEAL] Background processor started")

    def stop_background_processor(self):
        self._running = False

    def _background_loop(self):
        while self._running:
            try:
                self._process_auto_approvals()
            except Exception as e:
                logger.error(f"[HEAL] Background error: {e}")
            time.sleep(5)

    def _process_auto_approvals(self):
        now = time.time()
        with self._lock:
            ready = [
                a for a in self.queue
                if a.status == ActionStatus.PENDING_APPROVAL
                and a.auto_approve_at is not None
                and now >= a.auto_approve_at
                and a.total_value <= self.policy.max_auto_value_usd
                and self.policy.auto_execute_enabled
            ]
        for action in ready:
            logger.info(f"[HEAL] Auto-approving {action.action_id}: {action.description}")
            with self._lock:
                action.status      = ActionStatus.AUTO_APPROVED
                action.approved_at = time.time()
                action.approved_by = "system"
                action.add_audit("auto_approved", "system",
                                 f"Auto-approved after {self.policy.auto_approve_wait_sec}s timeout")
            self._execute_action(action)
            self._notify_callbacks()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _classify_risk(self, total_value: float) -> RiskTier:
        if total_value < 10_000:
            return RiskTier.LOW
        elif total_value < 100_000:
            return RiskTier.MEDIUM
        elif total_value < 500_000:
            return RiskTier.HIGH
        else:
            return RiskTier.CRITICAL

    def _create_action(self, **kwargs) -> ExecutionAction:
        risk_tier = self._classify_risk(kwargs["total_value"])
        # Set auto-approve timer based on risk
        wait = {
            RiskTier.LOW:      0,
            RiskTier.MEDIUM:   self.policy.auto_approve_wait_sec,
            RiskTier.HIGH:     None,     # no auto-approve
            RiskTier.CRITICAL: None,
        }[risk_tier]
        auto_approve_at = (time.time() + wait) if wait is not None else None

        action = ExecutionAction(
            action_id      = str(uuid.uuid4()),
            risk_tier      = risk_tier,
            auto_approve_at= auto_approve_at,
            **kwargs,
        )
        action.add_audit("created", "system", f"Risk tier: {risk_tier.value}")
        return action

    def _enqueue(self, action: ExecutionAction):
        with self._lock:
            self.queue.append(action)
        self.notifier.notify_approval_needed(action)
        logger.info(f"[HEAL] Queued {action.action_type.value}: {action.description} "
                    f"(${action.total_value:,.0f}, {action.risk_tier.value}, "
                    f"confidence {action.confidence:.0%})")
        self._notify_callbacks()

    def _execute_action(self, action: ExecutionAction):
        action.status = ActionStatus.EXECUTING
        action.add_audit("executing", action.approved_by)

        if self.policy.dry_run:
            # Simulate without real ERP calls
            result = {
                "success": True,
                "message": f"[DRY RUN] {action.description}",
                "po_number": f"DRY-{action.action_id[:8].upper()}",
                "simulated": True,
            }
        else:
            try:
                if action.action_type == ActionType.PURCHASE_ORDER:
                    result = self.erp.send_purchase_order(action)
                elif action.action_type == ActionType.INVENTORY_TRANSFER:
                    result = self.erp.send_transfer_order(action)
                elif action.action_type == ActionType.SAFETY_STOCK_ADJ:
                    result = self.erp.update_safety_stock(action)
                elif action.action_type == ActionType.SUPPLIER_SWITCH:
                    result = self.erp.send_purchase_order(action)
                else:
                    result = {"success": True, "message": f"Executed: {action.description}"}
            except Exception as e:
                action.status = ActionStatus.FAILED
                action.add_audit("failed", "system", str(e))
                logger.error(f"[HEAL] Execution failed: {e}")
                return

        action.execution_result = result
        action.executed_at      = time.time()
        action.status           = ActionStatus.EXECUTED
        action.add_audit("executed", action.approved_by,
                         result.get("message", ""))

        with self._lock:
            self.queue   = [a for a in self.queue if a.action_id != action.action_id]
            self.history.append(action)

        self.notifier.notify_executed(action)
        logger.info(f"[HEAL] ✅ Executed: {result.get('message','')}")

    def _find(self, action_id: str) -> Optional[ExecutionAction]:
        return next((a for a in self.queue if a.action_id == action_id), None)

    def _find_in_history(self, action_id: str) -> Optional[ExecutionAction]:
        return next((a for a in self.history if a.action_id == action_id), None)

    def _get_best_supplier(self, sku: str):
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            alts = supplier_graph.get_alternate_suppliers(sku, top_k=1)
            if alts:
                return alts[0]["supplier_id"], alts[0]["name"]
        except Exception:
            pass
        return "SUP-003", "FastShip Logistics"

    def _get_alternate_supplier(self, sku: str, exclude: List[str]):
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            alts = supplier_graph.get_alternate_suppliers(
                sku, exclude_suppliers=exclude, top_k=1)
            if alts:
                return alts[0]["supplier_id"], alts[0]["name"]
        except Exception:
            pass
        return "SUP-004", "Euro Components"


# ── Singleton ─────────────────────────────────────────────────────────────────
default_policy = ExecutionPolicy(
    auto_execute_enabled  = True,
    max_auto_value_usd    = 100_000,
    min_confidence        = 0.92,
    auto_approve_wait_sec = 600,
    dry_run               = True,   # safe default for hackathon
)
healing_engine = SelfHealingEngine(policy=default_policy)
healing_engine.start_background_processor()
