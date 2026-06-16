"""
SupplyMind — Supplier Negotiation Agent
========================================
When an alternate supplier is selected, this agent uses Qwen2.5 to draft
a professional RFQ (Request for Quotation) email with exact quantities,
specs, lead times, and commercial terms — ready for 1-click sending.

This closes the full loop:
  Disruption detected → alternate supplier identified → RFQ drafted → sent

Features:
  - Context-aware drafting (uses disruption reason, urgency, quantities)
  - Tone control: urgent / standard / long-term-partnership
  - Multi-supplier batch RFQ
  - Email history and thread tracking
  - Simulated send with SMTP support when configured
"""
import os
import sys
import time
import uuid
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.llm_client import llm_client, LLMResponse


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class RFQContext:
    """All context needed to draft an RFQ email."""
    sku:              str
    sku_description:  str
    quantity_needed:  float
    unit_of_measure:  str = "units"
    required_by_date: str = ""
    urgency:          str = "standard"    # "urgent" | "standard" | "partnership"
    disruption_reason:str = ""
    current_supplier: str = ""
    budget_ceiling:   Optional[float] = None
    quality_specs:    str = ""
    incoterms:        str = "CIF"
    payment_terms:    str = "Net 30"
    company_name:     str = "SupplyMind Corp"
    buyer_name:       str = "Supply Chain Operations"
    buyer_email:      str = "procurement@supplymind.ai"


@dataclass
class RFQEmail:
    """A drafted RFQ email ready for review and sending."""
    rfq_id:       str
    supplier_id:  str
    supplier_name:str
    supplier_email:str
    subject:      str
    body:         str
    context:      RFQContext
    status:       str = "draft"          # "draft" | "sent" | "responded"
    created_at:   float = field(default_factory=time.time)
    sent_at:      Optional[float] = None
    tokens_used:  int = 0
    latency_ms:   float = 0.0

    def to_dict(self) -> Dict:
        return {
            "rfq_id":        self.rfq_id,
            "supplier_id":   self.supplier_id,
            "supplier_name": self.supplier_name,
            "supplier_email":self.supplier_email,
            "subject":       self.subject,
            "body":          self.body,
            "status":        self.status,
            "created_at":    self.created_at,
            "sent_at":       self.sent_at,
            "tokens_used":   self.tokens_used,
            "latency_ms":    self.latency_ms,
            "urgency":       self.context.urgency,
            "sku":           self.context.sku,
            "quantity":      self.context.quantity_needed,
        }


# ─── Supplier contact registry ────────────────────────────────────────────────

SUPPLIER_CONTACTS = {
    "SUP-001": {"email": "sales@acme-electronics.com",   "contact": "James Chen",    "country": "China"},
    "SUP-002": {"email": "rfq@globalparts.com.tw",       "contact": "Linda Wang",    "country": "Taiwan"},
    "SUP-003": {"email": "operations@fastship.com",      "contact": "Mike Davis",    "country": "USA"},
    "SUP-004": {"email": "procurement@eurocomponents.de","contact": "Klaus Mueller", "country": "Germany"},
    "SUP-005": {"email": "supply@pacificmfg.co.jp",      "contact": "Yuki Tanaka",   "country": "Japan"},
    "SUP-006": {"email": "sales@deltachemicals.in",      "contact": "Raj Patel",     "country": "India"},
    "SUP-007": {"email": "orders@metropack.com",         "contact": "Sarah Johnson", "country": "USA"},
    "SUP-008": {"email": "info@atlasraw.com.br",         "contact": "Carlos Silva",  "country": "Brazil"},
    "SUP-009": {"email": "export@northstar-vn.com",      "contact": "Nguyen Minh",   "country": "Vietnam"},
    "SUP-010": {"email": "rfq@qualityfoods-mx.com",      "contact": "Maria Garcia",  "country": "Mexico"},
    "SUP-011": {"email": "sales@omegasemi.co.kr",        "contact": "Kim Ji-ho",     "country": "South Korea"},
    "SUP-012": {"email": "export@sunrise-elec.cn",       "contact": "Wang Fang",     "country": "China"},
}

SKU_DESCRIPTIONS = {
    "SKU-ELEC-001": "Electronic control modules (PCB assemblies, IPC Class 2)",
    "SKU-ELEC-002": "Power supply units 12V DC, 5A rated",
    "SKU-ELEC-003": "Microcontroller development boards (ARM Cortex-M4)",
    "SKU-MECH-001": "Precision machined aluminum housings, anodized",
    "SKU-MECH-002": "Stainless steel mounting brackets, Grade 304",
    "SKU-CHEM-001": "Industrial solvent blend, ISO 9001 certified",
    "SKU-CHEM-002": "Flux compound for electronics assembly",
    "SKU-PACK-001": "Custom corrugated packaging, double-wall",
    "SKU-PACK-002": "Anti-static bubble wrap rolls, 1m width",
    "SKU-FOOD-001": "Food-grade packaging film, FDA compliant",
}


# ─── Negotiation Agent ────────────────────────────────────────────────────────

class NegotiationAgent:
    """
    LLM-powered RFQ drafting and supplier negotiation agent.
    Uses Qwen2.5 for email generation — concise, professional, context-aware.
    """

    def __init__(self):
        self.drafts:  List[RFQEmail] = []
        self.history: List[RFQEmail] = []

    # ── Core: Draft single RFQ ────────────────────────────────────────────────

    def draft_rfq(self, supplier_id: str, context: RFQContext,
                   supplier_override: Optional[Dict] = None) -> RFQEmail:
        """Draft a single RFQ email for a supplier."""
        sup_info = supplier_override or SUPPLIER_CONTACTS.get(supplier_id, {})
        sup_name    = sup_info.get("name", f"Supplier {supplier_id}")
        sup_email   = sup_info.get("email", f"rfq@{supplier_id.lower()}.com")
        sup_contact = sup_info.get("contact", "Procurement Team")
        sup_country = sup_info.get("country", "")

        # Get supplier name from graph if available
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            sup_data = supplier_graph.suppliers.get(supplier_id, {})
            if sup_data:
                sup_name    = sup_data.get("name", sup_name)
                sup_country = sup_data.get("country", sup_country)
        except Exception:
            pass

        sku_desc = (context.sku_description or
                    SKU_DESCRIPTIONS.get(context.sku, context.sku))

        # Build prompt
        system = self._system_prompt(context.urgency)
        user   = self._user_prompt(context, sup_name, sup_contact,
                                    sup_country, sku_desc)

        t0   = time.time()
        resp = llm_client.chat(
            [{"role":"system","content":system},
             {"role":"user","content":user}],
            model_role="recommender",
        )
        latency = (time.time() - t0) * 1000

        # Parse subject + body from response
        subject, body = self._parse_email(resp.content, context, sup_name)

        rfq = RFQEmail(
            rfq_id       = f"RFQ-{uuid.uuid4().hex[:8].upper()}",
            supplier_id  = supplier_id,
            supplier_name= sup_name,
            supplier_email=sup_email,
            subject      = subject,
            body         = body,
            context      = context,
            status       = "draft",
            tokens_used  = resp.total_tokens,
            latency_ms   = round(latency, 1),
        )
        self.drafts.append(rfq)
        logger.info(f"[NEG] Drafted RFQ {rfq.rfq_id} for {sup_name} "
                    f"({resp.total_tokens} tokens, {latency:.0f}ms)")
        return rfq

    def draft_batch(self, supplier_ids: List[str],
                     context: RFQContext) -> List[RFQEmail]:
        """Draft RFQs for multiple suppliers simultaneously (batch sourcing)."""
        rfqs = []
        for sup_id in supplier_ids:
            # Vary tone slightly per supplier
            ctx = RFQContext(**{**context.__dict__})
            rfq = self.draft_rfq(sup_id, ctx)
            rfqs.append(rfq)
        logger.info(f"[NEG] Batch: drafted {len(rfqs)} RFQs")
        return rfqs

    def draft_from_disruption(self, disruption_event: Dict,
                               inv_row: Dict,
                               alternate_suppliers: List[Dict]) -> List[RFQEmail]:
        """
        Auto-draft RFQs triggered by a disruption event.
        Called by the orchestrator when disruption + reorder signals align.
        """
        sku    = inv_row.get("sku", "UNKNOWN")
        qty    = inv_row.get("recommended_qty", inv_row.get("reorder_qty", 500))
        cost   = inv_row.get("unit_cost", 10.0)
        context = RFQContext(
            sku              = sku,
            sku_description  = SKU_DESCRIPTIONS.get(sku, sku),
            quantity_needed  = qty,
            urgency          = "urgent" if disruption_event.get("severity") == "critical" else "standard",
            disruption_reason= (f"{disruption_event.get('type','disruption').replace('_',' ').title()}: "
                                f"{disruption_event.get('title','')}"),
            current_supplier = ", ".join(disruption_event.get("affected_suppliers",[])),
            budget_ceiling   = qty * cost * 1.25,
            required_by_date = "ASAP — within lead time",
        )
        sup_ids = [s["supplier_id"] for s in alternate_suppliers[:3]]
        return self.draft_batch(sup_ids, context)

    # ── Send ──────────────────────────────────────────────────────────────────

    def send(self, rfq_id: str, dry_run: bool = True) -> Dict:
        """Send a drafted RFQ. dry_run=True logs only; False uses SMTP."""
        rfq = next((r for r in self.drafts if r.rfq_id == rfq_id), None)
        if not rfq:
            return {"success": False, "error": "RFQ not found"}

        if dry_run:
            rfq.status  = "sent"
            rfq.sent_at = time.time()
            self.drafts  = [r for r in self.drafts if r.rfq_id != rfq_id]
            self.history.append(rfq)
            logger.info(f"[NEG] [DRY RUN] Sent {rfq.rfq_id} to {rfq.supplier_email}")
            return {
                "success":  True,
                "rfq_id":   rfq_id,
                "to":       rfq.supplier_email,
                "subject":  rfq.subject,
                "message":  f"[DRY RUN] Email queued for {rfq.supplier_name}",
                "dry_run":  True,
            }

        # Real SMTP send
        try:
            smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
            smtp_port = int(os.environ.get("SMTP_PORT", 587))
            smtp_user = os.environ.get("SMTP_USER", "")
            smtp_pass = os.environ.get("SMTP_PASS", "")

            msg = MIMEMultipart("alternative")
            msg["Subject"] = rfq.subject
            msg["From"]    = rfq.context.buyer_email
            msg["To"]      = rfq.supplier_email
            msg.attach(MIMEText(rfq.body, "plain"))

            with smtplib.SMTP(smtp_host, smtp_port) as server:
                server.starttls()
                if smtp_user:
                    server.login(smtp_user, smtp_pass)
                server.sendmail(rfq.context.buyer_email,
                                rfq.supplier_email, msg.as_string())

            rfq.status  = "sent"
            rfq.sent_at = time.time()
            self.drafts  = [r for r in self.drafts if r.rfq_id != rfq_id]
            self.history.append(rfq)
            return {"success": True, "rfq_id": rfq_id,
                    "message": f"Email sent to {rfq.supplier_email}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def send_all(self, dry_run: bool = True) -> List[Dict]:
        """Send all pending draft RFQs."""
        return [self.send(r.rfq_id, dry_run) for r in list(self.drafts)]

    # ── Getters ───────────────────────────────────────────────────────────────

    def get_drafts(self) -> List[Dict]:
        return [r.to_dict() for r in self.drafts]

    def get_history(self, limit: int = 20) -> List[Dict]:
        return [r.to_dict() for r in self.history[-limit:]]

    def get_rfq(self, rfq_id: str) -> Optional[RFQEmail]:
        return (next((r for r in self.drafts if r.rfq_id == rfq_id), None) or
                next((r for r in self.history if r.rfq_id == rfq_id), None))

    # ── Prompt builders ───────────────────────────────────────────────────────

    def _system_prompt(self, urgency: str) -> str:
        tone = {
            "urgent":      "Write with urgency and precision. Make the timeline critical clear. Professional but direct.",
            "standard":    "Write professionally and courteously. Balance assertiveness with relationship-building.",
            "partnership": "Write warmly, emphasizing long-term partnership potential alongside the immediate need.",
        }.get(urgency, "Write professionally.")
        return (
            "You are a senior supply chain procurement professional drafting supplier RFQ emails. "
            f"{tone} "
            "Structure the email with: Subject line (start with 'Subject:'), greeting, "
            "context/reason for inquiry, specific requirements (quantity, specs, timeline), "
            "commercial terms requested, response deadline, and professional close. "
            "Use exact numbers. Keep total length under 350 words. "
            "Output ONLY the email — subject line first, then blank line, then body. "
            "No preamble, no explanation outside the email itself."
        )

    def _user_prompt(self, ctx: RFQContext, sup_name: str,
                      sup_contact: str, sup_country: str, sku_desc: str) -> str:
        urgency_str = {
            "urgent":      "URGENT — immediate response required within 24 hours",
            "standard":    "standard sourcing inquiry — response requested within 3 business days",
            "partnership": "strategic sourcing inquiry — open to long-term framework agreement",
        }.get(ctx.urgency, "standard inquiry")

        disruption = (f"\nBackground: {ctx.disruption_reason}. Our primary supplier is currently "
                      f"unable to fulfil orders ({ctx.current_supplier}), requiring immediate alternate sourcing."
                      if ctx.disruption_reason else "")

        budget = (f"\nBudget ceiling: ${ctx.budget_ceiling:,.0f} total for this order."
                  if ctx.budget_ceiling else "")

        return f"""Draft an RFQ email for the following:

Supplier: {sup_name} ({sup_country})
Contact:  {sup_contact}
Nature:   {urgency_str}

Product:  {sku_desc} ({ctx.sku})
Quantity: {ctx.quantity_needed:,.0f} {ctx.unit_of_measure}
Required: {ctx.required_by_date or 'As soon as possible'}
Incoterms:{ctx.incoterms}
Payment:  {ctx.payment_terms}
{disruption}
{budget}
Quality:  {ctx.quality_specs or 'Standard commercial quality, COA required'}

From:     {ctx.buyer_name}, {ctx.company_name}
Reply to: {ctx.buyer_email}

Write the complete email now:"""

    def _parse_email(self, raw: str, ctx: RFQContext,
                      sup_name: str) -> tuple:
        """Extract subject and body from LLM output."""
        lines = raw.strip().splitlines()
        subject = ""
        body_lines = []
        for i, line in enumerate(lines):
            if line.lower().startswith("subject:"):
                subject = line[8:].strip()
                body_lines = lines[i+1:]
                break
        if not subject:
            urgency_prefix = {"urgent":"URGENT RFQ","standard":"RFQ","partnership":"Strategic RFQ"}.get(ctx.urgency,"RFQ")
            subject = f"{urgency_prefix}: {ctx.sku} — {ctx.quantity_needed:,.0f} units required"
            body_lines = lines

        # Clean up blank leading lines in body
        while body_lines and not body_lines[0].strip():
            body_lines = body_lines[1:]

        body = "\n".join(body_lines)
        if not body.strip():
            body = raw.strip()

        return subject, body


# ─── Singleton ────────────────────────────────────────────────────────────────
negotiation_agent = NegotiationAgent()
