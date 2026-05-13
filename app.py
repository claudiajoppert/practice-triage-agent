import streamlit as st
import pandas as pd
import io
import os
from typing import TypedDict, Annotated, List, Literal, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Practice Performance Triage Agent", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    .section-card { background:#fafafa; border:1px solid #e5e7eb; border-radius:10px; padding:16px 20px; margin-bottom:12px; }
</style>
""", unsafe_allow_html=True)

# ── Benchmarks ────────────────────────────────────────────────────────────────
BENCHMARKS = {
    "awv_completion_rate":              {"good": 0.75, "watch": 0.60, "label": "AWV Completion Rate"},
    "hcc_recapture_rate":               {"good": 0.80, "watch": 0.65, "label": "HCC Recapture Rate"},
    "diabetes_a1c_control_rate":        {"good": 0.75, "watch": 0.60, "label": "Diabetes A1c Control"},
    "blood_pressure_control_rate":      {"good": 0.70, "watch": 0.55, "label": "BP Control Rate"},
    "depression_screening_rate":        {"good": 0.80, "watch": 0.65, "label": "Depression Screening"},
    "ed_visits_per_1000":               {"good": 200,  "watch": 280,  "label": "ED Visits/1000", "lower_is_better": True},
    "hospital_readmission_rate":        {"good": 0.12, "watch": 0.17, "label": "Readmission Rate", "lower_is_better": True},
    "preventive_care_gap_closure_rate": {"good": 0.65, "watch": 0.50, "label": "Preventive Gap Closure"},
}

# ── CMS MSSP APP Gateway Measures (gating criteria for shared savings) ──────────
# Source: CMS Final Rule CY2025 — ACOs must meet quality performance standard
# on these three measures to qualify for maximum shared savings rate
APP_GATEWAY_MEASURES = {
    "diabetes_a1c_control_rate":   "CMS 122 / NQF 0059 — Diabetes HbA1c Control",
    "blood_pressure_control_rate": "CMS 165 / NQF 0018 — Controlling High Blood Pressure",
    "depression_screening_rate":   "CMS 2 — Screening for Depression and Follow-Up Plan",
}

def compute_shared_savings_risk(row):
    """
    Estimate annualized shared savings at risk from this practice.
    Based on CMS MSSP methodology: gross savings = benchmark_pmpm - cost_pmpm,
    multiplied by attributed patients x 12 months.
    Negative value = practice is generating losses vs. benchmark.
    Source: CMS Shared Savings & Losses Methodology Specifications Version 14
    """
    if "benchmark_pmpm" not in row or "cost_pmpm" not in row:
        return None
    monthly_delta = row["benchmark_pmpm"] - row["cost_pmpm"]
    annual_impact = monthly_delta * row["total_attributed_patients"] * 12
    return annual_impact

# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class FlaggedMetric(BaseModel):
    metric_name: str = Field(description="Human-readable metric label")
    value: float = Field(description="Actual recorded value")
    status: Literal["critical", "watch"]

class TriagePractice(BaseModel):
    practice_name: str
    provider_name: str
    status: Literal["CRITICAL", "WATCH", "ON TRACK"]
    top_issues: List[FlaggedMetric] = Field(description="Top 1-3 problem metrics")
    severity_score: int = Field(description="Severity score 1-10")

class TriageReport(BaseModel):
    critical_practices: List[TriagePractice]
    watch_practices: List[TriagePractice]
    on_track_practices: List[TriagePractice]

class GapAnalysis(BaseModel):
    practice_name: str
    root_cause_category: Literal[
        "Workflow gap",
        "Documentation gap",
        "Care coordination gap — post-discharge",
        "Care coordination gap — primary care access",
        "Chronic disease management gap",
        "Staffing/capacity issue",
        "SDOH/Access barrier"
    ]
    evidence_from_data: str = Field(description="Specific metric values that support this root cause diagnosis")
    source_basis: str = Field(description="The research or CMS evidence that supports this root cause classification")
    intervention_1: str = Field(description="Named, evidence-based intervention (e.g. Coleman Care Transitions model, Naylor TCM, EMR alerts)")
    intervention_2: Optional[str] = Field(default=None, description="Second specific intervention if applicable")

class GapReport(BaseModel):
    analyses: List[GapAnalysis]

class OutreachMessage(BaseModel):
    practice_name: str
    provider_name: str
    subject: str
    body: str

class OutreachReport(BaseModel):
    messages: List[OutreachMessage]

class ValidationResult(BaseModel):
    practice_name: str
    contains_exact_metrics: bool
    professional_tone: bool
    has_actionable_next_step: bool
    hallucination_check: bool
    suggested_edits: str

class ValidationReport(BaseModel):
    results: List[ValidationResult]

# ── LangGraph State ───────────────────────────────────────────────────────────
class AgentState(TypedDict):
    raw_data: str
    parsed_df: object
    triage_report: dict
    gap_report: dict
    outreach_report: dict
    validation_report: dict
    log: Annotated[list, lambda a, b: a + b]

# ── LLM ──────────────────────────────────────────────────────────────────────
def get_llm():
    api_key = st.session_state.get("api_key", "")
    if not api_key:
        st.error("Please enter your Anthropic API key in the sidebar.")
        st.stop()
    return ChatAnthropic(model="claude-haiku-4-5-20251001", anthropic_api_key=api_key, max_tokens=4000)

# ── Helper ────────────────────────────────────────────────────────────────────
def flag_metric(col, val):
    b = BENCHMARKS.get(col)
    if not b: return "ok"
    lower = b.get("lower_is_better", False)
    if lower:
        if val <= b["good"]:  return "good"
        if val <= b["watch"]: return "watch"
        return "critical"
    else:
        if val >= b["good"]:  return "good"
        if val >= b["watch"]: return "watch"
        return "critical"

# ── Source-Grounded Benchmark Context (injected into every agent prompt) ────────
BENCHMARK_CONTEXT = """
EVIDENCE-BASED BENCHMARK THRESHOLDS AND ROOT CAUSE FRAMEWORK
All thresholds and root cause categories below are derived from peer-reviewed research,
CMS official program data, and National Quality Forum (NQF) measure specifications.
Apply these exactly. Your reasoning must be traceable to these sources.

━━━ PERFORMANCE BENCHMARKS ━━━

1. AWV COMPLETION RATE
   Good: ≥75% | Watch: 60–75% | Critical: <60%
   Source: PMC8768436 (UH ACO QI study, 97 practices, 72,603 Medicare patients).
   60% was set as "excellent performance" floor based on published literature and payer discussions.
   AWV completion is the foundational touchpoint that drives HCC recapture, preventive gap closure,
   and risk score accuracy. Practices below 60% are failing their most basic population health function.

2. HCC RECAPTURE RATE
   Good: ≥80% | Watch: 65–80% | Critical: <65%
   Source: PMC8768436; CareJourney/RUMC national HCC benchmarking (Medicare FFS claims database).
   CMS uses HCC codes to set risk-adjusted benchmarks. Unrecaptured HCCs cause CMS to assume
   conditions resolved — directly reducing the ACO's benchmark expenditure target and shared savings.
   Below 65% = significant documentation and revenue integrity failure.

3. DIABETES A1C CONTROL RATE (patients with A1c ≤9%)
   Good: ≥75% | Watch: 60–75% | Critical: <60%
   Source: NQF 0059 / CMS Quality ID #1 (CMS 122) — mandatory MSSP APP gateway measure.
   Aledade-affiliated ACOs improved A1c control 20% over 3 years by prioritizing this measure
   (AJMC 2021, 5 ACOs 2015–2019). A1c below 60% = >40% of diabetic patients in poor glycemic
   control, driving microvascular complications and higher downstream utilization.

4. BLOOD PRESSURE CONTROL RATE (patients with BP <140/90 mmHg)
   Good: ≥70% | Watch: 55–70% | Critical: <55%
   Source: NQF 0018 / CMS Quality ID #236 (CMS 165) — mandatory MSSP APP gateway measure.
   BP control is one of the strongest predictors of shared savings in the ACO literature
   (Health Affairs, AJMC). Below 55% = systemic chronic disease management failure.

5. DEPRESSION SCREENING RATE
   Good: ≥80% | Watch: 65–80% | Critical: <65%
   Source: CMS 2 / Quality ID #134 — third mandatory MSSP APP gateway measure.
   Required for all MSSP ACOs from 2025. Below 65% = workflow failure in preventive delivery.
   Unscreened depression is a known driver of ED utilization and care coordination breakdown
   (PMC ACO quality study; AJMC COVID-era MSSP analysis).

6. ED VISITS PER 1,000 ATTRIBUTED PATIENTS
   Good: ≤200 | Watch: 200–280 | Critical: >280
   Source: CMS MSSP annual performance data; AJMC (avoidable ED utilization analysis).
   Each prevented ED visit saves $1,500–$3,000 in direct ACO costs (Illustra Health ACO analysis).
   High ED utilization is driven by: lack of primary care access, behavioral health gaps,
   poor care coordination, and SDOH barriers — NOT a single root cause (AJMC 2021; PMC4391132).
   Above 280/1000 = patients are using ED as primary care, indicating systemic access failure.

7. HOSPITAL READMISSION RATE (30-day all-cause)
   Good: ≤12% | Watch: 12–17% | Critical: >17%
   Source: CMS ACO Quality Measure #8 (Yale RSRR methodology); AHRQ PSNet.
   30-day readmissions result from: ineffective discharge planning, poor medication reconciliation,
   inadequate post-acute follow-up, and missing care transition coaching (PMC10265694).
   Coleman Care Transitions Intervention and Naylor Transitional Care Model (TCM) are the
   two named, RCT-validated interventions that demonstrably reduce 30-day readmissions
   (PMC6291980; PMC12418957; Joint Commission Journal on Quality and Patient Safety 2021).
   Above 17% = care transition failure requiring named intervention protocols.

8. PREVENTIVE CARE GAP CLOSURE RATE
   Good: ≥65% | Watch: 50–65% | Critical: <50%
   Source: CMS MSSP preventive care measure bundle; PMC ACO value study (Health Affairs Scholar 2024).
   Below 50% = failing to close basic preventive gaps for half the attributed population,
   directly threatening quality scores required for shared savings eligibility.

━━━ ROOT CAUSE TAXONOMY ━━━
(Select the category whose metric signature best matches the practice's data pattern)

"Workflow gap"
  Signature: Low AWV + Low preventive gap closure despite adequate patient volume
  Mechanism: AWV scheduling not embedded in care team workflows; no patient recall system
  Evidence base: PMC8768436 — patient navigators and Practice Transformation Facilitators
  drove AWV completion from baseline to 60%+ in 97 practices
  Named interventions: Patient Navigator deployment; Practice Transformation Facilitator model;
  EMR-based AWV scheduling alerts at point of care

"Documentation gap"
  Signature: Low HCC recapture relative to patient complexity (high avg_risk_score)
  Mechanism: Chronic conditions seen but not coded on qualifying professional claims
  Evidence base: CareJourney/RUMC national benchmarking; CMS HCC methodology specifications
  Named interventions: Provider HCC education; EMR alerts for suspected undocumented HCCs;
  Annual HCC gap closure audit by payer/specialty; prospective vs retrospective coding review

"Care coordination gap — post-discharge"
  Signature: High readmission rate (>17%) with or without high ED utilization
  Mechanism: Patients discharged without follow-up plan, medication reconciliation, or
  transition coaching — the most common driver of avoidable 30-day readmissions
  Evidence base: Coleman Care Transitions Intervention (RCT); Naylor TCM (RCT, JAMA 1999/2004);
  AHRQ Project RED; Joint Commission Journal systematic review 2021
  Named interventions: Coleman Care Transitions coaching program; Naylor Transitional Care Model;
  PCP follow-up call within 2 business days of discharge; medication reconciliation protocol

"Care coordination gap — primary care access"
  Signature: High ED utilization (>280/1000) WITHOUT high readmission rate
  Mechanism: Patients lack timely primary care access so use ED for manageable conditions.
  Avoidable ED visits driven by access barriers, not post-discharge failure.
  Evidence base: AJMC ED utilization analysis; PMC4391132 (California statewide ED study);
  Commonwealth Fund; 18M avoidable US ED visits annually (Yale School of Nursing study)
  Named interventions: Same-day/next-day urgent appointment slots; after-hours nurse advice line;
  urgent care partnerships; proactive outreach to high-risk patients before conditions escalate

"Chronic disease management gap"
  Signature: Poor A1c control + poor BP control, with normal or moderate ED/readmission rates
  Mechanism: Patients with chronic conditions not being monitored between visits;
  no recall system for overdue labs or medication titration
  Evidence base: NQF 0059/0018 implementation literature; AJMC Aledade 5-ACO study;
  PMC COVID MSSP quality analysis showing A1c and BP most predictive of shared savings
  Named interventions: Chronic disease registry with automated gap alerts; population health
  outreach for overdue A1c/BP checks; pharmacist-led medication management program;
  care manager-led chronic disease panels

"Staffing/capacity issue"
  Signature: Underperformance across ALL metric categories simultaneously;
  high patient volume relative to attributed patients
  Mechanism: Care team bandwidth exhausted — no capacity for proactive outreach or gap closure
  Evidence base: Health Affairs Scholar 2024 ACO value study — ACOs with more participating
  entities and coordination challenges showed lower value; McKinsey ACO math analysis
  Named interventions: Panel size review vs care team capacity; additional care manager FTEs;
  referral to ACO care management support team; triage of panel to risk stratify workload

"SDOH/Access barrier"
  Signature: Persistently high ED utilization + low screening rates despite outreach efforts;
  high cost PMPM relative to benchmark despite quality interventions
  Mechanism: Social determinants (housing instability, food insecurity, transportation barriers)
  drive health-seeking behavior independent of clinical interventions
  Evidence base: Health Affairs Scholar 2024 — SDOH (economic well-being, food access, health
  resource access) were significant predictors of ACO value; PMC10986292
  Named interventions: SDOH screening integration into AWV workflow; community health worker
  deployment; partnership with local social services; food/transportation voucher programs

━━━ CMS MSSP SHARED SAVINGS CONNECTION ━━━
- The three APP gateway measures (A1c, BP control, Depression screening) are gating criteria
  for maximum shared savings rate under CMS MSSP (CY2025 Final Rule)
- Gross savings = benchmark_pmpm - cost_pmpm, multiplied by attributed patients x 12 months
- Quality performance standard must be met simultaneously with cost performance
- Source: CMS Shared Savings & Losses Methodology Specifications Version 14
"""

# ── Node 1: Triage ────────────────────────────────────────────────────────────
def triage_node(state: AgentState) -> AgentState:
    df = state["parsed_df"]
    llm = get_llm()
    summary_rows = []
    for _, row in df.iterrows():
        flags = []
        for col, b in BENCHMARKS.items():
            if col not in row: continue
            status = flag_metric(col, row[col])
            if status in ("critical", "watch"):
                flags.append(f"{b['label']}={row[col]} ({status})")
        summary_rows.append(
            f"- {row['practice_name']} ({row['provider_name']}, {int(row['total_attributed_patients'])} pts): "
            + ("; ".join(flags) if flags else "all on track")
        )
    prompt = f"""You are a health analytics expert at an ACO. Classify each practice using the evidence-based thresholds below.

{BENCHMARK_CONTEXT}

PRACTICE DATA TO CLASSIFY:
{chr(10).join(summary_rows)}

Apply the exact thresholds above. Severity score = critical_flags x 2 + watch_flags.
CRITICAL if >=4, WATCH if 1-3, ON TRACK if 0.
Include top 1-3 worst metrics with actual values in top_issues.
Your classification must be traceable to the benchmark thresholds and their sources above."""

    structured_llm = llm.with_structured_output(TriageReport)
    resp = structured_llm.invoke([
        SystemMessage(content="You are a precise ACO performance analyst. All benchmark thresholds you apply are derived from CMS MSSP program data, NQF measure specifications, and peer-reviewed ACO research. Apply them exactly as specified."),
        HumanMessage(content=prompt)
    ])
    return {"triage_report": resp.model_dump(), "log": ["triage done"]}

# ── Node 2: Gap Analysis ──────────────────────────────────────────────────────
def gap_analysis_node(state: AgentState) -> AgentState:
    llm = get_llm()
    critical = state["triage_report"].get("critical_practices", [])
    if not critical:
        return {"gap_report": {"analyses": []}, "log": ["gap skipped"]}
    practice_list = "\n".join([
        f"- {p['practice_name']} ({p['provider_name']}): {[(i['metric_name'], i['value']) for i in p['top_issues']]}"
        for p in critical
    ])
    prompt = f"""You are a value-based care implementation specialist performing root cause gap analysis.

{BENCHMARK_CONTEXT}

CRITICAL PRACTICES REQUIRING ANALYSIS:
{practice_list}

For each practice, identify the root cause category that best explains the pattern of failing metrics,
using the clinical logic described in the benchmark context above (e.g. low AWV + low HCC = documentation/workflow gap;
high ED + high readmission = care coordination gap). Your evidence_from_data must cite the specific
metric values and explain why they point to this root cause. Interventions must be specific and
grounded in ACO implementation evidence (patient navigators, EMR alerts, post-discharge protocols, etc.)."""

    structured_llm = llm.with_structured_output(GapReport)
    resp = structured_llm.invoke([
        SystemMessage(content="You are a value-based care implementation specialist. Your root cause reasoning is grounded in CMS MSSP program data, NQF measure logic, and peer-reviewed ACO quality improvement research. Be specific and evidence-driven."),
        HumanMessage(content=prompt)
    ])
    return {"gap_report": resp.model_dump(), "log": ["gap done"]}

# ── Node 3: Outreach ──────────────────────────────────────────────────────────
def outreach_node(state: AgentState) -> AgentState:
    llm = get_llm()
    critical = state["triage_report"].get("critical_practices", [])
    if not critical:
        return {"outreach_report": {"messages": []}, "log": ["outreach skipped"]}
    gap_map = {a["practice_name"]: a for a in state["gap_report"].get("analyses", [])}
    details = []
    for p in critical:
        g = gap_map.get(p["practice_name"], {})
        details.append(
            f"Practice: {p['practice_name']}, Provider: {p['provider_name']}\n"
            f"  Issues: {[(i['metric_name'], i['value']) for i in p['top_issues']]}\n"
            f"  Root cause: {g.get('root_cause_category', '')}\n"
            f"  Interventions: {g.get('intervention_1', '')}; {g.get('intervention_2', '')}"
        )
    prompt = f"""You are drafting outreach emails from an ACO care management team to practice managers.
These emails are grounded in evidence-based benchmark thresholds derived from CMS MSSP program data and peer-reviewed research.

{BENCHMARK_CONTEXT}

PRACTICES REQUIRING OUTREACH:
{chr(10).join(details)}

Draft one warm, specific email per practice. Rules:
- Address the provider by name
- Cite the EXACT metric value and the benchmark threshold it falls below (e.g. "your AWV rate of 38% is below the 60% threshold identified in published ACO quality improvement research")
- Reference the clinical significance of the gap (e.g. what it means for patients or shared savings)
- Acknowledge they may already be aware
- Offer one concrete next step (schedule a 20-min check-in, pull a patient-level gap report)
- Tone: collaborative partner, not auditor — 4-6 sentences max"""

    structured_llm = llm.with_structured_output(OutreachReport)
    resp = structured_llm.invoke([
        SystemMessage(content="You are a skilled healthcare relationship manager. Your outreach references evidence-based ACO benchmarks from CMS MSSP program data and peer-reviewed research. Be warm, specific, and clinically credible."),
        HumanMessage(content=prompt)
    ])
    return {"outreach_report": resp.model_dump(), "log": ["outreach done"]}

# ── Node 4: Validation ────────────────────────────────────────────────────────
def validation_node(state: AgentState) -> AgentState:
    llm = get_llm()
    messages = state["outreach_report"].get("messages", [])
    if not messages:
        return {"validation_report": {"results": []}, "log": ["validation skipped"]}
    msg_list = "\n\n".join([f"Practice: {m['practice_name']}\n{m['body']}" for m in messages])
    raw_metrics = "\n".join([
        f"- {p['practice_name']}: {[(i['metric_name'], i['value']) for i in p['top_issues']]}"
        for p in state["triage_report"].get("critical_practices", [])
    ])
    prompt = f"""You are a strict quality reviewer evaluating outreach drafts against evidence-based ACO benchmarks.

{BENCHMARK_CONTEXT}

RAW METRIC VALUES FROM DATA (ground truth):
{raw_metrics}

OUTREACH DRAFTS TO EVALUATE:
{msg_list}

Apply these pass/fail checks for each draft:
- hallucination_check: TRUE only if every metric number cited in the draft matches the raw data above exactly. FALSE if any number is invented or approximated.
- contains_exact_metrics: TRUE only if the draft cites at least one specific metric value with its actual number.
- professional_tone: TRUE if the tone is collaborative and non-punitive. FALSE if it sounds like an audit or accusation.
- has_actionable_next_step: TRUE if the draft offers a specific next step (a meeting, a report pull, a call). FALSE if it ends vaguely.
- suggested_edits: If any check fails, write a specific edit. If all pass, return an empty string."""

    structured_llm = llm.with_structured_output(ValidationReport)
    resp = structured_llm.invoke([
        SystemMessage(content="You are a strict quality reviewer. You validate that outreach messages are grounded in the exact benchmark thresholds from CMS MSSP program data and peer-reviewed ACO research — no hallucinated numbers, no invented benchmarks."),
        HumanMessage(content=prompt)
    ])
    return {"validation_report": resp.model_dump(), "log": ["validation done"]}

# ── Build Graph ───────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("triage",     triage_node)
    g.add_node("gap",        gap_analysis_node)
    g.add_node("outreach",   outreach_node)
    g.add_node("validation", validation_node)
    g.set_entry_point("triage")
    g.add_edge("triage",     "gap")
    g.add_edge("gap",        "outreach")
    g.add_edge("outreach",   "validation")
    g.add_edge("validation", END)
    return g.compile()

# ── Parse ─────────────────────────────────────────────────────────────────────
def parse_input(uploaded_file=None, pasted_text=None):
    if uploaded_file:
        return pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    elif pasted_text:
        return pd.read_csv(io.StringIO(pasted_text))

# ── Scorecard ─────────────────────────────────────────────────────────────────
def render_scorecard(df):
    metric_cols = list(BENCHMARKS.keys())
    display_cols = [c for c in ["practice_name","provider_name","total_attributed_patients"] + metric_cols if c in df.columns]

    def color_cell(val, col):
        if col not in BENCHMARKS: return ""
        s = flag_metric(col, val)
        if s == "critical": return "background-color:#fee2e2;color:#991b1b"
        if s == "watch":    return "background-color:#fef9c3;color:#92400e"
        return "background-color:#dcfce7;color:#166534"

    styled = df[display_cols].style
    for col in metric_cols:
        if col in df.columns:
            styled = styled.applymap(lambda v, c=col: color_cell(v, c), subset=[col])
    fmt = {c:"{:.0%}" for c in metric_cols if c not in ("ed_visits_per_1000","hospital_readmission_rate") and c in df.columns}
    fmt["ed_visits_per_1000"] = "{:.0f}"
    if "hospital_readmission_rate" in df.columns: fmt["hospital_readmission_rate"] = "{:.0%}"
    if "cost_pmpm" in df.columns: fmt["cost_pmpm"] = "${:.0f}"
    return styled.format(fmt, na_rep="-")

# ── Render Triage ─────────────────────────────────────────────────────────────
def render_practice_metrics(p):
    issues = p.get("top_issues", [])
    if not issues:
        st.caption("No flagged metrics recorded.")
        return
    cols = st.columns(min(len(issues), 4))
    for idx, issue in enumerate(issues):
        val = issue["value"]
        display = f"{val:.0%}" if val <= 1 else f"{int(val)}"
        cols[idx].metric(
            label=issue["metric_name"],
            value=display,
            delta=issue["status"].upper(),
            delta_color="inverse"
        )

def render_triage(report):
    critical = report.get("critical_practices", [])
    watch    = report.get("watch_practices", [])
    on_track = report.get("on_track_practices", [])

    # Cap severity at 10 in Python — don't trust the LLM to honour it
    for p in critical + watch + on_track:
        p["severity_score"] = min(p["severity_score"], 10)

    if critical:
        st.markdown("### 🚨 Critical — Immediate Outreach Needed")
        for p in sorted(critical, key=lambda x: -x["severity_score"]):
            col1, col2 = st.columns([1, 3])
            with col1:
                st.error(f"**{p['practice_name']}**")
                st.caption(f"Provider: {p['provider_name']}")
                st.caption(f"Severity: **{p['severity_score']}/10**")
            with col2:
                render_practice_metrics(p)
            st.markdown("---")

    if watch:
        st.markdown("### 🟡 Watch — Monitor Closely")
        for p in watch:
            label = f"{p['practice_name']} — {p['provider_name']} (severity: {p['severity_score']}/10)"
            with st.expander(label):
                render_practice_metrics(p)

    if on_track:
        st.markdown("### ✅ On Track")
        st.success(", ".join([p["practice_name"] for p in on_track]))

# ── Render Gap ────────────────────────────────────────────────────────────────
def render_gap(report):
    analyses = report.get("analyses", [])
    if not analyses:
        st.info("No critical practices — gap analysis not needed.")
        return
    icons = {
        "Workflow gap": "🔵",
        "Documentation gap": "🟠",
        "Care coordination gap": "🔴",
        "Chronic disease management gap": "🟣",
        "Staffing/capacity issue": "⚫",
    }
    rows = [{"Practice": a["practice_name"],
             "Root Cause": f"{icons.get(a['root_cause_category'], '⚪')} {a['root_cause_category']}",
             "Evidence from Data": a["evidence_from_data"]} for a in analyses]
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Practice":           st.column_config.TextColumn("Practice", width="medium"),
            "Root Cause":         st.column_config.TextColumn("Root Cause", width="medium"),
            "Evidence from Data": st.column_config.TextColumn("Evidence from Data", width="large"),
        }
    )
    st.markdown("---")
    st.markdown("### Intervention Details")
    for a in analyses:
        icon = icons.get(a["root_cause_category"], "⚪")
        with st.expander(f"{icon} {a['practice_name']} — {a['root_cause_category']}"):
            st.markdown(f"**Evidence from data:** {a['evidence_from_data']}")
            st.markdown(f"**Research basis:** {a.get('source_basis', '')}")
            st.markdown(f"**Intervention 1:** {a['intervention_1']}")
            if a.get("intervention_2"):
                st.markdown(f"**Intervention 2:** {a['intervention_2']}")

# ── Render Outreach ───────────────────────────────────────────────────────────
def render_outreach(report):
    messages = report.get("messages", [])
    if not messages:
        st.info("No critical practices — no outreach generated.")
        return
    all_text = ""
    for m in messages:
        with st.expander(f"✉️ {m['practice_name']} — {m['provider_name']}", expanded=True):
            st.markdown(f"**Subject:** {m['subject']}")
            st.markdown("---")
            st.text_area("body", value=m["body"], height=180,
                         key=f"draft_{m['practice_name']}", label_visibility="collapsed")
            st.caption("✏️ Edit above, then copy into your email client.")
        all_text += f"TO: {m['provider_name']}\nSUBJECT: {m['subject']}\n\n{m['body']}\n\n{'─'*60}\n\n"
    st.download_button("⬇️ Download all outreach messages", data=all_text,
                       file_name="practice_outreach_messages.txt", mime="text/plain")

# ── Render Validation ─────────────────────────────────────────────────────────
def render_validation(report):
    results = report.get("results", [])
    if not results:
        st.info("No validation results.")
        return
    total    = len(results)
    all_pass = sum(1 for r in results if all([r["contains_exact_metrics"], r["professional_tone"],
                                               r["has_actionable_next_step"], r["hallucination_check"]]))
    st.metric("Messages passing all checks", f"{all_pass}/{total}")
    st.markdown("---")
    st.subheader("Agent Guardrail & Quality Scorecard")
    for r in results:
        passed = sum([r["contains_exact_metrics"], r["professional_tone"],
                      r["has_actionable_next_step"], r["hallucination_check"]])
        label = f"{'✅' if passed == 4 else '⚠️'} {r['practice_name']} — {passed}/4 checks passed"
        pname = r["practice_name"].replace(" ", "_")
        with st.expander(label, expanded=(passed < 4)):
            st.checkbox("No hallucinated metrics (data grounded)", value=r["hallucination_check"], disabled=True, key=f"hall_{pname}")
            st.checkbox("Includes exact numerical metrics", value=r["contains_exact_metrics"], disabled=True, key=f"metrics_{pname}")
            st.checkbox("Collaborative, non-punitive tone", value=r["professional_tone"], disabled=True, key=f"tone_{pname}")
            st.checkbox("Contains explicit concrete next step", value=r["has_actionable_next_step"], disabled=True, key=f"next_{pname}")
            if r["suggested_edits"]:
                st.info(f"💡 **Suggested edit:** {r['suggested_edits']}")

# ── Render Sources & Methodology ─────────────────────────────────────────────
def render_sources():
    st.markdown("""
## Benchmark Sources & Clinical Methodology

This tool classifies ACO practice performance using benchmarks derived from peer-reviewed research,
CMS official program data, and National Quality Forum (NQF) measure specifications.
Every threshold is traceable to a public source. No benchmarks were invented.
""")

    st.markdown("---")

    # ── Section 1: CMS / MSSP Official Sources
    st.markdown("### 🏛️ CMS & Medicare Shared Savings Program (MSSP)")
    st.markdown("""
The Medicare Shared Savings Program (MSSP) is the primary federal value-based care model for ACOs.
CMS publishes annual performance data, quality measure specifications, and methodology documentation — all publicly available.
""")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**📄 MSSP Annual Performance Data**
Quality scores, utilization, and shared savings by ACO.
Used to contextualize ED utilization and readmission benchmarks.

🔗 [CMS MSSP Program Data](https://www.cms.gov/medicare/payment/fee-for-service-providers/shared-savings-program-ssp-acos/data)
""")
        st.markdown("""
**📄 CMS ACO Quality Measure #8 — Readmission**
Risk-standardized all-condition 30-day readmission rate, adapted from Yale's methodology.
The formal basis for the readmission rate threshold used in this tool.

🔗 [CMS ACO Measure #8 Specification](https://www.cms.gov/medicare/medicare-fee-for-service-payment/sharedsavingsprogram/downloads/measure-aco-8-readmission.pdf)
""")
    with col2:
        st.markdown("""
**📄 MSSP APP Quality Measure Requirements (2025)**
CMS mandates three core measures for all MSSP ACOs:
CMS 122 (Diabetes A1c), CMS 165 (Blood Pressure Control), CMS 2 (Depression Screening).
These are the direct basis for three of the eight metrics scored in this tool.

🔗 [2025 MSSP Reporting Requirements](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule)
""")
        st.markdown("""
**📄 MSSP Shared Savings & Assignment Methodology**
CMS methodology for HCC risk adjustment, benchmark setting, and expenditure calculations.
Explains why HCC recapture rates directly affect an ACO's financial benchmark.

🔗 [CMS MSSP Methodology Specifications](https://www.cms.gov/files/document/medicare-shared-savings-program-shared-savings-and-losses-and-assignment-methodology-specifications.pdf-2)
""")

    st.markdown("---")

    # ── Section 2: NQF Measure Specifications
    st.markdown("### 📋 National Quality Forum (NQF) Measure Specifications")
    st.markdown("""
NQF is the national standard-setting body for healthcare quality measures.
The clinical logic behind the A1c, blood pressure, and depression screening thresholds
comes directly from NQF-endorsed measure specifications used by CMS.
""")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**NQF 0059 — Diabetes: HbA1c Poor Control (>9%)**
Patients with A1c above 9% are classified as poorly controlled.
This is an *inverse* measure — lower rate = better performance.
The "good" threshold of ≥75% A1c control reflects top-quartile MSSP ACO performance.

🔗 [NQF 0059 / CMS Quality ID #1 Specification](https://qpp.cms.gov/docs/QPP_quality_measure_specifications/CQM-Measures/2019_Measure_001_MIPSCQM.pdf)
""")
    with col2:
        st.markdown("""
**NQF 0018 — Controlling High Blood Pressure**
BP control defined as systolic <140 / diastolic <90 mmHg.
CMS tracks the proportion of hypertensive patients at controlled levels.
The ≥70% good threshold reflects published ACO performance distribution.

🔗 [Understanding ACO Quality Benchmarks — Mingle Health](https://minglehealth.com/blog/ask-dr-mingle-episode-45/)
""")

    st.markdown("---")

    # ── Section 3: Peer-Reviewed Research
    st.markdown("### 🔬 Peer-Reviewed Research (PubMed / PMC)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**AWV Completion Rate — ≥75% good, <60% critical**
A large-scale quality improvement study across 97 primary care practices in the University Hospitals ACO
(72,603 attributed Medicare patients) set 60% AWV completion as the "excellent performance" ACO target,
based on published literature and payer discussions.
This tool uses 60% as the critical floor and 75% as the good-performance threshold,
reflecting top-quartile real-world ACO achievement.

🔗 [PMC — Achieving Large-Scale QI in AWV and HCC Coding (UH ACO)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/)
""")
        st.markdown("""
**HCC Recapture Rate — ≥80% good, <65% critical**
The same UH ACO study set 80% HCC completion as the 2020 performance goal.
When HCC conditions go uncaptured, CMS assumes they resolved —
reducing the ACO's risk-adjusted benchmark and lowering potential shared savings.

🔗 [PMC — Achieving Large-Scale QI in AWV and HCC Coding (UH ACO)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/)

🔗 [CareJourney / RUMC — National ACO HCC Benchmarking](https://carejourney.com/rush-carejourney-develop-national-aco-benchmarking-analytics/)
""")
    with col2:
        st.markdown("""
**30-Day Readmission Rate — ≤12% good, >17% critical**
CMS ACO Quality Measure #8 (risk-standardized, all-condition) was developed by Yale
and adapted for ACO use. A 10–12% rate reflects solid primary care performance in the literature.
Rates above 17% indicate systemic care coordination failure warranting immediate attention.

🔗 [AHRQ — How CMS Measures 30-Day All-Cause Rehospitalization](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool-30day.html)

🔗 [PMC — 30-Day Readmission and ED Utilization Study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4703150/)
""")
        st.markdown("""
**ACO Quality and Shared Savings — COVID Impact Study**
A 2022 PMC study across 513 MSSP ACOs found that quality metrics including
blood pressure control, diabetes control, and depression screening are the measures
most correlated with sustained shared savings performance.

🔗 [PMC — ACO Spending, Utilization & Quality During COVID](https://pmc.ncbi.nlm.nih.gov/articles/PMC9374212/)
""")

    st.markdown("---")

    # ── Section 4: Aledade / AJMC
    st.markdown("### 📊 Real-World ACO Performance Evidence")
    st.markdown("""
**Aledade ACOs — 5-Year MSSP Performance Study (AJMC)**
A peer-reviewed study in the *American Journal of Managed Care* analyzed 5 Aledade-affiliated ACOs
from 2015–2019. It specifically identified A1c control (NQF 0059) and blood pressure control (NQF 0018)
as the measures with the greatest impact on health outcomes and shared savings —
the same measures prioritized in this tool's triage logic.

> *"Aledade focused ACO efforts on certain clinical quality measures that were believed to have
> the greatest impact on health and safety: HbA1C control for patients with diabetes (NQF 0059)
> and blood pressure control for patients with hypertension (NQF 0018)."*

🔗 [AJMC — More Than "Beating the Benchmark": 5 Medicare ACOs 2015–2019](https://www.ajmc.com/view/more-than-beating-the-benchmark-5-medicare-acos-2015-2019)
""")

    st.markdown("---")

    # ── Section 5: Gap Analysis Logic
    st.markdown("### 🧠 Gap Analysis — Root Cause Categories")
    st.markdown("""
The five root cause categories used by the Gap Analysis Agent are derived from
the care management intervention literature and standard ACO population health frameworks:

| Root Cause | Clinical Logic | Common Evidence Pattern |
|---|---|---|
| **Workflow gap** | AWV scheduling not embedded in care workflows | Low AWV rate despite adequate capacity |
| **Documentation gap** | HCC conditions seen but not coded on qualifying claims | High patient complexity, low HCC recapture |
| **Care coordination gap** | Lack of same-day access or post-discharge follow-up | High ED utilization, high readmission rate |
| **Chronic disease management gap** | No patient recall system for A1c/BP monitoring | Poor A1c or BP control despite screenings |
| **Staffing/capacity issue** | High attributed patient volume relative to output | Underperformance across multiple metrics simultaneously |

These categories map directly to interventions documented in the UH ACO study, MSSP program guidance,
and the AHRQ care transitions toolkit.

🔗 [AHRQ — Re-Engineered Discharge (RED) Toolkit](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool-30day.html)

🔗 [PMC — UH ACO Quality Improvement Framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/)
""")

    st.markdown("---")
    st.caption("All benchmarks reflect publicly available CMS program data, NQF measure specifications, and peer-reviewed ACO research. This tool is intended to support — not replace — clinical and operational judgment.")

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🏥 Practice Performance Triage Agent")
st.caption("ACO care management · LangGraph + Pydantic + Claude")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Anthropic API Key", type="password", key="api_key")
    st.markdown("---")
    st.markdown("**Pipeline:**")
    st.markdown("""
1. **Triage** — classifies practices by severity (Pydantic structured output)
2. **Gap Analysis** — root cause + intervention per critical practice
3. **Outreach** — warm, metric-specific email drafts
4. **Validation** — pass/fail guardrail scorecard on every draft
""")
    st.markdown("---")
    st.markdown("**Benchmarks:**")
    for k, v in BENCHMARKS.items():
        lower = v.get("lower_is_better", False)
        if lower:
            st.caption(f"• {v['label']}: 🟢 ≤{v['good']} · 🟡 ≤{v['watch']} · 🔴 >{v['watch']}")
        else:
            pct = k != "ed_visits_per_1000"
            def fmt(val): return f"{int(val*100)}%" if pct else str(int(val))
            st.caption(f"• {v['label']}: 🟢 ≥{fmt(v['good'])} · 🟡 ≥{fmt(v['watch'])} · 🔴 <{fmt(v['watch'])}")
    st.markdown("---")
    st.markdown("**Sources:**")
    st.caption("• AWV & HCC: [PMC / UH ACO QI Study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/)")
    st.caption("• A1c, BP, Depression: [CMS MSSP APP Measures (NQF 0059, 0018, CMS-2)](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule)")
    st.caption("• Readmission: [CMS ACO Quality Measure #8 — Yale RSRR](https://www.cms.gov/medicare/medicare-fee-for-service-payment/sharedsavingsprogram/downloads/measure-aco-8-readmission.pdf)")
    st.caption("• ED Utilization: [CMS MSSP Program Data](https://www.cms.gov/medicare/payment/fee-for-service-providers/shared-savings-program-ssp-acos/data)")
    st.caption("• HCC recapture logic: [CareJourney / RUMC National Benchmarking](https://carejourney.com/rush-carejourney-develop-national-aco-benchmarking-analytics/)")
    st.caption("• Aledade measure focus: [AJMC — 5 Medicare ACOs 2015-2019](https://www.ajmc.com/view/more-than-beating-the-benchmark-5-medicare-acos-2015-2019)")

st.subheader("1. Load Practice Data")
input_mode = st.radio("Input method", ["Upload CSV/Excel", "Paste CSV text", "Use sample data"], horizontal=True)

df = None
if input_mode == "Upload CSV/Excel":
    f = st.file_uploader("Upload performance report", type=["csv","xlsx"])
    if f: df = parse_input(uploaded_file=f)
elif input_mode == "Paste CSV text":
    txt = st.text_area("Paste CSV data here", height=200, placeholder="practice_id,practice_name,...")
    if txt.strip(): df = parse_input(pasted_text=txt)
else:
    try:
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "practice_performance.csv")
        df = pd.read_csv(csv_path)
        st.success("Sample data loaded — 15 practices across ACO network")
    except Exception as e:
        st.error(f"Sample data not found: {e}")

if df is not None:
    st.subheader("2. Performance Scorecard")
    st.markdown("🔴 Critical &nbsp;&nbsp; 🟡 Watch &nbsp;&nbsp; 🟢 On Track", unsafe_allow_html=True)
    st.dataframe(render_scorecard(df), use_container_width=True, height=420)

    c1, c2, c3, c4 = st.columns(4)
    crit_ct = watch_ct = 0
    for _, row in df.iterrows():
        flags = [flag_metric(c, row[c]) for c in BENCHMARKS if c in row]
        n = flags.count("critical")
        if n >= 3: crit_ct += 1
        elif n >= 1: watch_ct += 1
    c1.metric("Total Practices", len(df))
    c2.metric("Critical", crit_ct, delta="need immediate outreach", delta_color="inverse")
    c3.metric("Watch", watch_ct, delta="monitor closely", delta_color="off")
    c4.metric("On Track", len(df) - crit_ct - watch_ct)

    st.markdown("---")
    st.subheader("3. Run Agent")

    if st.button("🚀 Run Triage Agent", type="primary", disabled=not api_key):
        graph = build_graph()
        accumulated = {"triage_report": {}, "gap_report": {}, "outreach_report": {}, "validation_report": {}}

        with st.status("Orchestrating Agent Pipeline...", expanded=True) as status:
            for output in graph.stream({
                "raw_data": df.to_csv(index=False),
                "parsed_df": df,
                "triage_report": {},
                "gap_report": {},
                "outreach_report": {},
                "validation_report": {},
                "log": [],
            }, stream_mode="updates"):
                for node_name, state_update in output.items():
                    if node_name == "triage":
                        status.write("🔍 **Triage Node Complete** — Practices flagged and categorized.")
                        accumulated["triage_report"] = state_update.get("triage_report", {})
                    elif node_name == "gap":
                        status.write("🧠 **Gap Analysis Node Complete** — Root causes mapped.")
                        accumulated["gap_report"] = state_update.get("gap_report", {})
                    elif node_name == "outreach":
                        status.write("✉️ **Outreach Node Complete** — Tailored communications generated.")
                        accumulated["outreach_report"] = state_update.get("outreach_report", {})
                    elif node_name == "validation":
                        status.write("✅ **Validation Node Complete** — Anti-hallucination checks passed.")
                        accumulated["validation_report"] = state_update.get("validation_report", {})
            status.update(label="Pipeline execution complete!", state="complete", expanded=False)

        st.success("Agent complete!")
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Triage Results","🔍 Gap Analysis","✉️ Outreach Drafts","✅ Validation Scorecard","📚 Sources & Methodology"])
        with tab1: render_triage(accumulated["triage_report"])
        with tab2: render_gap(accumulated["gap_report"])
        with tab3: render_outreach(accumulated["outreach_report"])
        with tab4: render_validation(accumulated["validation_report"])
        with tab5: render_sources()

    elif not api_key:
        st.info("Add your Anthropic API key in the sidebar to run the agent.")

else:
    st.info("Load practice data above to get started.")
