# 🏥 Practice Performance Triage Agent

An AI-powered agent that analyzes ACO practice performance data, identifies underperforming practices, diagnoses root causes, and drafts outreach messages — all grounded in CMS MSSP methodology and peer-reviewed research.

Built by a data analyst specializing in customer insights and LLM-powered business intelligence in the healthcare technology space. Project Tuesday #2.

📄 [Read the full write-up on Medium](#) *(link coming soon)*

---

## What It Does

ACO care management teams spend hours manually reviewing practice performance reports, identifying which practices need attention, figuring out why, and drafting outreach. This agent does that in under two minutes.

**Input:** A CSV or Excel file with practice-level performance metrics (or use the included sample data)

**Output:**
- Practices ranked by severity (Critical / Watch / On Track)
- Root cause diagnosis per critical practice with research basis
- Warm, metric-specific outreach email drafts
- Pass/fail validation scorecard on every draft

---

## Agent Pipeline

Built with LangGraph + Pydantic structured outputs + Claude (Anthropic API).

```
Practice Data
     ↓
[1] Triage Agent        → scores 8 metrics against evidence-based benchmarks
     ↓
[2] Gap Analysis Agent  → diagnoses root cause from 7-category research-backed taxonomy
     ↓
[3] Outreach Agent      → drafts warm, data-specific emails per critical practice
     ↓
[4] Validation Agent    → pass/fail guardrail scorecard (no hallucinations, correct tone, actionable)
```

---

## Benchmarks & Sources

Every threshold is traceable to a public source. No benchmarks were invented.

| Metric | Good | Watch | Critical | Source |
|---|---|---|---|---|
| AWV Completion Rate | ≥75% | 60–75% | <60% | [PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/) |
| HCC Recapture Rate | ≥80% | 65–80% | <65% | [PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/); [CareJourney/RUMC](https://carejourney.com/rush-carejourney-develop-national-aco-benchmarking-analytics/) |
| Diabetes A1c Control | ≥75% | 60–75% | <60% | [NQF 0059 / CMS 122](https://qpp.cms.gov/docs/QPP_quality_measure_specifications/CQM-Measures/2019_Measure_001_MIPSCQM.pdf) |
| BP Control Rate | ≥70% | 55–70% | <55% | [NQF 0018 / CMS 165](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule) |
| Depression Screening | ≥80% | 65–80% | <65% | [CMS 2 / CY2025 Final Rule](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule) |
| ED Visits / 1,000 | ≤200 | 200–280 | >280 | [CMS MSSP Program Data](https://www.cms.gov/medicare/payment/fee-for-service-providers/shared-savings-program-ssp-acos/data) |
| 30-Day Readmission Rate | ≤12% | 12–17% | >17% | [CMS ACO Measure #8](https://www.cms.gov/medicare/medicare-fee-for-service-payment/sharedsavingsprogram/downloads/measure-aco-8-readmission.pdf) |
| Preventive Gap Closure | ≥65% | 50–65% | <50% | [CMS MSSP; PMC10986292](https://pmc.ncbi.nlm.nih.gov/articles/PMC10986292/) |

---

## Getting Started

### Prerequisites

- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com) (~$0.03–0.10 per full agent run on claude-haiku)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/practice-triage-agent.git
cd practice-triage-agent
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Enter your Anthropic API key in the sidebar, select **Use sample data**, and click **Run Triage Agent**.

---

## Sample Data

`practice_performance.csv` includes 15 synthetic practices with realistic performance distributions across all three tiers (Critical, Watch, On Track) and multiple root cause categories. No real patient or practice data was used.

---

## Tech Stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration
- [LangChain + Anthropic](https://python.langchain.com/) — LLM calls with structured output
- [Pydantic](https://docs.pydantic.dev/) — schema validation for all agent outputs
- [Streamlit](https://streamlit.io/) — UI
- [Pandas](https://pandas.pydata.org/) — data processing

---

## Project Tuesday

This is part of a weekly series where I build and ship one project every Tuesday. Follow along on LinkedIn or Medium for write-ups on what gets built next.