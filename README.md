# 🏥 Practice Performance Triage Agent

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Pipeline-orange) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

> An AI agent that reads ACO practice performance data, flags underperforming practices, diagnoses root causes, and drafts outreach emails — grounded in CMS MSSP methodology and peer-reviewed clinical research.

**Built by a data analyst specializing in customer insights and LLM-powered business intelligence in health tech.**

📄 [Read the full write-up on Medium](https://medium.com/@ccjoppert) · 💼 [LinkedIn](https://www.linkedin.com/in/claudia-joppert-888568161/) · 📅 Project Tuesday #2

---

## 🔍 The Problem It Solves

In a Medicare Shared Savings Program (MSSP) ACO, a network of primary care practices is measured on quality metrics and cost. If the ACO hits its targets, CMS pays out shared savings. If it misses, money is left on the table — or worse, losses are incurred.

The bottleneck: **identifying which practices are underperforming, why, and what to do about it is a manual, time-consuming process.** An analyst has to pull a performance report, review each practice row by row, cross-reference benchmarks, hypothesize a root cause, and then draft an outreach message — all before the performance window closes.

This agent automates that entire workflow:

- ✅ Reads a practice performance report (CSV or Excel)
- ✅ Scores every practice against 8 evidence-based benchmarks from CMS and peer-reviewed research
- ✅ Flags which practices are Critical, which are Watch, and which are On Track
- ✅ Diagnoses the most likely root cause for each critical practice — with the research to back it up
- ✅ Drafts a warm, metric-specific outreach email ready to send
- ✅ Validates every draft for accuracy, tone, and actionability before you see it

**What used to take an analyst 2–3 hours per cycle takes this agent under 2 minutes.**

---

## 🏗️ Architecture

This is not a single prompt wrapped in a UI. The pipeline fans work across four specialist agents, applies deterministic Pydantic validation at every node, and routes structured outputs into a downstream UI with a pass/fail guardrail scorecard.

```
Practice Data (CSV / Excel)
         │
         ▼
┌─────────────────────┐
│   Triage Agent      │  Scores 8 metrics against evidence-based benchmarks
│                     │  → Classifies: CRITICAL / WATCH / ON TRACK
│                     │  → Calculates severity score per practice
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Gap Analysis Agent │  Diagnoses root cause from 7-category research taxonomy
│                     │  → Maps metric pattern to root cause category
│                     │  → Cites the research basis for the diagnosis
│                     │  → Recommends named, RCT-validated interventions
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Outreach Agent    │  Drafts one warm email per critical practice
│                     │  → Cites exact metric values + benchmark thresholds
│                     │  → Collaborative tone, concrete next step
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Validation Agent   │  Pass/fail guardrail scorecard on every draft
│                     │  → No hallucinated numbers
│                     │  → Exact metrics cited
│                     │  → Actionable next step present
│                     │  → Collaborative tone confirmed
└────────┬────────────┘
         │
         ▼
  Streamlit UI (tabbed results + editable email drafts + Sources tab)
```

**Key design decisions:**
- Every node uses `llm.with_structured_output()` with a Pydantic schema — the LLM returns a typed Python object, not text. No string parsing, no fragile regex.
- The full `BENCHMARK_CONTEXT` block (sourced benchmarks + root cause taxonomy) is injected into every agent prompt — so reasoning is grounded in the same evidence visible in the Sources tab.
- LangGraph's `stream_mode="updates"` powers real-time pipeline progress in the UI via `st.status`.

---

## 📐 Where the Benchmarks Come From

Every threshold is traceable to a public source. No benchmarks were invented.

**1. CMS official program data and measure specifications**
The three core quality metrics (A1c control, BP control, depression screening) are the mandatory CMS MSSP APP gateway measures under the CY2025 Final Rule. Missing them directly reduces your shared savings rate. Sources: CMS Quality IDs 122, 165, and 2; CMS MSSP Methodology Specifications Version 14.

**2. Peer-reviewed ACO research**
AWV (≥75%) and HCC recapture (≥80%) thresholds come from a published QI study across 97 ACO practices and 72,603 Medicare patients ([PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/)). The readmission threshold (≤12%) is grounded in CMS ACO Quality Measure #8, developed by Yale using risk-standardized methodology.

**3. National Quality Forum (NQF) measure specifications**
A1c and BP thresholds follow NQF 0059 and NQF 0018 — the same measures Aledade-affiliated ACOs prioritized and saw a 20% improvement in A1c control over 3 years ([AJMC 2021](https://www.ajmc.com/view/more-than-beating-the-benchmark-5-medicare-acos-2015-2019)).

| Metric | 🟢 Good | 🟡 Watch | 🔴 Critical | Source |
|--------|---------|----------|------------|--------|
| AWV Completion Rate | ≥75% | 60–75% | <60% | [PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/) |
| HCC Recapture Rate | ≥80% | 65–80% | <65% | [PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/) · [CareJourney/RUMC](https://carejourney.com/rush-carejourney-develop-national-aco-benchmarking-analytics/) |
| Diabetes A1c Control | ≥75% | 60–75% | <60% | [NQF 0059 / CMS 122](https://qpp.cms.gov/docs/QPP_quality_measure_specifications/CQM-Measures/2019_Measure_001_MIPSCQM.pdf) |
| BP Control Rate | ≥70% | 55–70% | <55% | [NQF 0018 / CMS 165](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule) |
| Depression Screening | ≥80% | 65–80% | <65% | [CMS 2 / CY2025 Final Rule](https://mdinteractive.com/mips-blog/medicare-shared-savings-program-2025-reporting-requirements-cms-final-rule) |
| ED Visits / 1,000 | ≤200 | 200–280 | >280 | [CMS MSSP Program Data](https://www.cms.gov/medicare/payment/fee-for-service-providers/shared-savings-program-ssp-acos/data) |
| 30-Day Readmission Rate | ≤12% | 12–17% | >17% | [CMS ACO Measure #8](https://www.cms.gov/medicare/medicare-fee-for-service-payment/sharedsavingsprogram/downloads/measure-aco-8-readmission.pdf) |
| Preventive Gap Closure | ≥65% | 50–65% | <50% | [PMC10986292](https://pmc.ncbi.nlm.nih.gov/articles/PMC10986292/) |

---

## 🧠 Root Cause Taxonomy

The Gap Analysis agent classifies each critical practice using a 7-category taxonomy grounded in ACO research. Each category maps a specific metric signature to a named, evidence-based intervention.

| Root Cause | Metric Signature | Named Intervention | Evidence |
|---|---|---|---|
| Workflow gap | Low AWV + low preventive closure | Patient navigators · EMR scheduling alerts | [PMC8768436](https://pmc.ncbi.nlm.nih.gov/articles/PMC8768436/) |
| Documentation gap | Low HCC despite high patient complexity | Provider HCC education · EMR gap alerts | [CareJourney/RUMC](https://carejourney.com/rush-carejourney-develop-national-aco-benchmarking-analytics/) |
| Care coordination — post-discharge | High readmission rate | [Coleman CTI](https://pmc.ncbi.nlm.nih.gov/articles/PMC6291980/) · [Naylor TCM](https://pmc.ncbi.nlm.nih.gov/articles/PMC12418957/) · 48-hr PCP follow-up | RCT evidence |
| Care coordination — access | High ED, normal readmission | Same-day slots · after-hours nurse line | [AJMC](https://www.ajmc.com/view/appropriate-ed-utilization-leading-to-better-care-coordination) |
| Chronic disease management gap | Poor A1c + poor BP | Chronic disease registry · pharmacist-led panels | [NQF 0059/0018](https://qpp.cms.gov/docs/QPP_quality_measure_specifications/CQM-Measures/2019_Measure_001_MIPSCQM.pdf) |
| Staffing/capacity issue | Underperformance across all metrics | Panel size review · care manager FTEs | [Health Affairs Scholar 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10986292/) |
| SDOH/Access barrier | Persistent high cost vs benchmark | SDOH screening in AWV · community health workers | [PMC10986292](https://pmc.ncbi.nlm.nih.gov/articles/PMC10986292/) |

---

## 🚀 Quickstart

### Prerequisites
- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com) *(free $5 credit on signup)*

---

### Step 1 — Clone the repo

```bash
git clone https://github.com/claudiajoppert/practice-triage-agent.git
cd practice-triage-agent
```

---

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

---

### Step 3 — Run the app

```bash
streamlit run app.py
```

Your browser opens automatically at `http://localhost:8501`.

---

### Step 4 — Use the app

1. **Paste your Anthropic API key** in the left sidebar
2. **Select "Use sample data"** — `practice_performance.csv` is included in this repo. Make sure it's in the **same folder** as `app.py`
3. **Click "Run Triage Agent"** and watch the pipeline execute live
4. Review results across the 4 tabs: **Triage · Gap Analysis · Outreach Drafts · Validation Scorecard**
5. Check the **📚 Sources & Methodology** tab to see the research behind every benchmark

> 💡 **Using your own data?** Select "Upload CSV/Excel" and match the column names from `practice_performance.csv` (see format below)

---

## 💰 Cost to Run

| Model | Cost per full run (15 practices) | Free credits on signup |
|---|---|---|
| `claude-haiku-4-5` | ~$0.03 | $5 (~150 free runs) |

---

## 🗂️ Repo Structure

```
practice-triage-agent/
├── app.py                      # Main Streamlit app + LangGraph pipeline
├── practice_performance.csv    # Synthetic sample data (15 practices)
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 📁 Sample Data Format

If uploading your own CSV, use these column names:

```
practice_id, practice_name, provider_name, total_attributed_patients,
awv_completion_rate, hcc_recapture_rate, diabetes_a1c_control_rate,
blood_pressure_control_rate, depression_screening_rate, ed_visits_per_1000,
hospital_readmission_rate, preventive_care_gap_closure_rate,
avg_risk_score, cost_pmpm, benchmark_pmpm, track
```

Rate columns should be decimals (e.g. `0.75` = 75%). ED visits is a raw number per 1,000 attributed patients.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [LangGraph](https://github.com/langchain-ai/langgraph) | 4-node agent pipeline orchestration |
| [LangChain + Anthropic](https://python.langchain.com/) | LLM calls with Pydantic structured output |
| [Pydantic](https://docs.pydantic.dev/) | Schema validation for all agent outputs |
| [Streamlit](https://streamlit.io/) | UI with real-time pipeline status |
| [Pandas](https://pandas.pydata.org/) | Data processing and scorecard rendering |

---

## ⚠️ Limitations

- **Benchmarks are population-level.** Individual practice context (patient demographics, SDOH burden, rural vs. urban setting) can explain performance gaps that the agent will classify as clinical failures. Use the agent's output as a starting point for conversation, not a final verdict.
- **Sample data is synthetic.** The included `practice_performance.csv` was generated to demonstrate the full range of agent outputs. It does not reflect any real practice or patient population.
- **Root cause diagnosis is probabilistic.** The agent infers root cause from metric patterns. A practice with low AWV and low HCC is classified as a documentation/workflow gap — but staffing or SDOH factors could also explain the same pattern. Clinical judgment is still required.
- **Outreach drafts need review.** The validation node catches hallucinated numbers and tone issues, but a human should review every message before it goes out.
- **API costs apply.** Free credits cover ~150 runs. After that, costs are minimal (~$0.03/run) but not zero.

---

## 🤝 Contributing

Contributions welcome. Good targets:

- Additional or higher-quality ACO benchmark sources
- Expanded root cause taxonomy with more granular metric signatures
- Support for additional input formats (HL7 FHIR, EHR exports)
- Visualization improvements in the Triage and Gap Analysis tabs
- Test coverage

---

## 📄 License & Disclaimer

**License:** MIT

**Disclaimer:** This tool is for research and analytical purposes only. It is not clinical advice, medical guidance, or a substitute for professional judgment. Benchmark thresholds are derived from published research and CMS program data but should be validated against your ACO's specific population and contract terms before use.

---

## 📅 Project Tuesday

This is part of a weekly series where I build and ship one project every week. Some weeks it takes longer than a Tuesday.

Follow along on [LinkedIn](https://www.linkedin.com/in/claudia-joppert-888568161/) or [Medium](https://medium.com/@ccjoppert) for write-ups on what gets built next.
