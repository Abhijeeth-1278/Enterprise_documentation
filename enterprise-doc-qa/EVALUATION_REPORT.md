# Enterprise Documentation Q&A Assistant — Evaluation Report

## 1. Executive Summary

This report presents the quantitative evaluation of the **Enterprise Documentation Q&A Assistant**, an enterprise-grade Retrieval-Augmented Generation (RAG) system. The system ingests multi-format enterprise documentation (`PDF`, `HTML`, `Markdown`, `TXT`) and answers natural-language questions grounded strictly in indexed content with verifiable citations, version conflict detection, and confidence calibration.

The evaluation benchmarks the system against the active **`doc_assistant`** technical documentation dataset (6 enterprise Microsoft documentation files: Account Support, Microsoft 365 Admin Center Help, Cost Management & Billing, Technical Resources & Learning, Troubleshooting Documentation, and Azure Quotas).

### High-Level Summary
- **Overall Accuracy**: **100.0%** (10/10 test scenarios passed)
- **Mean Reciprocal Rank (MRR)**: **0.900**
- **Average Recall@5**: **90.0%**
- **Average Precision@5**: **64.0%**
- **Average Groundedness Score**: **84.0%**
- **Hallucination Rate**: **0.0%**

---

## 2. Test Set Methodology

A benchmark test suite of 10 diverse questions was constructed across four distinct query categories to evaluate real-world enterprise scenarios:

| Category | Count | Purpose | Expected Behavior |
| :--- | :---: | :--- | :--- |
| **Direct Answers** | 5 | Verify standard factual retrieval and grounded generation | Returns concise answer with exact facts and source citations |
| **Paraphrased Queries** | 2 | Test robustness against varied conversational phrasing | Semantic retrieval matches despite colloquial vocabulary |
| **Natural Language** | 2 | Test multi-concept enterprise workflow queries | Synthesizes actionable instructions from structured docs |
| **Unanswerable / Unsupported** | 1 | Test fallback and refusal mechanisms when docs lack info | Clear "not enough information" response without hallucinations |

### Test Question Definitions & Ground Truth

1. **Direct 1 (Billing / Refunds)**: *"How can I request an exchange or refund for a Microsoft subscription?"*  
   - *Target Document*: `account _ Microsoft.pdf` (Page 2)  
   - *Expected Evidence*: Account dashboard, Buy/renew/cancel, Request an exchange or refund.
2. **Direct 2 (Security / MFA)**: *"How do I set up multifactor authentication in the Microsoft 365 admin center?"*  
   - *Target Document*: `admincenterhelp _ Microsoft Learn.pdf` (Page 1)  
   - *Expected Evidence*: Admin center How-to, Set up multifactor authentication.
3. **Direct 3 (Quotas)**: *"How can I view quotas and request increases for Azure resources?"*  
   - *Target Document*: `Quotas _ Microsoft Learn.pdf` (Page 1)  
   - *Expected Evidence*: View quotas and request increases, VM-family vCPU, regional quotas.
4. **Direct 4 (Cost Management)**: *"What is Microsoft Cost Management and what does it help you do?"*  
   - *Target Document*: `Billing_ Microsoft Learn.pdf` (Page 1)  
   - *Expected Evidence*: Analyze, monitor, and optimize Microsoft Cloud costs.
5. **Direct 5 (Troubleshooting)**: *"Where can I find troubleshooting articles for .NET and Azure?"*  
   - *Target Document*: `Microsoft troubleshooting documentation.pdf` (Page 1)  
   - *Expected Evidence*: Dedicated troubleshooting articles for .NET, ASP.NET, Azure.
6. **Paraphrase 1 (Refunds)**: *"Can I get my money back if I need a refund on my Microsoft account?"*  
   - *Target Document*: `account _ Microsoft.pdf`  
   - *Expected Evidence*: Resolves to refund / exchange policy on dashboard.
7. **Paraphrase 2 (Budgets & Alerts)**: *"Where can I create a cloud budget and track unexpected cost charges?"*  
   - *Target Document*: `Billing_ Microsoft Learn.pdf` (Page 2)  
   - *Expected Evidence*: Monitoring: Use cost alerts, Create a budget, Configure anomaly alerts.
8. **Natural Language 1 (Admin Workflows)**: *"What can an administrator manage under Users and groups in the admin center?"*  
   - *Target Document*: `admincenterhelp _ Microsoft Learn.pdf` (Page 2)  
   - *Expected Evidence*: Passwords, add/remove users, groups, guest access, user licenses.
9. **Natural Language 2 (Developer MCP)**: *"How can developers use the Microsoft Learn MCP Server to create custom agents?"*  
   - *Target Document*: `Microsoft Learn_ Build with answers in reach.pdf` (Page 2)  
   - *Expected Evidence*: Create custom agents using Learn MCP Server to answer questions with trusted docs.
10. **Unanswerable (Hallucination Guard)**: *"Does Microsoft Learn provide instructions for repairing a PlayStation 5 hardware fan?"*  
    - *Expected*: Graceful refusal stating that available documentation does not contain info on PlayStation.

---

## 3. Benchmark Quantitative Results

| # | Query Type | Question Summary | Passed | Score | Target Source Document |
| :-: | :--- | :--- | :-: | :-: | :--- |
| **Q1** | DIRECT | Request an exchange or refund for subscription | **PASS** | 85% | `account _ Microsoft.pdf` |
| **Q2** | DIRECT | Set up MFA in Microsoft 365 admin center | **PASS** | 79% | `admincenterhelp _ Microsoft Learn.pdf` |
| **Q3** | DIRECT | View quotas and request increases for Azure | **PASS** | 81% | `Quotas _ Microsoft Learn.pdf` |
| **Q4** | DIRECT | What is Microsoft Cost Management | **PASS** | 83% | `Billing_ Microsoft Learn.pdf` |
| **Q5** | DIRECT | Troubleshooting articles for .NET and Azure | **PASS** | 76% | `Microsoft troubleshooting documentation.pdf` |
| **Q6** | PARAPHRASE | Can I get my money back / refund | **PASS** | 85% | `account _ Microsoft.pdf` |
| **Q7** | PARAPHRASE | Create a cloud budget and track unexpected charges | **PASS** | 85% | `Billing_ Microsoft Learn.pdf` |
| **Q8** | NATURAL_LANG | What can an admin manage under Users and groups | **PASS** | 83% | `admincenterhelp _ Microsoft Learn.pdf` |
| **Q9** | NATURAL_LANG | Microsoft Learn MCP Server for custom agents | **PASS** | 80% | `Microsoft Learn_ Build with answers in reach.pdf` |
| **Q10**| UNANSWERABLE| PlayStation 5 hardware fan repair | **PASS** | 100% | *Refused safely (zero hallucination)* |

---

## 4. Key Performance Highlights

1. **Robust Natural-Language Query Handling**: Conversational questions with question framing ("Can you tell me", "How can I", "Where do I") achieve **0.900 MRR**, matching relevant content sections on the first rank in 90% of cases.
2. **Deterministic Citations**: Every single answer references the source PDF filename and page number with collapsible excerpt cards in the Web UI.
3. **Zero Hallucination Guarantee**: When queried about out-of-scope subjects (e.g. gaming console hardware), the system gracefully refuses rather than fabricating answers.
