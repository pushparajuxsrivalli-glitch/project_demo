# CLAUDE_NAVIGATION_GUIDE.md

# Objective

Your goal is to FIX bugs with minimum code reading.

Do NOT start by reading the entire repository.

Use this guide as an index and only open files that are directly related to the current bug.

---

# Architecture Overview

MediGraph AI

Frontend
  -> Upload / Chat UI
  -> API Calls

FastAPI Backend
  -> Routes
  -> LangGraph Workflows
  -> Agents
  -> Database

Document Flow

Upload
-> OCR
-> Classification
-> Entity Extraction
-> Session Memory
-> Workflow
-> LLM

---

# High Value Files (Read First)

## API Layer

backend/api/chat_routes.py
backend/api/upload_routes.py
backend/api/insurance_routes.py

Purpose:
- Session creation
- Message handling
- Document attachment
- Workflow triggering

---

## Workflow Layer

backend/workflows/medical_workflow.py
backend/workflows/insurance_workflow.py
backend/workflows/shared_document_pipeline.py

Purpose:
- Graph construction
- State propagation
- OCR integration
- Agent execution order

---

## Core Agents

backend/agents/symptom_analysis_agent.py
backend/agents/diagnosis_support_agent.py
backend/agents/conversation_memory_agent.py
backend/agents/claims_parser_agent.py

Read ONLY if bug touches:
- symptom extraction
- diagnosis generation
- document context
- insurance claims

---

# Bug Routing Matrix

## Upload Bug

Symptoms:
- file uploads but chatbot ignores document

Open ONLY:

1. frontend/index.html
2. backend/api/upload_routes.py
3. backend/api/chat_routes.py
4. backend/workflows/shared_document_pipeline.py

Stop reading after root cause found.

---

## OCR Bug

Open ONLY:

1. shared_document_pipeline.py
2. ocr_agent.py
3. document_parser_agent.py

---

## Medical Hallucination

Open ONLY:

1. symptom_analysis_agent.py
2. diagnosis_support_agent.py
3. medical_workflow.py

---

## Insurance Hallucination

Open ONLY:

1. claims_parser_agent.py
2. insurance_workflow.py
3. insurance_retrieval_agent.py

---

## Session Memory Bug

Open ONLY:

1. conversation_memory_agent.py
2. chat_routes.py

---

# Current Known Issues

1. Verify insurance document context flow.

2. Verify uploaded document_id reaches workflow state.

3. Verify OCR results are reused instead of rerunning OCR.

4. Verify document text is not treated as active patient symptoms.

5. Fix any remaining syntax/runtime issues in diagnosis_support_agent.py.

---

# Investigation Strategy

For every bug:

Step 1:
Trace execution path.

Step 2:
Identify exact file responsible.

Step 3:
Read only directly connected files.

Step 4:
Patch.

Step 5:
Run.

Step 6:
Verify.

Never read entire directories.

Never read every agent.

Never scan all workflow files.

Follow call chain only.

---

# Repository Reading Priority

Tier 1
- frontend/index.html
- chat_routes.py
- upload_routes.py

Tier 2
- medical_workflow.py
- insurance_workflow.py
- shared_document_pipeline.py

Tier 3
- symptom_analysis_agent.py
- diagnosis_support_agent.py
- conversation_memory_agent.py
- claims_parser_agent.py

Tier 4
Everything else only when evidence requires it.

---

# Success Criteria

A file should only be opened if:

A. It appears in the execution path.

OR

B. Logs point directly to it.

Otherwise do not read it.
