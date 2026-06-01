# PROJECT_MAP.md
# dem

## Purpose
Repository navigation guide optimized for Claude code investigations.

## Recommended Investigation Order
1. frontend/index.html
2. backend/api/chat_routes.py
3. backend/api/upload_routes.py
4. backend/workflows/medical_workflow.py
5. backend/workflows/insurance_workflow.py
6. backend/workflows/shared_document_pipeline.py

## Execution Paths

### Medical Upload Flow
Frontend -> upload_routes.py -> shared_document_pipeline.py -> medical_workflow.py -> symptom_analysis_agent.py -> diagnosis_support_agent.py

### Insurance Upload Flow
Frontend -> upload_routes.py -> insurance_workflow.py -> claims_parser_agent.py -> validation/retrieval agents

### Session Memory Flow
chat_routes.py -> conversation_memory_agent.py -> workflow state

## File Inventory By Layer

### API
- backend/api/__init__.py
- backend/api/admin_routes.py
- backend/api/auth_routes.py
- backend/api/chat_routes.py
- backend/api/doctor_routes.py
- backend/api/insurance_routes.py
- backend/api/patient_routes.py
- backend/api/trace_routes.py
- backend/api/upload_routes.py
- backend/api/websocket_routes.py
- frontend/backend/api/__init__.py
- frontend/backend/api/admin_routes.py
- frontend/backend/api/auth_routes.py
- frontend/backend/api/chat_routes.py
- frontend/backend/api/doctor_routes.py
- frontend/backend/api/insurance_routes.py
- frontend/backend/api/patient_routes.py
- frontend/backend/api/trace_routes.py
- frontend/backend/api/upload_routes.py
- frontend/backend/api/websocket_routes.py

### WORKFLOWS
- backend/workflows/__init__.py
- backend/workflows/human_review_workflow.py
- backend/workflows/insurance_workflow.py
- backend/workflows/medical_workflow.py
- backend/workflows/shared_document_pipeline.py
- backend/workflows/summarization_agent.py
- backend/workflows/trace_workflow.py
- frontend/backend/workflows/__init__.py
- frontend/backend/workflows/human_review_workflow.py
- frontend/backend/workflows/insurance_workflow.py
- frontend/backend/workflows/medical_workflow.py
- frontend/backend/workflows/shared_document_pipeline.py
- frontend/backend/workflows/trace_workflow.py

### AGENTS
- backend/agents/__init__.py
- backend/agents/claims_parser_agent.py
- backend/agents/claims_validation_agent.py
- backend/agents/confidence_score_agent.py
- backend/agents/conversation_memory_agent.py
- backend/agents/desktop.ini
- backend/agents/diagnosis_support_agent.py
- backend/agents/document_classifier_agent.py
- backend/agents/document_parser_agent.py
- backend/agents/drug_interaction_agent.py
- backend/agents/dynamic_router_agent.py
- backend/agents/emergency_agent.py
- backend/agents/entity_extraction_agent.py
- backend/agents/fraud_detection_agent.py
- backend/agents/guardrails_agent.py
- backend/agents/human_verification_agent.py
- backend/agents/insurance_human_verification.py
- backend/agents/insurance_retrieval_agent.py
- backend/agents/logging_agent.py
- backend/agents/medical_knowledge_agent.py
- backend/agents/metadata_agent.py
- backend/agents/ocr_agent.py
- backend/agents/patient_history_agent.py
- backend/agents/relevancy_score_agent.py
- backend/agents/report_generation_agent.py
- backend/agents/router_agent.py
- backend/agents/summarization_agent.py
- backend/agents/symptom_analysis_agent.py
- backend/agents/validation_agent.py
- frontend/backend/agents/__init__.py
- frontend/backend/agents/claims_parser_agent.py
- frontend/backend/agents/claims_validation_agent.py
- frontend/backend/agents/confidence_score_agent.py
- frontend/backend/agents/conversation_memory_agent.py
- frontend/backend/agents/desktop.ini
- frontend/backend/agents/diagnosis_support_agent.py
- frontend/backend/agents/document_classifier_agent.py
- frontend/backend/agents/document_parser_agent.py
- frontend/backend/agents/drug_interaction_agent.py
- frontend/backend/agents/dynamic_router_agent.py
- frontend/backend/agents/emergency_agent.py
- frontend/backend/agents/entity_extraction_agent.py
- frontend/backend/agents/fraud_detection_agent.py
- frontend/backend/agents/guardrails_agent.py
- frontend/backend/agents/human_verification_agent.py
- frontend/backend/agents/insurance_retrieval_agent.py
- frontend/backend/agents/logging_agent.py
- frontend/backend/agents/medical_knowledge_agent.py
- frontend/backend/agents/metadata_agent.py
- frontend/backend/agents/ocr_agent.py
- frontend/backend/agents/patient_history_agent.py
- frontend/backend/agents/relevancy_score_agent.py
- frontend/backend/agents/report_generation_agent.py
- frontend/backend/agents/router_agent.py
- frontend/backend/agents/summarization_agent.py
- frontend/backend/agents/symptom_analysis_agent.py
- frontend/backend/agents/validation_agent.py

### DATABASE
- backend/database/__init__.py
- backend/database/chroma_manager.py
- backend/database/db_manager.py
- backend/database/init_db.py
- backend/database/medigraph.db
- backend/database/migrate_patient_v2.py
- backend/database/models.py
- backend/database/sqlite_manager.py
- frontend/backend/database/__init__.py
- frontend/backend/database/chroma_manager.py
- frontend/backend/database/db_manager.py
- frontend/backend/database/init_db.py
- frontend/backend/database/medigraph.db
- frontend/backend/database/migrate_patient_v2.py
- frontend/backend/database/models.py
- frontend/backend/database/sqlite_manager.py

### UTILS
- backend/utils/__init__.py
- backend/utils/auth.py
- backend/utils/json_utils.py
- backend/utils/llm_clients.py
- backend/utils/model_config.py
- backend/utils/retry_utils.py
- backend/utils/stream_manager.py
- frontend/backend/utils/__init__.py
- frontend/backend/utils/auth.py
- frontend/backend/utils/json_utils.py
- frontend/backend/utils/llm_clients.py
- frontend/backend/utils/model_config.py
- frontend/backend/utils/retry_utils.py
- frontend/backend/utils/stream_manager.py

### FRONTEND
- frontend/README.md
- frontend/backend/__init__.py
- frontend/backend/main.py
- frontend/backend/memory/__init__.py
- frontend/backend/memory/context_manager.py
- frontend/backend/memory/conversation_context.py
- frontend/backend/memory/persistent_memory.py
- frontend/backend/memory/semantic_memory.py
- frontend/backend/memory/session_memory.py
- frontend/backend/prompts/__init__.py
- frontend/backend/prompts/diagnosis_prompts.py
- frontend/backend/prompts/guardrail_prompts.py
- frontend/backend/prompts/insurance_prompts.py
- frontend/backend/prompts/summary_prompts.py
- frontend/backend/rag/__init__.py
- frontend/backend/rag/embedding_generator.py
- frontend/backend/rag/hybrid_retriever.py
- frontend/backend/rag/insurance_rag.py
- frontend/backend/rag/medical_rag.py
- frontend/backend/rag/reranker.py
- frontend/backend/tracing/__init__.py
- frontend/backend/tracing/status_updater.py
- frontend/backend/tracing/trace_manager.py
- frontend/backend/tracing/workflow_tracker.py
- frontend/index.html
- frontend/server.py

### OTHER
- .env
- .gitignore
- backend/__init__.py
- backend/main.py
- backend/memory/__init__.py
- backend/memory/context_manager.py
- backend/memory/conversation_context.py
- backend/memory/persistent_memory.py
- backend/memory/semantic_memory.py
- backend/memory/session_memory.py
- backend/prompts/__init__.py
- backend/prompts/diagnosis_prompts.py
- backend/prompts/guardrail_prompts.py
- backend/prompts/insurance_prompts.py
- backend/prompts/summary_prompts.py
- backend/rag/__init__.py
- backend/rag/embedding_generator.py
- backend/rag/hybrid_retriever.py
- backend/rag/insurance_rag.py
- backend/rag/medical_rag.py
- backend/rag/reranker.py
- backend/tracing/__init__.py
- backend/tracing/status_updater.py
- backend/tracing/trace_manager.py
- backend/tracing/workflow_tracker.py
- chroma_db/37dc533a-a043-40a4-9ddf-a8539e1b4450/data_level0.bin
- chroma_db/37dc533a-a043-40a4-9ddf-a8539e1b4450/header.bin
- chroma_db/37dc533a-a043-40a4-9ddf-a8539e1b4450/length.bin
- chroma_db/37dc533a-a043-40a4-9ddf-a8539e1b4450/link_lists.bin
- chroma_db/71319a7d-47e9-42ce-b8ef-a58351e9a768/data_level0.bin
- chroma_db/71319a7d-47e9-42ce-b8ef-a58351e9a768/header.bin
- chroma_db/71319a7d-47e9-42ce-b8ef-a58351e9a768/length.bin
- chroma_db/71319a7d-47e9-42ce-b8ef-a58351e9a768/link_lists.bin
- chroma_db/chroma.sqlite3
- dependencies/TODO.md
- dependencies/migrate_add_report_content.py
- dependencies/migrate_pass.py
- dependencies/proj_summ.txt
- dependencies/reingest_insurance_policies.py
- dependencies/requirements.txt
- dependencies/seed_patients.py
- dependencies/seed_users.py
- env.example
- model_cache/CACHEDIR.TAG
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/adapter_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/added_tokens.json
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/chat_template.jinja
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/preprocessor_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/processor_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/.no_exist/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/video_preprocessor_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/refs/main
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/1_Pooling/config.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/config.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/config_sentence_transformers.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/model.safetensors
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/modules.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/sentence_bert_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/special_tokens_map.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer_config.json
- model_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/vocab.txt
- sqlite_db/medigraph.db
- uploaded_docs/insurance/72c501093163420eaad16cbd7cf5c4ca.pdf
- uploaded_docs/reports/567b4bb866d140baa09a1863bea17279.pdf
- uploaded_docs/reports/a6639df98f2d45258015024099f8e811.pdf
- uploaded_docs/reports/adda1293663b45e78a75af84d946820b.pdf
- uploaded_docs/reports/bb227676523f46eca93eae4c4e930c6b.pdf
- uploaded_docs/reports/fc8ec3614348453cb786724993de83b3.pdf

## Current High-Risk Files
- backend/api/chat_routes.py
- backend/api/upload_routes.py
- backend/workflows/shared_document_pipeline.py
- backend/workflows/medical_workflow.py
- backend/workflows/insurance_workflow.py
- backend/agents/symptom_analysis_agent.py
- backend/agents/diagnosis_support_agent.py
- backend/agents/conversation_memory_agent.py
- backend/agents/claims_parser_agent.py

## Claude Rules
Open files only when they are on the active execution path.
Do not recursively inspect entire folders.
Fix the smallest failing component first.
Verify document_id, OCR text, workflow state, and LLM context propagation before broader refactors.