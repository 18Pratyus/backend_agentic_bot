"""Self-RAG (point 9): a user's own documents, turned into a private,
searchable knowledge base their assistant answers from.

The shape of the feature, in the order it happens:

    plan_rag_setup    measure the source, propose chunking, show the user
    stage_source      write it to disk — pasted text becomes a file too
    create_rag_job    record the approved build as a pending job
    job_runner        hand it to a background worker and return
    run_rag_job       drive the MCP tools: extract -> chunk -> embed -> store
    rag_agent_registry  on success, record the agent that owns the namespace
    build_rag_tool    from then on, hand the model a tool it can search with

Policy lives on this side (chunk_rules, source_limits, namespace); the mechanics
live in backend/rag_server/ behind MCP tools. The split is the same one the
browser server uses: this is the brain, that is the hands.

Nothing here decides whether a question is 'about the user's documents'. The
model is given the search tool and makes that call itself — which is the only
thing that handles the endless ways a person can ask for their own data.
"""
