-- CascadeGuard trace store. Applied by docker-compose on first start, or by
-- storage/apply_schema.py on an existing database.

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id UUID PRIMARY KEY,
    pipeline_template_id TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'alerted'))
);

-- Step ids are only unique within a run ("s3_reason" appears in every run).
CREATE TABLE IF NOT EXISTS steps (
    run_id UUID NOT NULL REFERENCES pipeline_runs (run_id) ON DELETE CASCADE,
    step_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    output TEXT NOT NULL,
    retrieved_doc_ids TEXT[] NOT NULL,
    tool_call JSONB,
    h_score DOUBLE PRECISION, -- NULL for plans and searches
    h_cascade DOUBLE PRECISION,
    chaf DOUBLE PRECISION,
    semantic_entropy DOUBLE PRECISION,
    chrs DOUBLE PRECISION,
    monitored_fidelity TEXT CHECK (monitored_fidelity IN ('cheap', 'full')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, step_id)
);

CREATE TABLE IF NOT EXISTS step_edges (
    run_id UUID NOT NULL,
    from_step TEXT NOT NULL,
    to_step TEXT NOT NULL,
    alpha DOUBLE PRECISION NOT NULL,
    alpha_method TEXT NOT NULL CHECK (alpha_method IN ('nli', 'cosine', 'attention')),
    PRIMARY KEY (run_id, from_step, to_step),
    FOREIGN KEY (run_id, from_step) REFERENCES steps (run_id, step_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, to_step) REFERENCES steps (run_id, step_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES pipeline_runs (run_id) ON DELETE CASCADE,
    triggered_at_step TEXT NOT NULL,
    s_n_value DOUBLE PRECISION NOT NULL,
    root_cause_step TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
