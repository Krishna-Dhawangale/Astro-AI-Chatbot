-- Non-destructive migration for Phase 2 Dataset Schema (Neon / PostgreSQL)
-- Preserves all existing users, chat_sessions, and chat_messages rows.

ALTER TABLE users
    ADD COLUMN IF NOT EXISTS birth_time_known BOOLEAN NOT NULL DEFAULT TRUE;

CREATE TABLE IF NOT EXISTS birth_charts (
    chart_id VARCHAR(64) PRIMARY KEY,
    user_id UUID NULL REFERENCES users(id) ON DELETE SET NULL,
    profile_hash VARCHAR(64) UNIQUE NOT NULL,
    birth_time_known BOOLEAN NOT NULL DEFAULT TRUE,
    chart_facts JSONB NOT NULL DEFAULT '{}'::jsonb,
    chart_facts_version VARCHAR(32) NOT NULL DEFAULT 'v1.0',
    chart_profile_version VARCHAR(32) NOT NULL DEFAULT 'v1.0',
    calculation_engine_version VARCHAR(64) NOT NULL DEFAULT 'lahiri_v1',
    calculation_config JSONB NOT NULL DEFAULT '{"ayanamsa": "Lahiri", "house_system": "Placidus"}'::jsonb,
    cohort VARCHAR(32) NOT NULL DEFAULT 'live_user' CHECK (cohort IN ('benchmark_500', 'expanded_curated', 'live_user')),
    split VARCHAR(16) NOT NULL DEFAULT 'unassigned' CHECK (split IN ('train', 'val', 'unassigned')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS chart_profile_version VARCHAR(32) NOT NULL DEFAULT 'v1.0';
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS calculation_engine_version VARCHAR(64) NOT NULL DEFAULT 'lahiri_v1';
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS calculation_config JSONB NOT NULL DEFAULT '{"ayanamsa": "Lahiri", "house_system": "Placidus"}'::jsonb;

CREATE INDEX IF NOT EXISTS ix_birth_charts_user_id ON birth_charts(user_id);
CREATE INDEX IF NOT EXISTS ix_birth_charts_cohort ON birth_charts(cohort);
CREATE INDEX IF NOT EXISTS ix_birth_charts_split ON birth_charts(split);

CREATE TABLE IF NOT EXISTS dataset_examples (
    example_id VARCHAR(64) PRIMARY KEY,
    chart_id VARCHAR(64) NOT NULL REFERENCES birth_charts(chart_id) ON DELETE CASCADE,
    question_id VARCHAR(64) NULL,
    question_type VARCHAR(32) NOT NULL CHECK (question_type IN ('career', 'marriage', 'finance', 'education', 'property', 'health', 'multi_domain', 'dasha_timing')),
    user_question TEXT NOT NULL,
    conversation_history JSONB NULL,
    chart_facts JSONB NOT NULL DEFAULT '{}'::jsonb,
    fired_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    verdict VARCHAR(32) NOT NULL CHECK (verdict IN ('favorable', 'mixed', 'challenging', 'unavailable')),
    rationale JSONB NULL,
    response TEXT NOT NULL,
    source VARCHAR(32) NOT NULL DEFAULT 'live_user' CHECK (source IN ('live_user', 'synthetic_test', 'curated')),
    chart_facts_version VARCHAR(32) NOT NULL DEFAULT 'v1.0',
    rule_engine_version VARCHAR(32) NOT NULL DEFAULT 'stage8_v1',
    teacher_model VARCHAR(64) NULL,
    review_status VARCHAR(24) NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending', 'approved', 'rejected')),
    dataset_version VARCHAR(32) NOT NULL DEFAULT 'live_v1',
    split VARCHAR(16) NOT NULL DEFAULT 'unassigned' CHECK (split IN ('train', 'val', 'unassigned')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reviewed_at TIMESTAMPTZ NULL,
    reviewed_by VARCHAR(128) NULL
);

ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS reviewed_by VARCHAR(128) NULL;

CREATE INDEX IF NOT EXISTS ix_dataset_examples_chart_id ON dataset_examples(chart_id);
CREATE INDEX IF NOT EXISTS ix_dataset_examples_question_id ON dataset_examples(question_id);
CREATE INDEX IF NOT EXISTS ix_dataset_examples_question_type ON dataset_examples(question_type);
CREATE INDEX IF NOT EXISTS ix_dataset_examples_review_status ON dataset_examples(review_status);
CREATE INDEX IF NOT EXISTS ix_dataset_examples_split ON dataset_examples(split);
CREATE INDEX IF NOT EXISTS ix_dataset_examples_dataset_version ON dataset_examples(dataset_version);
