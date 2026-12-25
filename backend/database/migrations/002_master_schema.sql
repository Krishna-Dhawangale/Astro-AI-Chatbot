-- Non-destructive migration 002: Master Dataset Schema Extension (Neon / PostgreSQL)
-- Never modifies 001_dataset_schema.sql in place.

ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS synthetic_profile_id VARCHAR(64) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS birth_date VARCHAR(32) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS birth_time VARCHAR(32) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS birthplace VARCHAR(255) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS latitude DOUBLE PRECISION NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS longitude DOUBLE PRECISION NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS timezone DOUBLE PRECISION NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS age_group VARCHAR(32) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS calculation_context JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS timing_information JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS transit_information JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS reference_date VARCHAR(64) NULL;
ALTER TABLE birth_charts ADD COLUMN IF NOT EXISTS verification_status VARCHAR(32) NOT NULL DEFAULT 'pending';

CREATE INDEX IF NOT EXISTS ix_birth_charts_synthetic_profile_id ON birth_charts(synthetic_profile_id);
CREATE INDEX IF NOT EXISTS ix_birth_charts_verification_status ON birth_charts(verification_status);

ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS user_context JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS question JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS calculation_context JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS timing_context JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS reasoning_context JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS answer_plan JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS provenance JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS quality_control JSONB NULL;
ALTER TABLE dataset_examples ADD COLUMN IF NOT EXISTS verification_status VARCHAR(32) NOT NULL DEFAULT 'pending';

CREATE INDEX IF NOT EXISTS ix_dataset_examples_verification_status ON dataset_examples(verification_status);
