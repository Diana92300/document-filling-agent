CREATE DOMAIN sha256_hex AS text CHECK (VALUE ~ '^[0-9a-f]{64}$');

CREATE TABLE mapping_plans (
    id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    template_fingerprint sha256_hex  NOT NULL,
    fields_fingerprint   sha256_hex  NOT NULL,
    schema_fingerprint   sha256_hex  NOT NULL,
    data_fingerprint     sha256_hex  NOT NULL,
    contract_version     text        NOT NULL,
    engine_version       text        NOT NULL,
    prompt_version       text        NOT NULL,
    model                text        NOT NULL,
    inference_settings   jsonb       NOT NULL CHECK (jsonb_typeof(inference_settings) = 'object'),
    expose_values        boolean     NOT NULL,
    mappings             jsonb       NOT NULL CHECK (jsonb_typeof(mappings) = 'array'),
    outcomes             jsonb       NOT NULL CHECK (jsonb_typeof(outcomes) = 'object'),
    review_status        text        NOT NULL CHECK (review_status IN ('approved', 'needs_review')),
    review_findings      jsonb       NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(review_findings) = 'array'),
    created_at           timestamptz NOT NULL DEFAULT now(),
    invalidated_at       timestamptz,
    invalidation_reason  text,
    CONSTRAINT technically_complete CHECK (NOT jsonb_path_exists(
        outcomes, '$.* ? (@.status == "failed" || @.status == "missing_decision")')),
    CONSTRAINT needs_review_has_findings CHECK (
        review_status = 'approved' OR review_findings <> '[]'),
    CONSTRAINT invalidation_has_reason CHECK (
        (invalidated_at IS NULL) = (invalidation_reason IS NULL))
);

CREATE UNIQUE INDEX one_active_plan_per_input ON mapping_plans (
    template_fingerprint,
    fields_fingerprint,
    data_fingerprint,
    contract_version,
    engine_version,
    prompt_version,
    model,
    inference_settings,
    expose_values
) WHERE invalidated_at IS NULL;
