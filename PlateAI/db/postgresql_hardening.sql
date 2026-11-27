CREATE EXTENSION IF NOT EXISTS pg_trgm;
-- statement-break
CREATE INDEX IF NOT EXISTS ix_results_plate_final_trgm
ON recognition_results USING gin (plate_final gin_trgm_ops);
-- statement-break
CREATE INDEX IF NOT EXISTS ix_results_created_status
ON recognition_results (created_at DESC, review_status);
-- statement-break
CREATE INDEX IF NOT EXISTS ix_jobs_status_created
ON recognition_jobs (status, created_at DESC);
-- statement-break
CREATE OR REPLACE FUNCTION plateai_protect_ai_result()
RETURNS trigger AS $$
BEGIN
  IF NEW.plate_ai_raw IS DISTINCT FROM OLD.plate_ai_raw
     OR NEW.plate_ai_normalized IS DISTINCT FROM OLD.plate_ai_normalized
     OR NEW.ocr_confidence IS DISTINCT FROM OLD.ocr_confidence
     OR NEW.detector_model IS DISTINCT FROM OLD.detector_model
     OR NEW.ocr_model IS DISTINCT FROM OLD.ocr_model
     OR NEW.detection_id IS DISTINCT FROM OLD.detection_id THEN
    RAISE EXCEPTION 'Original AI output is immutable';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
-- statement-break
DROP TRIGGER IF EXISTS trg_protect_ai_result ON recognition_results;
-- statement-break
CREATE TRIGGER trg_protect_ai_result
BEFORE UPDATE ON recognition_results
FOR EACH ROW EXECUTE FUNCTION plateai_protect_ai_result();
-- statement-break
CREATE OR REPLACE FUNCTION plateai_append_only()
RETURNS trigger AS $$
BEGIN
  RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END;
$$ LANGUAGE plpgsql;
-- statement-break
DROP TRIGGER IF EXISTS trg_audit_logs_append_only ON audit_logs;
-- statement-break
CREATE TRIGGER trg_audit_logs_append_only
BEFORE UPDATE OR DELETE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION plateai_append_only();
-- statement-break
DROP TRIGGER IF EXISTS trg_result_revisions_append_only ON result_revisions;
-- statement-break
CREATE TRIGGER trg_result_revisions_append_only
BEFORE UPDATE OR DELETE ON result_revisions
FOR EACH ROW EXECUTE FUNCTION plateai_append_only();
-- statement-break
CREATE INDEX IF NOT EXISTS ix_detection_revisions_detection_id_created_at
ON detection_revisions (detection_id, created_at DESC);
-- statement-break
DROP TRIGGER IF EXISTS trg_detection_revisions_append_only ON detection_revisions;
-- statement-break
CREATE TRIGGER trg_detection_revisions_append_only
BEFORE UPDATE OR DELETE ON detection_revisions
FOR EACH ROW EXECUTE FUNCTION plateai_append_only();

