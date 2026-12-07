# Human Adjudication Records

Two independent human adjudication passes support the paper's content preservation claims.

## 1. positive_audit_96.csv

**Purpose:** Validate that the LLM judge's positive (preserved) judgments are correct.

**Method:** Stratified sample of 96 automatic positive judgments across 4 intervention strengths (α=0.6, 0.7, 0.8, 1.0) and 6 schema categories. Annotator sees baseline JSON, intervened output, field path, and field value. Judges whether the field value is present in the intervened output.

**Result:** 96/96 confirmed preserved (precision 100%, Wilson 95% CI: 96.2% to 100%).

**What this addresses:** Reviewer concern that the CP metric could be inflated by false positives from the LLM judge.

## 2. roundtrip_failures_19.csv

**Purpose:** Adjudicate borderline cases where automatic normalized matching fails during round-trip extraction.

**Method:** 19 fields where deterministic normalization (case, accents, commas, numeric extraction) failed to match reference and extracted values. Annotator sees reference value, extracted value, and original prose output. Labels each as preserved (information present despite extraction failure), lost (information genuinely absent), or ambiguous (counted as lost).

**Result:** 14 preserved, 5 ambiguous (counted as lost). Starting from loose automatic recovery of 393/424, adjudication yields 407/424 = 96.0%.

**What this addresses:** Reviewer concern that "structure is also content" and that prose form makes information unrecoverable.
