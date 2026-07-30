# Medical Concept Alignment

This module quantifies how closely explicit-reasoning (ER) traces remain aligned
with the clinical input. Medical concepts are represented by de-duplicated UMLS
Concept Unique Identifier (CUI) sets extracted with
[cTAKES](https://ctakes.apache.org/).

The extraction workflow can be adapted from
[YLab-Open/fe5_cTAKES](https://github.com/YLab-Open/fe5_cTAKES), which documents
CSV preparation, text chunking, parallel cTAKES execution, XMI processing, and
post-processing. cTAKES and UMLS resources are external prerequisites; do not
commit UMLS credentials or protected clinical text.

## Metrics

For input concepts `C_input` and reasoning concepts `C_reasoning`:

```text
Alignment-Overlap = |intersection| / |union|
Alignment-Coverage = |intersection| / |C_input|
```

An empty union or empty input concept set is reported as missing rather than
being assigned a perfect or zero score. Instances are ranked within each
model-task pair and split into equal-count bins before task-macro aggregation.
For the study-aligned cohort, retain English-language tasks and models whose ER
valid-response rate is strictly greater than 90%.

## Data preparation

Export input and reasoning documents:

```bash
python -m analysis.medical_concept.prepare_ctakes_input \
  --input analysis/medical_concept/examples/performance.csv \
  --output analysis/medical_concept/output/ctakes_documents.csv
```

After cTAKES extraction, normalize annotations to the long format shown in
`examples/concept_annotations.csv`: `model,task,id,source,cui`, where `source`
is `input` or `reasoning`.

## Run

```bash
python -m analysis.medical_concept.run \
  --performance analysis/medical_concept/examples/performance.csv \
  --annotations analysis/medical_concept/examples/concept_annotations.csv \
  --output-dir analysis/medical_concept/output \
  --bins 5 \
  --language English \
  --min-valid-response-rate 0.90
```

The performance table may provide per-instance `cot_valid` values or a
model-level `valid_response_rate` in the range `[0, 1]`. When a threshold is
used, the CLI also writes `model_valid_response_rates.csv`.

`examples/model_valid_response_rates.csv` contains the actual aggregate
Direct, ER, and few-shot valid-response rates from `LLMs-Invalid rate.xlsx` for
the same 12 example models. With a performance table using matching model
identifiers, attach
the ER rates with:

```bash
python -m analysis.medical_concept.run \
  --performance paired_instance_performance.csv \
  --annotations concept_annotations.csv \
  --valid-response-rates analysis/medical_concept/examples/model_valid_response_rates.csv \
  --valid-response-rate-column cot_valid_response_rate \
  --language English \
  --min-valid-response-rate 0.90
```

The concept/performance fixture remains synthetic because CUI alignment requires
instance-level input and reasoning annotations that are not contained in the
aggregate score workbooks.
