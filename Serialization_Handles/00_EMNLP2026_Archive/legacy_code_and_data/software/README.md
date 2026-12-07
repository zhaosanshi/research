# Software Contents

The software folder contains the code needed to inspect the main experimental protocols and analysis steps.

Core modules:

- `src/das_experiment_v4_multistep.py`: multi step DAS training and evaluation.
- `src/das_continuous_hook.py`: generation time intervention utilities.
- `src/sc_classifier.py`: raw parser compliance and diagnostic classification.
- `src/semc_field_level.py`: field level content preservation evaluation.
- `src/same_format_null_eval.py`: same format null control.
- `src/mean_diff_steering.py`: source free mean delta steering utilities.
- `src/pyvene_qwen3_patch.py`: compatibility patch for Qwen style models.

Analysis scripts:

- `scripts/entity_held_out_audit.py`
- `scripts/held_out_layer_audit.py`
- `scripts/geometric_analysis.py`
- `scripts/format_failure_probe.py`
- `scripts/round_trip_extraction.py`
- `scripts/source_free_cp.py`
- `scripts/mistral_T32_n96_eval.py`
- `scripts/mistral_T32_n96_alpha1.0_eval.py`

The archive does not include workstation specific batch runners. Reviewers should treat the scripts as reference implementations of the protocols and analyses reported in the paper.
