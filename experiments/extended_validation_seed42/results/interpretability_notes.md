# XGBoost interpretation notes

Gain importance is reported for all 1033 input features and separately for the
nine RDKit descriptors. SHAP was not generated because `shap` is not installed
in the validated environment and the gain analysis already runs without adding
a heavy optional dependency. Morgan bit-to-substructure drawings were not
fabricated: the processed table stores bits but not the original RDKit `bitInfo`
atom-radius environments, and polymer repeat-unit dummy atoms require a separate
validated mapping workflow.
