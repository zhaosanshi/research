"""Register Qwen3 with pyvene by reusing Qwen2 dimension + module mappings.
Qwen3 architecture is identical to Qwen2 for intervention purposes:
same hidden/mlp/attention modules, same head layout, same nn.Module paths
(model.layers[i].*).

Usage (in DAS training scripts, right after `import pyvene as pv`):
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()

Safe no-op if transformers is too old to have Qwen3, or if already registered.
"""


def register_qwen3_with_pyvene():
    import pyvene.models.modeling_utils as mu
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2Model
    try:
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3ForCausalLM, Qwen3Model
        )
    except ImportError:
        return False  # transformers too old to have Qwen3

    # Dimension mappings
    for q3, q2 in [(Qwen3ForCausalLM, Qwen2ForCausalLM),
                    (Qwen3Model, Qwen2Model)]:
        if q3 not in mu.type_to_dimension_mapping:
            mu.type_to_dimension_mapping[q3] = mu.type_to_dimension_mapping[q2]

    # Module mappings (required for hook placement)
    if hasattr(mu, 'type_to_module_mapping'):
        for q3, q2 in [(Qwen3ForCausalLM, Qwen2ForCausalLM),
                        (Qwen3Model, Qwen2Model)]:
            if q3 not in mu.type_to_module_mapping:
                mu.type_to_module_mapping[q3] = mu.type_to_module_mapping[q2]
    return True


if __name__ == '__main__':
    print('Qwen3 registered:', register_qwen3_with_pyvene())
