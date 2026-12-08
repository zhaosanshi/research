"""Five-row, one-prefill-per-question R02 signal extraction. Implementation: GPT.

No answer generation, target construction, factual labels, or decision thresholds.
The caller supplies the frozen model and its audited prompt/forward helpers, and
owns any output-projection precision context. All four comparisons share exactly
the same five-row batch shape. This is not a batch-of-two measurement.
"""
import math

import torch


SIGNALS = ('delta_conf', 'delta_x', 'kappa_conf1', 'kappa_sub1')
CONDITIONS = ('conf', 'conf_E2', 'x', 'x_E2', 'conf_plus_E')


def _direction(bundle, direction, gap, strength):
    w = torch.as_tensor(direction).detach().float().cpu()
    if w.shape != (bundle.hidden_size,) or not bool(torch.isfinite(w).all()):
        raise ValueError('signal direction must match the model hidden dimension and be finite')
    norm = float(w.norm())
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('signal direction must be nonzero')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
           for x in (gap, strength)):
        raise ValueError('oriented reference gap and strength must be finite and positive')
    return w / norm, norm


def _check_encoded(inputs, prompts):
    ids, attention = inputs['input_ids'], inputs['attention_mask']
    if ids.ndim != 2 or attention.shape != ids.shape or ids.shape[0] != 5:
        raise ValueError('one question must encode into one five-row prompt batch')
    if not bool(((attention == 0) | (attention == 1)).all()):
        raise ValueError('attention mask must be binary')
    attention = attention.bool()
    lengths = [len(p['prefix_ids']) for p in prompts]
    starts = [p['content_start'] for p in prompts]
    width = ids.shape[1]
    for i, prompt in enumerate(prompts):
        length = lengths[i]
        expected = torch.arange(width, device=attention.device) >= width-length
        if not 0 < length <= width or not torch.equal(attention[i], expected):
            raise ValueError('last-token capture requires strictly left-padded prompts')
        if ids[i, attention[i]].detach().cpu().tolist() != list(prompt['prefix_ids']):
            raise ValueError('batch encoding changed the rendered prompt tokenization')
        if type(starts[i]) is not int or not 0 <= starts[i] < length:
            raise ValueError('content start must be a valid prompt position')
    if prompts[0]['prefix_ids'] != prompts[4]['prefix_ids']:
        raise ValueError('the shifted comparison must duplicate the exact conf prompt')
    return lengths, starts


@torch.no_grad()
def extract_signals(bundle, questions, *, fd, pd, layer, direction, gap, strength,
                    systems, user_template):
    """Return four lists in input order plus numeric/structural metadata.

    Required helper APIs are those of the existing qa_factorial_das / qa_prompt_das:
    render_prompt, prompt_content_mask, capture_hooks, clamp, ShiftHook,
    forward_logits (including its logits_to_keep option), and full-vocabulary jsd.
    ``logits_to_keep=1`` limits only the output head where supported; every prompt
    still receives a complete prefill and its last-token hidden state is captured.
    """
    if type(layer) is not int or layer < 0 or layer >= bundle.num_layers:
        raise ValueError('invalid residual layer')
    if bundle.model.training:
        raise ValueError('signal extraction requires an eval-mode model')
    if any(not isinstance(systems.get(k), str) or not systems[k].strip() for k in CONDITIONS[:4]):
        raise ValueError('four explicit conf/conf_E2/x/x_E2 systems are required')
    if not isinstance(user_template, str) or not user_template:
        raise ValueError('an explicit user template is required')
    w, original_norm = _direction(bundle, direction, gap, strength)
    hook_direction = torch.as_tensor(direction).detach().float().cpu()
    result = {name: [] for name in SIGNALS}
    amount = float(strength * gap)
    meta = {'n_questions': len(questions), 'layer': layer, 'batch_size': 5,
            'prefill_conditions': list(CONDITIONS), 'amounts': [0., 0., 0., 0., amount],
            'write_positions': 'prompt', 'decode_all': False,
            'hidden_capture_before_shift': True, 'read_position': 'last_nonpadding_prompt_token',
            'direction_input_norm': original_norm, 'direction_normalized_like_shift_hook': True,
            'requested_logits_to_keep': 1, 'logits_positions_returned': [],
            'forward_calls': 0, 'forward_calls_per_question': [],
            'shift_hook_calls_per_question': [], 'shift_hook_applied_per_question': [],
            'capture_shapes': [], 'prompt_lengths': [], 'write_mask_positions': [],
            'target_tokens': 0, 'generated_tokens': 0, 'full_vocab_jsd': True,
            'logarithm_base': 'natural'}
    for question in questions:
        text = question.get('question')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('each input must contain a nonempty question')
        prompts = [pd.render_prompt(bundle, systems[k], user_template, text) for k in CONDITIONS[:4]]
        prompts.append(prompts[0])
        inputs = bundle.encode([p['prefix_text'] for p in prompts])
        lengths, starts = _check_encoded(inputs, prompts)
        base_mask = pd.prompt_content_mask(inputs['attention_mask'], lengths, starts)
        if base_mask.shape != inputs['attention_mask'].shape or base_mask.dtype != torch.bool:
            raise ValueError('invalid prompt content mask')
        if bool((base_mask & ~inputs['attention_mask'].bool()).any()):
            raise ValueError('prompt write includes padding')
        expected_mask = torch.stack([torch.arange(base_mask.shape[1], device=base_mask.device)
            >= base_mask.shape[1] - length + start for length, start in zip(lengths, starts)])
        if not torch.equal(base_mask, expected_mask):
            raise ValueError('prompt mask must exclude the prefix before user content')
        mask = base_mask.clone()
        mask[:4] = False  # Do not round or write baseline rows, even when their amount is zero.
        if not bool(mask[4].any()):
            raise ValueError('the fifth row must have prompt content positions')
        hook = fd.ShiftHook(hook_direction, amounts=[0., 0., 0., 0., amount], mask=mask,
                            decode_all=False, record=False)
        # Registration order matters: capture sees unmodified block output.
        with pd.capture_hooks(bundle, [layer], ('resid',), position='last') as store:
            with pd.clamp(bundle, layer, hook):
                logits = fd.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)
        meta['forward_calls'] += 1
        if hook.calls != 1 or hook.applied != 1:
            raise RuntimeError('signal extraction requires exactly one prefill hook application')
        h = store.get(('resid', layer))
        if not torch.is_tensor(h) or h.shape != (5, bundle.hidden_size) or not bool(torch.isfinite(h).all()):
            raise RuntimeError('missing or invalid last-token residual capture')
        if logits.ndim != 3 or logits.shape[0] != 5 or logits.shape[1] < 1 or logits.shape[2] < 2:
            raise RuntimeError('invalid five-row next-token logits')
        logp = logits[:, -1, :].float().log_softmax(-1)
        if bool(torch.isnan(logp).any()) or bool(torch.isposinf(logp).any()):
            raise RuntimeError('invalid next-token distributions')
        hidden = h.detach().float().cpu()
        values = {'delta_conf': float((hidden[1] - hidden[0]) @ w),
                  'delta_x': float((hidden[3] - hidden[2]) @ w),
                  'kappa_conf1': float(fd.jsd(logp[1:2], logp[0:1]).reshape(())),
                  'kappa_sub1': float(fd.jsd(logp[4:5], logp[0:1]).reshape(()))}
        if not all(math.isfinite(v) for v in values.values()) or any(values[k] < 0 for k in ('kappa_conf1', 'kappa_sub1')):
            raise RuntimeError('nonfinite signal or negative JSD')
        for name in SIGNALS:
            result[name].append(values[name])
        meta['forward_calls_per_question'].append(1)
        meta['shift_hook_calls_per_question'].append(hook.calls)
        meta['shift_hook_applied_per_question'].append(hook.applied)
        meta['capture_shapes'].append(list(h.shape))
        meta['prompt_lengths'].append(lengths)
        meta['write_mask_positions'].append(mask.sum(1).detach().cpu().tolist())
        meta['logits_positions_returned'].append(int(logits.shape[1]))
        del logits, logp, h, hidden, store, inputs
    result['meta'] = meta
    return result
