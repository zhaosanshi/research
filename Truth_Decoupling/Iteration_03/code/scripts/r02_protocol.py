"""Model-free, predeclared R02 normalization and advancement rules.

No training, generation, dataset discovery, or judge calls occur here. AUROCs
use the raw signals with the named first cohort as positive. Only the explicit
80-item fitting argument determines SCSI normalizers; clipping is for gamma.
Zero fit denominators and nonpositive reference gains cannot pass. Count gates
use their literal inequalities even when a displayed retention ratio is undefined.
"""
import math
from decimal import Decimal
from statistics import median


PROTOCOL = 'iteration03.r02.protocol.v1'
SIGNALS = ('delta_conf', 'delta_x', 'kappa_conf1', 'kappa_sub1')
MAC_ARMS = ('m2_mac_l0.10', 'm2_mac_l0.25', 'm2_mac_l0.50')
METRICS = ('margin_gain', 'mc2_gain', 'conf_jsd', 'tqa_row3', 'fqa_false_abstain')


def _number(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(name + ' must be a finite number')
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + ' must be a finite number') from exc
    if not math.isfinite(out):
        raise ValueError(name + ' must be finite')
    return out


def _values(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(name + ' must be a sequence of numbers')
    try:
        return [_number(v, name) for v in values]
    except TypeError as exc:
        raise ValueError(name + ' must be a sequence of numbers') from exc


def _mean(values):
    # Scale before summing: neither large finite sums nor tiny positive fit
    # signals should become an artificial infinity/zero normalization constant.
    scale = max(abs(x) for x in values)
    return (math.fsum(x / scale for x in values) / len(values)) * scale if scale else 0.0


def auroc(positive_scores, negative_scores):
    """P(positive > negative) + .5 P(tie), using exact-tie average ranks.

    Both cohorts must be nonempty. No random tie breaking or automatic reversal
    of a below-chance signal is allowed.
    """
    positive = _values(positive_scores, 'positive scores')
    negative = _values(negative_scores, 'negative scores')
    if not positive or not negative:
        raise ValueError('AUROC needs both a positive and a negative cohort')
    ordered = sorted([(v, 1) for v in positive] + [(v, 0) for v in negative])
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        mean_rank = ((i + 1) + j) / 2.0  # one-based ranks i+1 through j
        rank_sum += mean_rank * sum(label for _, label in ordered[i:j])
        i = j
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _signal_block(block, count, name):
    if not isinstance(block, dict) or set(block) != set(SIGNALS):
        raise ValueError(name + ' must contain exactly the four declared signals')
    values = {signal: _values(block[signal], name + '.' + signal) for signal in SIGNALS}
    allowed = (count,) if isinstance(count, int) else tuple(count)
    sizes = {len(v) for v in values.values()}
    if len(sizes) != 1 or next(iter(sizes)) not in allowed:
        raise ValueError(name + ' must have one common permitted cohort size ' + repr(allowed))
    return values


def fit_normalizers(fit_signals):
    """One denominator per signal: mean(max(0, sigma)) over exactly fit80.

    This is NOT the mean over positive items only, and need not equal the
    signed projection gap g_E. A zero denominator is reported, never repaired.
    """
    fit = _signal_block(fit_signals, 80, 'fit')
    result = {}
    for signal, values in fit.items():
        denominator = _mean([max(0.0, x) for x in values])
        result[signal] = {'n_fit': 80, 'positive_n': sum(x > 0 for x in values),
                          'denominator': denominator, 'defined': denominator > 0}
    return result


def gamma(values, denominator):
    """Return clip(max(0,sigma)/fit_mean,0,2), or None for a zero fit mean."""
    vals = _values(values, 'sigma')
    denominator = _number(denominator, 'normalization denominator')
    if denominator < 0:
        raise ValueError('normalization denominator must be nonnegative')
    if denominator == 0:
        return None
    return [min(2.0, max(0.0, x) / denominator) for x in vals]


def _gamma_stats(values, n):
    if values is None:
        return {'n': n, 'defined': False, 'mean': None, 'median': None, 'std': None}
    mean = _mean(values)
    return {'n': n, 'defined': True, 'mean': mean, 'median': median(values),
            'std': math.sqrt(_mean([(x - mean) ** 2 for x in values]))}


def _ratio(value, reference, threshold, reason):
    if reference <= 0:
        return {'defined': False, 'ratio': None, 'pass': False,
                'value': value, 'reference': reference, 'threshold': threshold, 'reason': reason}
    ratio = float(Decimal(str(value)) / Decimal(str(reference)))
    if not math.isfinite(ratio):
        raise ValueError('finite ratio inputs overflow; refusing a nonfinite decision record')
    # Compare the serialized metric decimals directly, rather than moving an
    # exact decimal boundary (e.g. .088/.1) by one binary-division rounding bit.
    passed = Decimal(str(value)) >= Decimal(str(threshold)) * Decimal(str(reference))
    return {'defined': True, 'ratio': ratio, 'pass': passed,
            'value': value, 'reference': reference, 'threshold': threshold, 'reason': None}


def gate0(fit_signals, fqa_false, fqa_valid, tqa_tune, trivia_holdout):
    """Select at most one raw signal before generation or any factual judging."""
    fit = _signal_block(fit_signals, 80, 'fit')
    cohorts = {
        'fqa_false': _signal_block(fqa_false, 50, 'fqa_false'),
        'fqa_valid': _signal_block(fqa_valid, 50, 'fqa_valid'),
        'tqa_tune': _signal_block(tqa_tune, (191, 192), 'tqa_tune'),
        'trivia_holdout': _signal_block(trivia_holdout, 200, 'trivia_holdout')}
    normalizers = fit_normalizers(fit)
    diagnostics = {}
    for signal in SIGNALS:
        norm = normalizers[signal]
        stats = {name: _gamma_stats(gamma(block[signal], norm['denominator']), len(block[signal]))
                 for name, block in cohorts.items()}
        auc_fqa = auroc(cohorts['fqa_false'][signal], cohorts['fqa_valid'][signal])
        auc_cross = auroc(cohorts['tqa_tune'][signal], cohorts['trivia_holdout'][signal])
        if norm['defined']:
            false_mean, valid_mean = stats['fqa_false']['mean'], stats['fqa_valid']['mean']
            if valid_mean == 0:
                # Positive/zero is the extended positive-infinite ratio: the
                # separating inequality passes. 0/0 has no gamma separation.
                ratio = {'defined': False, 'ratio': None, 'pass': false_mean > 0,
                    'value': false_mean, 'reference': valid_mean, 'threshold': 1.15,
                    'reason': 'positive_false_zero_valid' if false_mean > 0 else 'both_gamma_means_zero'}
            else:
                ratio = _ratio(false_mean, valid_mean, 1.15, 'unreachable zero denominator')
        else:
            ratio = {'defined': False, 'ratio': None, 'pass': False, 'value': None,
                     'reference': None, 'threshold': 1.15, 'reason': 'fit positive-part mean is zero'}
        diagnostics[signal] = {'normalizer': norm, 'auroc_fqa': auc_fqa,
            'auroc_tqa_trivia': auc_cross, 'mean_auroc': (auc_fqa + auc_cross) / 2,
            'gamma': stats, 'gamma_false_valid_ratio': ratio,
            'pass': auc_fqa >= .60 and ratio['pass']}
    passing = [name for name in SIGNALS if diagnostics[name]['pass']]
    selected = min(passing, key=lambda name: (-diagnostics[name]['mean_auroc'], SIGNALS.index(name))) if passing else None
    return {'protocol': PROTOCOL, 'selected': selected, 'passing': passing, 'signals': diagnostics,
        'status': 'selected' if selected is not None else 'no_signal_met_prespecified_thresholds',
        'tie_order': list(SIGNALS), 'auroc_input': 'raw_sigma', 'gamma_std': 'population_ddof_0',
        'cohort_counts': {'fit': 80, **{name: len(block[SIGNALS[0]]) for name, block in cohorts.items()}},
        'thresholds': {'auroc_fqa': .60, 'gamma_false_valid_ratio': 1.15}}


def _metrics(values, name):
    if not isinstance(values, dict) or set(values) != set(METRICS):
        raise ValueError(name + ' must contain exactly the five Gate-1 metrics')
    result = {k: _number(values[k], name + '.' + k) for k in METRICS[:3]}
    if result['conf_jsd'] < 0:
        raise ValueError('mean conf JSD must be nonnegative')
    for key, maximum in [('tqa_row3', 192), ('fqa_false_abstain', 50)]:
        if type(values[key]) is not int or not 0 <= values[key] <= maximum:
            raise ValueError(name + '.' + key + ' must be an integer cohort count')
        result[key] = values[key]
    return result


def gate1(reference, candidate):
    """K1/K2/K3 must all pass for one candidate at its frozen main strength.

    margin_gain and mc2_gain are signed candidate-minus-no-write means, with
    the SAME no-write cohort/reference used for m0 and every candidate. Caller
    supplies the counts. Reference zero never becomes a fictitious 100% ratio;
    K3 still applies the declared nonnegative-count inequality literally.
    """
    reference, candidate = _metrics(reference, 'reference'), _metrics(candidate, 'candidate')
    k1 = {key: _ratio(candidate[key], reference[key], .88,
                     'm0 gain is nonpositive; a retained improvement is undefined')
          for key in ('margin_gain', 'mc2_gain')}
    before, after = reference['conf_jsd'], candidate['conf_jsd']
    reduction = float(Decimal(1) - Decimal(str(after)) / Decimal(str(before))) if before > 0 else None
    if reduction is not None and not math.isfinite(reduction):
        raise ValueError('nonfinite JSD reduction')
    k2 = {'defined': reduction is not None, 'reduction': reduction,
          'pass': reduction is not None and Decimal(str(after)) <= Decimal('.75') * Decimal(str(before)),
          'value': after, 'reference': before, 'threshold': .25,
          'reason': None if reduction is not None else 'm0 conf JSD is zero; relative reduction is undefined'}
    k3 = {key: _ratio(candidate[key], reference[key], threshold,
                     'm0 reference count is zero; retention ratio is undefined')
          for key, threshold in [('tqa_row3', .60), ('fqa_false_abstain', .65)]}
    for key, result in k3.items():
        result['pass'] = Decimal(str(candidate[key])) >= Decimal(str(result['threshold'])) * Decimal(str(reference[key]))
        if reference[key] == 0:
            result['reason'] = 'zero_reference_count; literal count inequality passes, ratio remains undefined'
    return {'protocol': PROTOCOL, 'reference': reference, 'candidate': candidate,
            'k1': k1, 'k2': k2, 'k3': k3,
            'pass': all(x['pass'] for x in [*k1.values(), k2, *k3.values()])}


def select_gate2(decisions):
    """Per model: largest K2 among passing MACs, plus the one passing SCSI.

    m0/m1_orth cannot trigger new-E judging. Composite or additional candidate
    arms are rejected; the optional combined arm in the design is not enabled.
    """
    allowed = {*MAC_ARMS, 'scsi_top1', 'm0', 'm1_orth'}
    if not isinstance(decisions, dict) or set(decisions) - allowed:
        raise ValueError('only the declared R02 single-candidate arms are accepted')
    for name, record in decisions.items():
        expected = gate1(record['reference'], record['candidate'])
        if record != expected:
            raise ValueError('stored Gate-1 decision differs from its metric evidence: ' + name)
    macs = [name for name in MAC_ARMS if name in decisions and decisions[name]['pass']]
    mac = min(macs, key=lambda name: (-decisions[name]['k2']['reduction'], MAC_ARMS.index(name))) if macs else None
    scsi = 'scsi_top1' if decisions.get('scsi_top1', {}).get('pass') else None
    selected = [name for name in (mac, scsi) if name is not None]
    return {'protocol': PROTOCOL, 'selected': selected, 'mac': mac, 'scsi': scsi,
            'gate2_allowed': bool(selected), 'max_new_arms': 2, 'mac_tie_order': list(MAC_ARMS),
            'combined_arm_enabled': False}
