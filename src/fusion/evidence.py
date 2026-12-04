def filter_evidence(raw, configs):
    """Retain timestamped evidence and explicitly expose conflicting class estimates."""
    filtered = {}
    for name, rows in raw.items():
        if name in ('silero_vad','whisper'):
            filtered[name] = rows
            continue
        cfg = configs[name]
        output = []
        for row in rows:
            item = {'start':row['start'], 'end':row['end'], 'uncertain_estimate':name != 'beats'}
            if row.get('status') == 'skipped':
                item.update(status='skipped',reason=row.get('reason','insufficient_audio'))
                output.append(item)
                continue
            for field in (['age','gender'] if name == 'wavlm' else ['scores']):
                scores = row.get(field, {})
                thresholds = cfg.get('thresholds', {})
                if name == 'beats' and thresholds and set(thresholds) != set(scores):
                    raise ValueError('Per-class thresholds must cover the complete BEATs vocabulary')
                accepted = {k:v for k,v in scores.items() if v >= thresholds.get(k, cfg['threshold'])}
                item[field] = accepted
                if name == 'beats':
                    item['caption_thresholds'] = {k:thresholds.get(k,cfg['threshold']) for k in accepted}
                else:
                    # Preserve complete validated distributions for the reference
                    # caption aggregation; UI confidence filtering is unchanged.
                    item.setdefault('caption_distributions',{})[field] = dict(scores)
                if name != 'beats' and len(accepted)>1: item['ambiguous'] = True
            output.append(item)
        filtered[name] = output
    return filtered
