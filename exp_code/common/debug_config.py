"""Resolve original batch identity from full or compact debugger plans."""


def resolve_batch(config, case_id):
    task = case_id.split(':')[0]
    matches = [(batch, i) for batch in config.get('additional_batches', [])
               for i, case in enumerate(batch['cases']) if case['id'] == case_id]
    if len(matches) > 1:
        raise ValueError('Case occurs in multiple additional batches')
    if matches:
        batch, focus = matches[0]
        if (len(batch['cases']) != 4 or batch['task'] != task
                or any(c['id'].split(':')[0] != task for c in batch['cases'])
                or len({c['id'] for c in batch['cases']}) != 4):
            raise ValueError('Invalid original additional batch')
        if any(c['id'] == case_id for c in config.get('plans', {}).get(task, {}).get('cases', [])):
            raise ValueError('Ambiguous case identity')
        return batch['cases'], focus, config['seed'] + batch['seed_offset'] + batch['batch_index']
    plan = config['plans'][task]
    cases = plan['cases']
    at = next((i for i, case in enumerate(cases) if case['id'] == case_id), None)
    if at is None:
        raise ValueError('Unknown case ID')
    start = (at // 4) * 4
    batch = cases[start:start + 4]
    if len(batch) != 4:
        raise ValueError('Debugger requires the complete original four-case batch')
    task_offset = plan.get('seed_offset', list(config['plans']).index(task) * 100000)
    batch_index = plan.get('batch_index_offset', 0) + start // 4
    return batch, at % 4, config['seed'] + task_offset + batch_index
