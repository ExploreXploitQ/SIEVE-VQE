"""Expand fixed ansatz patterns without duplicating adaptive operator pools."""
ADAPTIVE_METHODS = frozenset(('adapt-vqe', 'sieve-adapt-vqe', 'cluster-vqe', 'edef-adapt-vqe'))
ENTANGLEMENTS = ('linear', 'reverse_linear')


def expand_jobs(campaign):
    jobs = campaign['jobs']
    # Historical manifests remain usable by diagnostics and old result readers.
    if 'entanglements' not in campaign:
        return jobs
    patterns = campaign['entanglements']
    if not patterns or len(set(patterns)) != len(patterns) or any(p not in ENTANGLEMENTS for p in patterns):
        raise ValueError('entanglements must select linear and/or reverse_linear without duplicates')
    expanded = []
    seen = set()
    for job in jobs:
        for pattern in ('adapt',) if job['method'] in ADAPTIVE_METHODS else patterns:
            identity = (job['method'], job['protein_id'], pattern)
            if identity in seen:
                raise ValueError(f'Duplicate campaign job: {identity}')
            seen.add(identity)
            expanded.append(dict(job, entanglement=pattern))
    return expanded
