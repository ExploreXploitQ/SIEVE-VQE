"""Summarize optimizer objective work separately from backend observations."""
import json
from campaign_optimizer import optimizer_key, optimizer_name
from pathlib import Path


def summarize(case):
    path=Path(case)/f'{optimizer_key()}_evaluations.jsonl'
    totals={name:dict(calls=0,seconds=0.) for name in ('objective','gradient_probe','calibration_probe')}
    gradients=0;terminations=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:continue  # Interrupted last append.
            kind=row['event']
            if kind in totals:
                totals[kind]['calls']+=1;totals[kind]['seconds']+=row['seconds']
            elif kind=='gradient':gradients+=1
            elif kind=='finish':terminations.append(dict(optimizer_call=row['optimizer_call'],status=row['status'],counts=row['counts']))
    for value in totals.values():
        value['mean_seconds']=value['seconds']/value['calls'] if value['calls'] else None
    trace=Path(case)/'optimization_trace.jsonl'
    iterations=[];parameter_counts=set();trace_calls=0;trace_seconds=0.
    if trace.exists():
        for line in trace.read_text().splitlines():
            try: row=json.loads(line)
            except json.JSONDecodeError: continue
            if 'parameter_count' in row: parameter_counts.add(row['parameter_count'])
            if row['event']=='iteration': iterations.append(row['seconds'])
            if row['event']=='energy_evaluation':
                trace_calls+=1;trace_seconds+=row['seconds']
    return dict(parameter_counts=sorted(parameter_counts),
                trace_energy_calls=trace_calls,trace_energy_seconds=trace_seconds,
                accepted_iterations=len(iterations),iteration_seconds=iterations,
                trace_file='optimization_trace.jsonl',optimizer=optimizer_name(),scope='Completed scalar objective calls inside the selected optimizer; excludes ADAPT pool selection, initialization, readout. Objective timing includes its bookkeeping. Not pure CUDA kernel time.',
                evaluations=totals,gradient_calls=gradients,terminations=terminations)
