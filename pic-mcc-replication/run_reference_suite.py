"""Run feasible label references serially, then compare all prediction fields."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from run_prediction_suite import HERE, atomic_json, execute

DEST=HERE/'reference-suite-100-400'


def main():
    plan=json.loads((DEST/'plan.json').read_text())
    outcomes=[]
    for record in plan['records']:
        state=json.loads((DEST/f'{record["run_name"]}.json').read_text())
        if state['status']=='queued':
            if (HERE/'runs'/record['run_name']).exists() or (HERE/f'{record["run_name"]}.log').exists():
                raise FileExistsError(f'Refusing overwrite: {record["run_name"]}')
    for record in plan['records']:
        path=DEST/f'{record["run_name"]}.json'
        state=json.loads(path.read_text())
        atomic_json(DEST/'status.json',dict(status='running',pid=os.getpid(),total=80,
                    current=record['run_name'],finished=outcomes))
        if state['status']!='queued':
            outcomes.append(state);continue
        # Wait for other workloads to release memory; never start multiple references.
        while True:
            available=next(float(s.split()[1])/1024**2 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
            if available>=record['estimated_peak_GiB']+8:break
            atomic_json(path,{**record,'status':'waiting_memory','available_GiB':available})
            time.sleep(30)
        if shutil.disk_usage(HERE).free<3*2**30:
            result={**record,'status':'blocked_disk','reason':'Less than 3 GiB free for final output'}
            atomic_json(path,result);outcomes.append(result);continue
        try:
            result=execute({**record,'memory_budget_GiB':150,'final_only':True},DEST)
        except Exception as exc:
            result={**record,'status':'failed','error':repr(exc)}
            atomic_json(path,result)
        result.update(sample_index=record['sample_index'],ppc=record['ppc'])
        if result['status'].startswith('complete'):
            analyzed=subprocess.run([sys.executable,str(HERE/'compare_reference_fields.py'),
                                     '--index',str(record['sample_index'])])
            result['comparison_exit_code']=analyzed.returncode
        atomic_json(path,result)
        outcomes.append(result)
    blocked=any(r['status'].startswith('blocked') for r in outcomes)
    failed=any(r['status']=='failed' or r.get('comparison_exit_code',0)!=0 for r in outcomes)
    status='failed' if failed else ('partial_memory_or_disk_blocked' if blocked else 'complete')
    atomic_json(DEST/'status.json',dict(status=status,total=80,finished=outcomes))


if __name__=='__main__':
    main()
