"""Run matched user-array PIC cases and record exits, including native crashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomli
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent


def atomic_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def validate_output(record):
    directory=HERE/'runs'/record['run_name']
    with (directory/'initial-charge-validation.toml').open('rb') as f:
        audit=tomli.load(f)
    assert audit['max_abs_error_C_m3'] <= audit['tolerance_C_m3']
    outputs = record.get('field_outputs', [dict(file='final.h5', time_since_switch_s=record.get('time_since_switch_s',20e-12))])
    for output in outputs:
        validate_field(directory/output['file'], output['time_since_switch_s'])
    return audit


def validate_field(path, expected_time, expected_shape=(10240,1536)):
    with h5py.File(path) as f:
        np.testing.assert_allclose(f.attrs['time_since_switch_s'],expected_time,rtol=0,atol=1e-24)
        r,z=f['r'][:],f['z'][:]
        volume=2*np.pi*r*np.diff(r)[0]*np.diff(z)[0]
        for key in ('rho_raw','rho_filtered','electric_field_r','electric_field_z'):
            a=f[key][:]
            assert a.shape==expected_shape and np.isfinite(a).all(),key
            if key=='rho_raw':
                np.testing.assert_allclose(np.sum(a*volume),f.attrs['charge_raw_C'],rtol=1e-9,atol=1e-20)


def execute(record, dest):
    name=record['run_name']
    log=HERE/f'{name}.log'
    status=dest/f'{name}.json'
    started=time.time()
    env=os.environ.copy()
    env['PIC_THREADS']='8'
    with log.open('x') as f:
        proc=subprocess.Popen(['bash',str(HERE/'run.sh'),record['config']],
                              stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        report=dict(run_name=name,pid=proc.pid,status='starting',started_unix=started,log=str(log))
        while proc.poll() is None:
            if 'memory_budget_GiB' in record:
                try:
                    procstats=Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                    rss=next(float(s.split()[1])*1024 for s in procstats if s.startswith('VmRSS:'))
                    available=next(float(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
                    report['resident_GiB']=rss/2**30
                    report['peak_resident_GiB']=max(report.get('peak_resident_GiB',0),rss/2**30)
                    if rss>record['memory_budget_GiB']*2**30 or available<8*2**30:
                        report['resource_stop']='Resident memory budget exceeded or less than 8 GiB host memory available'
                        proc.terminate()
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            proc.kill();proc.wait()
                        break
                except (FileNotFoundError,StopIteration):
                    pass # The process may have exited between poll and /proc reads.
            progress=HERE/'runs'/name/'progress.toml'
            if progress.exists():
                with progress.open('rb') as p:report['progress']=tomli.load(p)
                report['status']='running'
            report['updated_unix']=time.time()
            atomic_json(status,report)
            time.sleep(10)
        report.update(status='failed',
                      exit_code=proc.returncode,elapsed_seconds=time.time()-started,
                      updated_unix=time.time())
        try:
            report['initial_charge_validation']=validate_output(record)
            warnings=[]
            if proc.returncode:
                warnings.append(f'Process exited {proc.returncode} after writing a validated final field')
            text=log.read_text(errors='replace')
            if 'Segmentation fault' in text or 'signal (' in text or 'pure virtual method called' in text:
                warnings.append('Native runtime error in log; final field separately validated')
            if not record.get('final_only',False) and len(list((HERE/'runs'/name).glob('[0-9]*.h5')))!=4:
                warnings.append('Intermediate HDF5 exports incomplete; native JLD snapshots may be available')
            report['warnings']=warnings
            report['status']='complete_with_warnings' if warnings else 'complete'
        except Exception as exc:
            report['validation_error']=str(exc)
            if 'resource_stop' in report:
                report['status']='blocked_memory_runtime'
        atomic_json(status,report)
        if report['status']=='failed':
            # The outer process records a native signal even if Julia cannot catch it.
            print(f'{name}: FAILED, exit {proc.returncode}; see {log}',flush=True)
        else:
            print(f'{name}: {report["status"]}',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices',nargs='+',type=int,default=[0])
    p.add_argument('--parallel',type=int,default=3)
    p.add_argument('--batch',default='')
    args=p.parse_args()
    dest=HERE/(f'prediction-suite-{args.batch}' if args.batch else 'prediction-suite')
    dest.mkdir(exist_ok=True)
    records=[]
    for index in args.indices:
        prefix=f'restormer_{args.batch}_sample{index}' if args.batch else f'restormer_sample{index}'
        manifest=json.loads((HERE/'inputs'/prefix/'manifest.json').read_text())
        for record in manifest['runs']:
            record['sample_index']=index
        records.extend(manifest['runs'])
    for record in records:
        if (HERE/'runs'/record['run_name']).exists() or (HERE/f'{record["run_name"]}.log').exists():
            raise FileExistsError(f'Refusing to rerun existing case {record["run_name"]}')
    atomic_json(dest/'status.json',dict(status='running',indices=args.indices,pid=os.getpid(),
                                       runs=[r['run_name'] for r in records]))
    for record in records:
        atomic_json(dest/f'{record["run_name"]}.json',dict(status='queued',run_name=record['run_name']))
    results=[]
    analyses=[]
    analyzed=set()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures={pool.submit(execute,record,dest):record for record in records}
        for future in as_completed(futures):
            record=futures[future]
            try:
                report=future.result()
            except Exception as exc:
                report=dict(run_name=record['run_name'],status='failed',error=repr(exc))
                atomic_json(dest/f'{record["run_name"]}.json',report)
            report['sample_index']=record['sample_index']
            results.append(report)
            index=record['sample_index']
            subset=[r for r in results if r['sample_index']==index]
            expected=sum(r['sample_index']==index for r in records)
            if len(subset)==expected and index not in analyzed:
                analyzed.add(index)
                if all(r['status'].startswith('complete') for r in subset):
                    proc=subprocess.run([sys.executable,str(HERE/'analyze_predictions.py'),'--index',str(index),'--batch',args.batch])
                    analyses.append(dict(index=index,exit_code=proc.returncode))
            atomic_json(dest/'status.json',dict(status='running',indices=args.indices,
                        pid=os.getpid(),total_runs=len(records),finished_runs=len(results),
                        results=results,analyses=analyses))
    good=all(r['status'].startswith('complete') for r in results)
    good=good and all(a['exit_code']==0 for a in analyses)
    warnings=any(r['status']=='complete_with_warnings' for r in results)
    status=('complete_with_warnings' if warnings else 'complete') if good else 'failed'
    atomic_json(dest/'status.json',dict(status=status,indices=args.indices,runs=results,analyses=analyses))


if __name__=='__main__':
    main()
