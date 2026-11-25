"""Read-only GPU readiness check, including another user's SGLang startup before CUDA allocation."""
import argparse,csv,io,json,os,pwd,subprocess,time
from pathlib import Path

def process(pid):
    root=Path('/proc')/str(pid)
    try:
        uid=root.stat().st_uid
        state=(root/'stat').read_text().rpartition(')')[2].split()
        args=(root/'cmdline').read_bytes().decode(errors='replace').split('\0')
        return dict(pid=pid,uid=uid,owner=pwd.getpwuid(uid).pw_name,ppid=int(state[1]),args=args)
    except (FileNotFoundError,PermissionError,ProcessLookupError,KeyError):return None

def query(fields,kind='gpu'):
    text=subprocess.check_output(['nvidia-smi','--id=0',f'--query-{kind}='+fields,'--format=csv,noheader,nounits'],text=True)
    return [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text)) if row]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--minimum-free-mib',type=int,default=4096);p.add_argument('--output',type=Path);a=p.parse_args()
    assert a.minimum_free_mib>0
    total,free,used=map(int,query('memory.total,memory.free,memory.used')[0])
    compute=[];ancestors=set()
    for pid,memory in query('pid,used_memory','compute-apps'):
        pid=int(pid);info=process(pid);compute.append(dict(pid=pid,used_memory_mib=int(memory),owner=info['owner'] if info else 'unavailable'))
        seen=set()
        while info and info['pid'] not in seen:
            seen.add(info['pid']);ancestors.add(info['pid']);info=process(info['ppid'])
    compute_pids={r['pid'] for r in compute};services=[]
    for root in Path('/proc').iterdir():
        if not root.name.isdigit():continue
        info=process(int(root.name))
        if not info or info['uid']==os.getuid():continue
        args=info['args'];launcher=any(arg in {'sglang.launch_server','sglang.serve'} for arg in args)
        scheduler=bool(args) and args[0].startswith('sglang::scheduler')
        if launcher or scheduler:
            allocated=info['pid'] in (ancestors if launcher else compute_pids)
            # Do not expose full command lines, which may contain unrelated service credentials.
            services.append(dict(pid=info['pid'],owner=info['owner'],kind='launcher' if launcher else 'scheduler',gpu_allocation_visible=allocated))
    starting=[r for r in services if not r['gpu_allocation_visible']]
    reasons=[]
    if free<a.minimum_free_mib:reasons.append('insufficient_free_gpu_memory')
    if starting:reasons.append('foreign_sglang_service_starting_without_visible_gpu_allocation')
    result=dict(ready=not reasons,reasons=reasons,minimum_free_mib=a.minimum_free_mib,total_mib=total,free_mib=free,used_mib=used,
        compute_processes=compute,foreign_sglang_services=services,observed_at=time.time(),
        scope='Read-only snapshot, not an exclusive resource reservation; no process signaled or changed')
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(0 if result['ready'] else 75)

if __name__=='__main__':main()
