"""Parallel simulator evaluation with fixed seeds and serial-shape policy inference."""

from collections import deque
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import time

import imageio.v2 as imageio
import numpy as np


def _simulator(connection,task,horizon,ids,seed):
    """Replay serial reset history before each assigned official state.

    LIBERO accumulates articulation initializers across hard resets. Replaying
    skipped resets preserves the established serial evaluator's fixture sampling
    without changing the simulator or any research run.
    """
    from rl_project.report_native_env import ReportNativeEnv
    env=None
    try:
        env=ReportNativeEnv(task,'official50',horizon)
        connection.send(('ready',env.instruction))
        cursor=0
        while True:
            command,payload=connection.recv()
            if command=='close':break
            if command=='reset':
                index=payload
                if index<cursor:raise ValueError('Reset history must advance monotonically')
                while cursor<=index:
                    sid=ids[cursor]
                    result=env.reset(seed=seed+sid,options={'initial_state_id':sid})[0]
                    cursor+=1
            elif command=='step':result=env.step(payload)
            else:raise ValueError(command)
            connection.send(('ok',result))
    except BaseException as exc:
        try:connection.send(('error',repr(exc)))
        except (BrokenPipeError,EOFError):pass
        raise
    finally:
        if env is not None:env.close()
        connection.close()


def _receive(connection):
    """Fail explicitly if a worker crashes or stops responding."""
    if not connection.poll(180):raise TimeoutError('Evaluation worker did not respond in 180 seconds')
    status,result=connection.recv()
    if status=='error':raise RuntimeError(result)
    return result


def _write(path,data):
    """Publish only whole JSON records while episodes finish out of order."""
    temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def evaluate_parallel(model,norm,encoder,task,horizon,output,ids,video_ids,seed,workers=4,scope=None):
    """Batch frozen image encoding while keeping policy calls at batch size one.

    This preserves the established policy arithmetic shape. Environments run in
    separate processes, with exactly the same reset seed and official state IDs.
    The last short batch follows the frozen encoder's existing padding-eight path.
    """
    ids=list(ids)
    if not ids or len(ids)!=len(set(ids)) or any(i not in range(50) for i in ids):
        raise ValueError('Require distinct official initial states')
    if workers<1 or workers>16:raise ValueError('Explicit worker count must be 1..16')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    count=min(workers,len(ids));context=mp.get_context('spawn');connections=[];processes=[]
    np_state,py_state=np.random.get_state(),random.getstate()
    rms=norm.obs_rms['state'];rms_before=(rms.count,rms.mean.copy(),rms.var.copy())
    started=time.time();rows=[];active={};queue=deque(ids)
    model.policy.set_training_mode(False)

    def frame(obs):
        """Use precisely the policy's two native224 images for recordings."""
        return np.concatenate([obs[k].transpose(1,2,0) for k in ('agentview','wrist')],axis=1)

    def start_slots(slots):
        """Assign queued initial states without automatic reset or hidden episodes."""
        assigned=[]
        for slot in slots:
            if not queue:break
            sid=queue.popleft();connections[slot].send(('reset',ids.index(sid)));assigned.append((slot,sid))
        for slot,sid in assigned:
            obs=_receive(connections[slot]);writer=imageio.get_writer(output/f'state{sid}.mp4',fps=20) if sid in video_ids else None
            active[slot]=dict(sid=sid,obs=obs,writer=writer,states=[obs['state'].copy()],actions=[],successes=[False])
            if writer:writer.append_data(frame(obs))

    try:
        for _ in range(count):
            parent,child=context.Pipe();proc=context.Process(target=_simulator,args=(child,task,horizon,ids,seed))
            proc.start();child.close();connections.append(parent);processes.append(proc)
        instructions=[_receive(c) for c in connections]
        if len(set(instructions))!=1:raise AssertionError('Worker task instructions differ')
        start_slots(range(count))
        while active:
            slots=sorted(active)
            raw={key:np.stack([active[i]['obs'][key] for i in slots]) for key in active[slots[0]]['obs']}
            features=encoder.encode_observations(norm.normalize_obs(raw),[instructions[i] for i in slots])
            actions=[]
            for row in range(len(slots)):
                single={key:value[row:row+1] for key,value in features.items()}
                actions.append(model.predict(single,deterministic=True)[0][0])
            for slot,action in zip(slots,actions):connections[slot].send(('step',action))
            vacancies=[]
            for slot,action in zip(slots,actions):
                record=active[slot];obs,reward,terminated,truncated,info=_receive(connections[slot])
                assert info['is_success']==terminated and reward==float(terminated)
                record['obs']=obs;record['actions'].append(action.copy());record['states'].append(obs['state'].copy());record['successes'].append(terminated)
                if record['writer']:record['writer'].append_data(frame(obs))
                if not (terminated or truncated):continue
                sid=record['sid'];steps=len(record['actions']);assert terminated or steps==horizon
                trace=output/f'state{sid}.npz'
                np.savez_compressed(trace,actions=np.stack(record['actions']),state=np.stack(record['states']),success=np.asarray(record['successes']))
                video_frames=None
                if record['writer']:
                    record['writer'].close();record['writer']=None
                    with imageio.get_reader(output/f'state{sid}.mp4') as reader:video_frames=reader.count_frames()
                    assert video_frames==steps+1
                rows.append(dict(initial_state_id=sid,repeat=0,seed=seed+sid,steps=steps,success=bool(terminated),
                                 timeout=bool(truncated),return_value=float(terminated),video=f'state{sid}.mp4' if sid in video_ids else None,
                                 video_frames=video_frames,trace=trace.name,trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest()))
                del active[slot];vacancies.append(slot)
            if vacancies:
                ordered=sorted(rows,key=lambda r:ids.index(r['initial_state_id']))
                result=dict(complete=len(rows)==len(ids),task=task,policy_steps=int(model.num_timesteps),episodes=ordered,
                            planned_episodes=len(ids),completed_episodes=len(rows),successes=sum(r['success'] for r in rows),
                            success_rate=float(np.mean([r['success'] for r in rows])),mean_return=float(np.mean([r['return_value'] for r in rows])),
                            elapsed_seconds=time.time()-started,official_success=True,action_selection='deterministic',
                            unique_initial_states=len(ids),repeat_count=1,scope=scope or 'parallel official50; includes training states',
                            evaluation_workers=count,policy_inference_batch_size=1,encoder_batch_size=8,reset_history='replay_serial_prefix_v1')
                _write(output/'summary.json',result);start_slots(vacancies)
        encoder.assert_frozen()
        assert rms.count==rms_before[0] and np.array_equal(rms.mean,rms_before[1]) and np.array_equal(rms.var,rms_before[2])
        return result
    finally:
        for record in active.values():
            if record['writer']:record['writer'].close()
        for connection,proc in zip(connections,processes):
            if proc.is_alive():
                try:connection.send(('close',None))
                except (BrokenPipeError,EOFError):pass
        for connection,proc in zip(connections,processes):
            proc.join(timeout=5)
            if proc.is_alive():proc.terminate();proc.join(timeout=5)
            connection.close()
        np.random.set_state(np_state);random.setstate(py_state)
