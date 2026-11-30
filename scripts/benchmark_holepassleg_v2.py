#!/usr/bin/env python3
"""One isolated cell of the 250/500 Hz x 8192/16384 PPO throughput comparison."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time

from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--physics-hz',type=int,choices=(250,500),required=True)
parser.add_argument('--num_envs',type=int,choices=(8192,16384),required=True)
parser.add_argument('--warmup-iterations',type=int,default=2)
parser.add_argument('--measured-iterations',type=int,default=4)
parser.add_argument('--output-dir',type=Path,required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.io import dump_yaml
from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
import agent_tasks  # noqa: F401
from agent_tasks.direct.wheelbipe.holepassleg_v2.env_cfg import HolepassV2PPORunnerCfg

torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.deterministic=False
torch.backends.cudnn.benchmark=False


class BenchmarkRunner(OnPolicyRunner):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.timings=[]

    def log(self,locs,*a,**kw):
        collection=float(locs['collection_time']);learning=float(locs['learn_time'])
        row=dict(iteration=int(locs['it']),collection_s=collection,learning_s=learning,
                 iteration_s=collection+learning,samples_per_s=self.env.num_envs*self.num_steps_per_env/(collection+learning))
        self.timings.append(row)
        print('BENCHMARK_ITERATION='+json.dumps(row),flush=True)
        super().log(locs,*a,**kw)


def main():
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    cfg=parse_env_cfg('Robotics-Dogleg-Holepass-v2',device=args.device,num_envs=args.num_envs)
    cfg.sim.dt=1./args.physics_hz
    cfg.decimation=args.physics_hz//50
    cfg.sim.render_interval=cfg.decimation
    cfg.contact_sensor.update_period=cfg.sim.dt
    cfg.seed=42
    agent=HolepassV2PPORunnerCfg()
    agent.seed=42;agent.device=args.device
    assert agent.num_steps_per_env==24 and cfg.training_progress_steps_per_iteration==24
    assert abs(cfg.sim.dt*cfg.decimation-.02)<1e-10
    dump_yaml(str(output/'env.yaml'),cfg);dump_yaml(str(output/'agent.yaml'),agent)
    start=time.perf_counter()
    env=gym.make('Robotics-Dogleg-Holepass-v2',cfg=cfg)
    wrapped=RslRlVecEnvWrapper(env)
    runner=BenchmarkRunner(wrapped,agent.to_dict(),log_dir=str(output/'ppo'),device=args.device)
    setup=time.perf_counter()-start
    samples=[];stop=threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                line=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()[0]
                memory,util=map(float,line.split(','))
                samples.append(dict(memory_MiB=memory,utilization_percent=util))
            except (subprocess.SubprocessError,ValueError,OSError):
                pass
            stop.wait(2.)

    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    torch.cuda.reset_peak_memory_stats()
    try:
        runner.learn(num_learning_iterations=args.warmup_iterations+args.measured_iterations,
                     init_at_random_ep_len=True)
    finally:
        stop.set();thread.join(timeout=6)
    measured=runner.timings[args.warmup_iterations:]
    assert len(measured)==args.measured_iterations
    summary={}
    for key in ('collection_s','learning_s','iteration_s','samples_per_s'):
        values=[r[key] for r in measured]
        summary[key]=dict(mean=statistics.mean(values),median=statistics.median(values),
                          min=min(values),max=max(values),stdev=statistics.stdev(values) if len(values)>1 else 0.)
    result=dict(task='Robotics-Dogleg-Holepass-v2',num_envs=args.num_envs,physics_hz=args.physics_hz,
                policy_hz=50,decimation=cfg.decimation,num_steps_per_env=24,rollout_duration_s=.48,
                samples_per_iteration=args.num_envs*24,seed=42,warmup_iterations=args.warmup_iterations,
                measured_iterations=args.measured_iterations,setup_time_s=setup,summary=summary,
                peak_total_gpu_memory_MiB=max(r['memory_MiB'] for r in samples),
                mean_gpu_utilization_percent=statistics.mean(r['utilization_percent'] for r in samples),
                peak_torch_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                timings=runner.timings,production_config_modified=False)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('BENCHMARK_RESULT='+json.dumps(result),flush=True)
    env.close()


try:main()
finally:app.close()
