"""Offline M5 experiment, single visible GPU, new workspace on each invocation."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

from pilot_verify import (
    DEFAULT_CACHE, DEFAULT_RESULTS, build_offline_nongpu_docker_command, stage_verified_private_copy,
)
from module_agent.experiments.mnist import (
    environment_command, evaluation_command, structured_stdout, train_command,
)

IMAGE = 'sha256:a7b310e18cbc7eb99d5f5aa093aaab25c280b47ae0573cde9b35a3656fa6a78c'


def main():
    DEFAULT_RESULTS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='gpu-', dir=DEFAULT_RESULTS))
    print(run, flush=True)
    workspace = run / 'workspace'
    metadata = stage_verified_private_copy(DEFAULT_CACHE, workspace)
    (run / 'inputs.json').write_text(json.dumps(metadata, indent=2))
    plan = SimpleNamespace(seed=0, epochs=2)
    output = workspace / 'outputs'
    results = dict(image=IMAGE, seed=plan.seed, epochs=plan.epochs, steps={})

    def execute(step, argv):
        name = f'm5-{run.name}-{step}'
        cmd = build_offline_nongpu_docker_command(
            image=IMAGE, repository_dir=workspace / 'repository', data_dir=workspace / 'data',
            outputs_dir=output, argv=argv, container_name=name,
        )
        cmd[2:2] = ['--gpus', 'device=0']
        log = run / f'{step}.log'
        start = time.monotonic()
        with log.open('w') as stream:
            try:
                proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                subprocess.run(['docker', 'rm', '-f', name], timeout=15)
                raise
        results['steps'][step] = dict(exit_code=proc.returncode, seconds=round(time.monotonic()-start, 3))
        text = log.read_text()
        print(step, results['steps'][step], text[-700:], flush=True)
        proc.check_returncode()
        return text

    results['environment'] = structured_stdout(execute('environment', environment_command()), 'MODULE_AGENT_ENV=')
    execute('train', train_command(plan))
    directory = output / 'pilot'
    rows = [line.split() for line in (directory / 'log000.out').read_text().splitlines()]
    if [r[0] for r in rows] != ['0', '1']:
        raise ValueError('Missing epoch evidence')
    checkpoint = hashlib.sha256((directory / 'model000.pth').read_bytes()).hexdigest()
    metrics = structured_stdout(execute('evaluate', evaluation_command(plan)), 'MODULE_AGENT_EVAL=')
    wrong = [int(s) for s in (directory / 'wrong000.txt').read_text().splitlines()]
    if not (metrics['checkpoint_sha256'] == checkpoint and metrics['evaluated_samples'] == 10000
            and len(set(wrong)) == len(wrong) == metrics['wrong'] == 10000 - metrics['correct']
            and all(0 <= i < 10000 for i in wrong)
            and metrics['correct'] / 100 == metrics['accuracy_percent'] == max(float(r[4]) for r in rows)):
        raise ValueError('Checkpoint evaluation does not match training evidence')
    results['metrics'] = metrics
    (run / 'verified.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
