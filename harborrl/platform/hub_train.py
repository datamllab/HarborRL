"""Run upstream Slime with the job's rollout environment on Ray workers."""
import os
import runpy
import sys
from pathlib import Path

from harborrl.platform.ray_cluster import initialize_ray, rollout_environment


def main():
    if os.environ.get('NUM_NODES') == '4':
        # The verified membership must travel with the actual Slime args.
        from harborrl.platform.profile_train import main as driver
        return driver()
    initialize_ray(rollout_environment(os.environ))
    entry = Path(os.environ['SLIME_DIR']) / 'train.py'
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
