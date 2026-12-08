"""Run a four-method, counterbalanced comparison at both production resolutions."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
POLICY=HERE.parent
ROOT=POLICY.parents[1]
MODEL=POLICY/'pass_policy_int8.bin'
CASES=[('parts',1920,1080),('chair',1920,1080),('chair',3840,2160),('parts',3840,2160)]
METHODS=('stock','dense','wide','narrow')


def main(build,out):
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!='e5e752a591afbb99a121ef8d850c409556d5993041f3a7f11c9413b994ebfce2':
        raise ValueError('Unexpected policy checkpoint')
    if not (build/'target/release/smooth').exists():
        subprocess.run([sys.executable,POLICY/'production/build_production.py',build],check=True)
        subprocess.run([sys.executable,POLICY/'smooth/build_smooth.py',build],check=True)
    subprocess.run([sys.executable,HERE/'build.py',build],check=True)
    fixtures=out/'fixtures';fixtures.mkdir(parents=True,exist_ok=True)
    for name in ('parts','chair'):
        shutil.copyfile(POLICY/'production'/f'{name}.jolt',fixtures/f'{name}.jolt')
    shutil.copyfile(ROOT/'bench/cc0_assets/SheenChair.glb',fixtures/'SheenChair.glb')
    for name,w,h in CASES:
        subprocess.run([build/'target/release/boundary',fixtures/f'{name}.jolt',out/f'{name}-{w}',MODEL,str(w),str(h),'4'],check=True)


if __name__=='__main__':
    main(*(Path(a).resolve() for a in sys.argv[1:]))
