"""Run stock, hard and feathered budgets on the production stress case and held-out chair."""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
POLICY=HERE.parent
ROOT=POLICY.parents[1]
MODEL=POLICY/'pass_policy_int8.bin'
CASES=[('parts',1920,1080,2),('chair',1920,1080,2),('parts',3840,2160,1)]


def main(build,out):
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()=='e5e752a591afbb99a121ef8d850c409556d5993041f3a7f11c9413b994ebfce2'
    out.mkdir(parents=True,exist_ok=True)
    fixtures=out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    for name in ('parts','chair'):
        shutil.copyfile(POLICY/'production'/f'{name}.jolt',fixtures/f'{name}.jolt')
    shutil.copyfile(ROOT/'bench/cc0_assets/SheenChair.glb',fixtures/'SheenChair.glb')
    subprocess.run([sys.executable,POLICY/'production/build_production.py',build],check=True)
    subprocess.run([sys.executable,HERE/'build_smooth.py',build],check=True)
    for name,w,h,rounds in CASES:
        subprocess.run([build/'target/release/smooth',fixtures/f'{name}.jolt',out/f'{name}-{w}',MODEL,str(w),str(h),str(rounds)],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.build.resolve(),a.out.resolve())
