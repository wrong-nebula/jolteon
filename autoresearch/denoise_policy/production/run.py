"""Run paired production frames on a Colab CPU runtime from the bundled checkout."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MODEL=HERE.parent/'pass_policy_int8.bin'
SHA='e5e752a591afbb99a121ef8d850c409556d5993041f3a7f11c9413b994ebfce2'
# Case order alternates subjects and starting methods. Resolution and sample count
# are fixed before observing any timings. Each tuple ends in the number of pairs.
CASES=[('parts',1920,1080,4,4),('chair',1920,1080,4,4),
       ('chair',3840,2160,4,2),('parts',3840,2160,4,2),('parts',1920,1080,16,2)]

def main(build, out):
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==SHA
    out.mkdir(parents=True,exist_ok=True)
    fixtures=out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    for name in ['chair','parts']:
        shutil.copyfile(HERE/f'{name}.jolt',fixtures/f'{name}.jolt')
    shutil.copyfile(ROOT/'bench/cc0_assets/SheenChair.glb',fixtures/'SheenChair.glb')
    subprocess.run([sys.executable,HERE/'build_production.py',build],check=True)
    for i,(name,w,h,spp,pairs) in enumerate(CASES):
        folder=out/f'{name}-{w}x{h}-{spp}spp'
        if (folder/'frames.done').exists():
            continue
        if (folder/'seconds.csv').exists():
            raise RuntimeError(f'Inspect partial timings before retrying {folder}')
        subprocess.run([build/'target/release/pilot','frames',fixtures/f'{name}.jolt',folder,
                        MODEL,str(w),str(h),str(spp),str(i%2),str(pairs)],check=True)
        (folder/'frames.done').touch()

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
