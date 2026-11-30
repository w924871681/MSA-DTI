"""One-shot continuation of the currently authorized run, not a scheduled task."""
import json,time,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
for _ in range(1080):
    try:s=json.loads((R/'outputs/status.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):time.sleep(10);continue
    if s['phase']=='FAILED':raise RuntimeError(s)
    if s['phase']=='SCORING_COMPLETE':
        p=subprocess.run([sys.executable,'-B','src/postprocess.py'],cwd=R)
        if p.returncode:raise RuntimeError('Postprocessing failed; preserve logs and resume saved outputs')
        break
    time.sleep(10)
else:raise TimeoutError('Run did not become ready within three hours')
