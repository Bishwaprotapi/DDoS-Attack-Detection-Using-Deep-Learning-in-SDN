#!/bin/bash
# Full experiment execution (resumable: results/metrics/runs_cache.pkl caches every finished run).
cd "$(dirname "$0")/notebooks"
export SDN_MODE=full SDN_HEADLESS=1 PYTHONIOENCODING=utf-8
python -m jupyter nbconvert --to notebook --execute SDN_DDoS_Detection_Deep_Learning_Bishwaprotap_Ray.ipynb --output full_executed.ipynb --ExecutePreprocessor.timeout=-1
