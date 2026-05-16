import sys
from pathlib import Path
ROOT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT.parents[3]))
from framework.runner import main

# Runner is required to emit `data/read_audit.log` — see framework/runner.py:_read_audit_log_append.
if __name__ == '__main__':
    if '--repo' not in sys.argv:
        sys.argv += ['--repo', str(Path(__file__).resolve().parent)]
    main()
