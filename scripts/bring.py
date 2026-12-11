"""scripts/bring.py: one copy of the VM's results to runs/vm/reading (the copying only, nothing is computed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_ctl  # noqa: E402
import run_reading  # noqa: E402
import run_vm  # noqa: E402

print(f"  {run_vm.bring_home(gpu_ctl.vm()['ip'], run_reading.HOME, 0)[0]} files")
