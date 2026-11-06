"""Record stable comparison identity separately from transient session state."""

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
from uuid import UUID


ENVIRONMENT_KEYS = (
    'OMP_WAIT_POLICY', 'OMP_DYNAMIC', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
    'OMP_PROC_BIND', 'OMP_PLACES', 'OMP_SCHEDULE', 'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG',
    'PYTORCH_CUDA_ALLOC_CONF', 'NVIDIA_TF32_OVERRIDE',
)


def _gpu_uuid(value):
    # PyTorch 2.5.1 exposes _CUuuid whose string has no NVML GPU- prefix.
    return 'GPU-' + str(UUID(str(value).removeprefix('GPU-')))


def comparison_identity(torch):
    """Describe the actual active CUDA device and numerical configuration."""
    logical_device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(logical_device)
    # CUDA and NVML ordinals can differ, especially on identical-GPU hosts.
    # Query the UUID reported by the actual CUDA device instead of its ordinal.
    cuda_uuid = _gpu_uuid(properties.uuid)
    query = subprocess.check_output([
        'nvidia-smi', '--query-gpu=name,uuid,driver_version',
        '--format=csv,noheader,nounits', '--id=' + cuda_uuid,
    ], text=True)
    rows = list(csv.reader(query.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 3:
        raise RuntimeError('Cannot identify the active benchmark GPU')
    gpu_name, gpu_uuid, driver = [value.strip() for value in rows[0]]
    if gpu_name != properties.name or gpu_uuid != cuda_uuid:
        raise RuntimeError('NVIDIA device identity differs from the active CUDA device')
    cpuinfo = Path('/proc/cpuinfo').read_text()
    cpu_model = next((line.partition(':')[2].strip() for line in cpuinfo.splitlines()
                      if line.startswith('model name')), None)
    if not cpu_model:
        raise RuntimeError('Cannot identify benchmark CPU')
    return {
        'hardware': {'cpu_model': cpu_model, 'gpu_name': gpu_name,
                     'gpu_uuid': gpu_uuid, 'driver_version': driver,
                     'gpu_total_memory_bytes': properties.total_memory,
                     'gpu_capability': list(torch.cuda.get_device_capability(logical_device))},
        'threads': {'torch_num_threads': torch.get_num_threads(),
                    'torch_num_interop_threads': torch.get_num_interop_threads()},
        'environment': {name: os.environ.get(name) for name in ENVIRONMENT_KEYS},
        'python_version': platform.python_version(),
        'numerical_settings': {
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        },
    }


def session_state():
    """Transient observations are disclosed, never used as matching identity."""
    profile = Path('/sys/firmware/acpi/platform_profile')
    return {'utc': datetime.now(timezone.utc).isoformat(),
            'load_average': list(os.getloadavg()),
            'platform_power_profile': profile.read_text().strip() if profile.is_file() else None}
