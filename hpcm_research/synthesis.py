"""Terminal-synthesis variants that leave every entropy decision untouched.

g_s runs once, after all entropy calls, and nothing reads its output back.
Only a copy is changed; the exact FP32 module and the caller's latent stay as is.
Both variants reduce arithmetic precision, so pixels are not bit-identical to
exact synthesis: measure the distortion change.

Memory layout is deliberately absent: channels-last alone gave no speedup. The
gain first attributed to it came from TF32, which torch.backends.cudnn.flags()
enables by default.
"""
import copy

import torch

# name -> (dtype, allow cuDNN TF32 convolutions inside the call)
VARIANTS = {'tf32': (torch.float32, True), 'fp16': (torch.float16, False)}


class Synthesis(torch.nn.Module):
    def __init__(self, exact, name):
        super().__init__()
        self.dtype, self.tf32 = VARIANTS[name]
        self.synthesis = copy.deepcopy(exact).to(dtype=self.dtype).eval()

    def forward(self, latents):
        # Scoped to this call: the exact decoder keeps TF32 disabled.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=self.tf32):
            return self.synthesis(latents.to(self.dtype)).float()
