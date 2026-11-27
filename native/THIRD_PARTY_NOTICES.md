# Format compatibility references

The separate `stage_ans.cpp` decoder follows the integer rANS64 representation and four-bit escape-symbol format used by LIC-HPCM. It does not modify or replace the preserved upstream source or its native binaries.

- LIC-HPCM: https://github.com/lyq133/LIC-HPCM, MIT license. The exact upstream license remains at `third_party/lic-hpcm/LICENSE`.
- Fabian Giesen, ryg_rans: https://github.com/rygorous/ryg_rans. The original license and algorithm references remain in the upstream `third_party/ryg_rans/rans64.h` header.

The new implementation adds checked reads, independent decoder states, serial lookup controls and released-GIL OpenMP decoding. Parallel rANS and table-based CDF lookup are established implementation techniques; neither is claimed as a new research contribution.
