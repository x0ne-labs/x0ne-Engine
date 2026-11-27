== bench/results/2026-11-03-h100-tdx-cc-core/README.md
-- none key key+log: the dated record of that run (download.tsv in its directory); "pinned" is the run's size and SHA-256 of each file; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
## Method The model: qwen3:8b, Qwen/Qwen3-8B at the catalog's revision, BF16, downloaded in the VM, 16,381,561,725 bytes in 63 s, each file checked against the size and SHA-256 the run pinned before any load (download.tsv).

-- none key key+log: the dated record of that run (download.tsv in its directory); "pinned" is the run's size and SHA-256 of each file; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The model: qwen3:8b, Qwen/Qwen3-8B at the catalog's revision, BF16, downloaded in the VM, 16,381,561,725 bytes in 63 s, each file checked against the size and SHA-256 the run pinned before any load (download.tsv).

-- none key key+log: the dated record of that run (m1-ccprobe.json); "pinned" is page-locked host memory; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The CC probe (m1-ccprobe.json), before the model: a pinned host allocation, launches, 4-byte and 256 MiB copies, pageable and pinned, a BF16 GEMM and an HBM read, five repetitions each, in CC mode.

-- none key key+log: the code it describes (bench/results/2026-11-03-h100-tdx-cc-core/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
- The CC probe: pinned_host granted; over 256 MiB, pinned copies at 7.05 GB/s to the GPU and 7.23 GB/s from it, pageable ones at 7.59 and 6.27; a BF16 GEMM at 800.9 TFLOPS and an HBM read at 3,093 GB/s (medians of five).
