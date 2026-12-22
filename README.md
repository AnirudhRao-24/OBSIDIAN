# OBSIDIAN v4.0 (Chess Engine v4)

A native **C++20** 64-bit bitboard + AVX-512/AVX2 SIMD NNUE UCI chess engine built as the v4 successor to **ANVYRX (Chess Engine v3)**.

> **CCRL / CEGT Naming Note:** Another well-known open-source engine is already named **Obsidian** (by Gabriele Lombardo). If you submit v4 to public rating lists (CCRL, CEGT, MCERL), give your submission a distinct identifier (for example `OBSIDIAN-v4-Anirudh` or another unique name).

---

## Architecture Highlights

- **64-bit Bitboard & Magic Sliders Core (`src/bitboard.*`, `src/board.*`, `src/movegen.*`)**: Incremental Zobrist, pawn, minor, major, and non-pawn hashes; 32-bit packed moves; `CheckInfo` fast check detection; legal & pseudo-legal capture/quiet generators (including quiet underpromotions); verified perft (`4,865,609` at d5) and incremental unmake parity.
- **Native SIMD Pairwise NNUE (`src/nnue.*`, `obsidian.nnue`)**: Supports `CV3N` (`16 KB x 768 -> HL` Pairwise -> `8` output buckets, `QA=255`, `QB=64`, `SCALE=400`, trained `HL=2048` network) and `CV4N` multi-layer networks, with lazy Finny-table accumulator materialization, 64-byte aligned AVX-512 (`-march=native`) / AVX2 SIMD kernels, and scalar fallback.
- **Selective Search & Lazy SMP (`src/search.*`, `src/tt.hpp`)**:
  - 4-way 64-byte cache-line lockless atomic+XOR Transposition Table with age/bound/PV replacement
  - Staged `MovePicker` (TT -> good captures/SEE + Capture History -> killers -> countermove -> quiets via Quiet, Pawn, and 1/2/3/4/6-ply Continuation History + enemy pawn-threat awareness -> bad captures)
  - 7-table Correction History (Pawn, White/Black Non-Pawn, Minor, Major, and 1/2-ply Continuation)
  - Reverse Futility Pruning, Razoring, Null Move Pruning + verification, ProbCut, Internal Iterative Reduction, LMR (1024-scale fractional table + threat & `capHist`-scaled capture reductions), QSearch TT probing, Singular / Double / Triple / Negative extensions + Multi-Cut, and SPSA-tuned parameters
  - Multi-threaded `Threads` Lazy SMP (`1–64`) and `Hash` (`1–4096 MB`)
  - **Benchmarked Strength**: **`3561.7 ± 35.1` CCRL-scale Ordo** across 850 gauntlet/calibration games against `Koivisto 8.0/9.0` and `Berserk 11.1/12/13` (`tc=8+0.08`, single-thread)

---

## Commands You Can Run Yourself (PowerShell)

Run all commands below from inside `C:\Users\Indup\Downloads\Chess-Engine-v4`:

### 1. Build `obsidian.exe`
```powershell
cd C:\Users\Indup\Downloads\Chess-Engine-v4
powershell -ExecutionPolicy Bypass -File .\build.ps1
```
For a portable AVX2-only binary (if sharing across older CPUs without AVX-512):
```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -PortableAvx2
```

### 2. Run Internal Benchmark & Perft Sanity Checks
```powershell
cd C:\Users\Indup\Downloads\Chess-Engine-v4
.\obsidian.exe bench
```
Interactive UCI checks (`eval`, `perft`):
```powershell
@"
uci
isready
position startpos
eval
go perft 5
quit
"@ | .\obsidian.exe
```

### 3. Run Match Gauntlets (`fastchess` + `ordo`)
Using the tools and anchor engines in `..\Chess-Engine-v3\bench`:

**OBSIDIAN v4.0 vs ANVYRX v3.4.1 (Java):**
```powershell
cd C:\Users\Indup\Downloads\Chess-Engine-v3\bench
.\fastchess.exe `
  -engine cmd="C:\Users\Indup\Downloads\Chess-Engine-v4\obsidian.exe" name="OBSIDIAN_v4" `
  -engine cmd=java args="--add-modules jdk.incubator.vector -jar C:\Users\Indup\Downloads\Chess-Engine-v3\dist\anvyrx.jar" dir="C:\Users\Indup\Downloads\Chess-Engine-v3" name="ANVYRX_v3.4.1" `
  -each tc=10+0.1 option.Hash=64 option.Threads=1 `
  -openings file=8moves_v3.pgn format=pgn order=random `
  -games 2 -rounds 50 -repeat -concurrency 4 `
  -pgnout file=obsidian_vs_anvyrx.pgn
```

**OBSIDIAN v4.0 vs Koivisto 8.0 / Koivisto 9.0 (CCRL Anchors):**
```powershell
cd C:\Users\Indup\Downloads\Chess-Engine-v3\bench
.\fastchess.exe `
  -engine cmd="C:\Users\Indup\Downloads\Chess-Engine-v4\obsidian.exe" name="OBSIDIAN_v4" `
  -engine cmd=.\opponents\koivisto80.exe name="Koivisto_8.0" `
  -engine cmd=.\opponents\koivisto90.exe name="Koivisto_9.0" `
  -each tc=10+0.1 option.Hash=64 option.Threads=1 `
  -openings file=8moves_v3.pgn format=pgn order=random `
  -games 2 -rounds 60 -repeat -concurrency 4 `
  -pgnout file=obsidian_gauntlet.pgn

.\ordo.exe -a 0 -C anchors_v3_strong.csv -p obsidian_gauntlet.pgn -W -s 100
```

### 4. Train a Dedicated `obsidian.nnue` on Google Colab (Bullet CUDA)
1. Upload [colab/Train_OBSIDIAN_Bullet_Colab.ipynb](colab/Train_OBSIDIAN_Bullet_Colab.ipynb) to Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run **Cells 1 through 6** in order (checkpoints auto-backup every 5 superbatches to Google Drive under `obsidian_v4_ckpts` with lossless resume if Colab disconnects).
4. Cell 6 verifies parity against Bullet CUDA and downloads `obsidian.nnue`. Place it in `C:\Users\Indup\Downloads\Chess-Engine-v4\obsidian.nnue` (replacing the bootstrap net).
