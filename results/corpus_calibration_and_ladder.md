# R08 GPU Corpus Activation Calibration & Full 5-Minute 2v2 Bradley-Terry Elo Ladder

**Wall-Clock:** `689.0 s` | **Peak NVML VRAM:** `4221.3 MiB` | **Energy:** `50433.2 J`  
**Clean Bots Discovered:** `24` (`RequV7/POLICY.lt` `data.pkl` permanently blocked under `KS-6`, `pickle_executed = false`; **`requv7-apex`** loaded exclusively via clean-room finite raw-`f32` tensor sanitizer with `8` pickle threats stripped)

## 1. 100-Game GPU Activation Calibration (`LeakyReLU(0.01)` vs `ReLU`, `90 s` + OT per game, 50 symmetric pairs)

| Bot ID | Mode | LeakyReLU W-D-L vs ReLU | Goals (Leaky:ReLU) | Verified Peak Activation | Wall |
|---|---|---|---:|---|---:|
| `requv7-apex` | `2v2` | `59-5-36` | `113:81` | **`leaky-relu(0.01)`** | `18.4 s` |
| `glaze-2s-147b` | `2v2` | `38-6-56` | `72:96` | **`relu`** | `12.8 s` |
| `requiem-v6-kx` | `2v2` | `59-5-36` | `117:85` | **`leaky-relu(0.01)`** | `18.4 s` |
| `kairo-pp` | `2v2` | `57-1-42` | `117:97` | **`leaky-relu(0.01)`** | `16.2 s` |
| `nyx-399` | `2v2` | `53-8-39` | `94:72` | **`leaky-relu(0.01)`** | `14.2 s` |
| `pluto-v1-1s` | `1v1` | `48-0-52` | `192:192` | **`relu`** | `6.3 s` |
| `wolvot-31` | `1v1` | `46-0-54` | `124:131` | **`relu`** | `9.2 s` |

## 2. Full 300-Second Regulation + OT 2v2 Bradley-Terry Elo Anchor Ladder (`576 total 2v2 games`, `9 competitors`, all at verified peak activations)

| Rank | Bot ID | Activation | Elo | W-D-L | Goals F:A | Win Rate |
|---:|---|---|---:|---|---|---:|
| 1 | `requv7-apex` | `leaky-relu(0.01)` | `2089.9` | `119-1-8` | `1285:163` | `93.4%` |
| 2 | `requiem-v6-kx` | `leaky-relu(0.01)` | `1865.9` | `97-2-29` | `1001:225` | `76.6%` |
| 3 | `glaze-2s-147b` | `relu` | `1818.7` | `91-3-34` | `875:235` | `72.3%` |
| 4 | `mechanoid-latest` | `leaky-relu(0.01)` | `1764.6` | `84-4-40` | `1054:297` | `67.2%` |
| 5 | `nyx-399` | `leaky-relu(0.01)` | `1622.7` | `68-2-58` | `747:322` | `53.9%` |
| 6 | `kairo-pp` | `leaky-relu(0.01)` | `1541.5` | `60-0-68` | `789:446` | `46.9%` |
| 7 | `pluto-v1-1s` | `relu` | `1251.4` | `35-0-93` | `661:735` | `27.3%` |
| 8 | `supersonic-tactical` | `heuristic` | `894.0` | `14-0-114` | `155:1953` | `10.9%` |
| 9 | `nyxcontinuos-test` | `relu` | `651.2` | `2-0-126` | `122:2313` | `1.6%` |
