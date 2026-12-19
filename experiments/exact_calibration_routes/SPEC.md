# Preregistered Specification: Exact Calibration-Range Double Columnar Routes (`experiments/exact_calibration_routes`)

**Status:** FIXED BEFORE RUNNING K4 SCAN  
**Compute Budget:** Strictly $\le 2$ logical threads (`MAX_THREADS = 2`), global wall-clock guard `52 min` (`< 65 min` budget). Every setting hitting its per-setting cutoff or the global guard is preserved explicitly as `unresolved_timeout` and **never** counted as excluded.

---

## 1. Exact Operator Mapping to the 768 Frozen Calibration Schedules

Verified bit-for-bit across all **768 / 768** schedules against `experiments/blind_mode9/generate_blind_mode9.py` (used by `experiments/column_calibration`) in [verify_operator_mapping.py](verify_operator_mapping.py):

- `invert = True` (`1`) on calibration pair `(w_a, w_b)` $\iff$ `(w1 = w_a, w2 = w_b, dir = fwd_fwd)` ($T_1 = E_{w_a, \text{order}_a}$, $T_2 = E_{w_b, \text{order}_b}$).
- `invert = False` (`0`) on calibration pair `(w_a, w_b)` $\iff$ `(w1 = w_b, w2 = w_a, dir = inv_inv)` ($T_1 = D_{w_b, \text{order}_b}$, $T_2 = D_{w_a, \text{order}_a}$).
- `sub_on_ct = False` (`0`) $\iff$ `S_T1_T2` (key residue $u \bmod p$ on plaintext index).
- `sub_on_ct = True` (`1`) $\iff$ `T1_T2_S` (key residue $z \bmod p$ on ciphertext index).
- `mode = 0` (`Vig`) and `mode = 2` (`Var`) are exact sign-equivalent under unknown $k \in \mathbb{Z}_{26}^p$ ($k_{\text{var}} \equiv -k_{\text{vig}} \pmod{26}$); `mode = 1` (`Beau`) is distinct.
- **Mapping coverage:** **768 / 768 (100%)** calibration schedules map bijectively (up to `Vig`/`Var` sign equivalence) into **512** non-redundant outer-layer settings (`0` gaps).

---

## 2. Prioritized Preregistered Tiers

1. **Calibration Outer Layers (`calibration_768_outer`, 512 non-redundant settings = 768 schedules, `p = 5..12`):**
   - `Tier 1A`: `(7, 8)` (`(7,8) fwd_fwd` + `(8,7) inv_inv`), 128 settings (= 192 schedules), cutoff `30s`/setting.
   - `Tier 1B`: `(8, 9)` (`(8,9) fwd_fwd` + `(9,8) inv_inv`), 128 settings (= 192 schedules), cutoff `60s`/setting.
   - `Tier 1C`: `(9, 10)` (`(9,10) fwd_fwd` + `(10,9) inv_inv`), 128 settings (= 192 schedules), ordered `p = 5..12`, cutoff `30s`/setting.
   - `Tier 1D`: `(10, 11)` (`(10,11) fwd_fwd` + `(11,10) inv_inv`), 128 settings (= 192 schedules), ordered `p = 5..12`, cutoff `15s`/setting.
2. **Independent Extension (`extension_78_89_mixed_middle`, labeled separately from the 768 calibration schedules, `p = 5..12`):**
   - `Tier 2A`: Widths `7/8` — middle layer `T1_S_T2` on `(7,8) fwd_fwd` & `(8,7) inv_inv` (64 settings) + mixed orientations `fwd_inv` & `inv_fwd` on `(7,8)` & `(8,7)` across all 3 layers (384 settings) = **448 settings** (cutoff `30s`/setting).
   - `Tier 2B`: Widths `8/9` — middle layer `T1_S_T2` on `(8,9) fwd_fwd` & `(9,8) inv_inv` (64 settings) + mixed orientations `fwd_inv` & `inv_fwd` on `(8,9)` & `(9,8)` across all 3 layers (384 settings) = **448 settings** (cutoff `45s`/setting).

---

## 3. Verification Protocol
1. **Brute-Force Small-Analog Oracle:** `N = 29` prime, widths `(3,4)` & `(4,3)`, ALL 4 orientations (`fwd_fwd`, `inv_inv`, `fwd_inv`, `inv_fwd`), ALL 3 layers (`S_T1_T2`, `T1_S_T2`, `T1_T2_S`), `STD`/`KRY`, `Vig`/`Beau`, `p = 2..6` (**480 / 480** exact existence/count verification).
2. **Synthetic 97-Char Planted Fixtures:** 16 planted K4-crib fixtures on `(7,8)` and `(8,9)` covering `invert=T/F`, `sub_on_ct=T/F`, `fwd_inv`/`inv_fwd`, and `T1_S_T2` (**16 / 16** exact recovery with roundtrip verification).
3. **No extension of calibration-only shuffles** (preserving previous controls intact).
