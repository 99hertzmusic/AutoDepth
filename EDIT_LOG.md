# AutoDepth edit log

## 2026-12-22 - 1.0.1 far positions (local commit, not installed, not released)

Sam: "if you move stuff further back than the first line it just gets loads and sounds washed out".

**Root causes (Source/DepthEngine.h, 1.0.0)**
- `cuesFor`: `erGain = 0.55*sqrt(b)`, `erPreMs = 22-19b`, `roomWet = 0.9*b^1.25`. The ER taps were at `pre * {1..3.55}`, so at the back all 6 sat in 3-11 ms and combed the low mids. On the vocal at depth 87.5 the wet was as loud as the direct (D/R -0.3 dB).
- Room: juce::Reverb size 0.42+0.3b gave an RT60 of up to 2.1 s, fed from a 160 Hz high-pass.
- Attack softener: `x += (gT-1)*hp3(x)` with the 36 dB/oct 120 Hz HP. Its phase turn made softening *boost* 150-300 Hz by up to +4.3 dB on hits.
- KEEP LEVEL `6.3*sqrt(b)` was tuned on decorrelated hiss RMS. On music it was +5 to +8 LU louder at the back.
- About 20 dB came off 8-16 kHz at the back.

**Changes**
- ERs: taps at pre + {0, 5.9, 11.3, 17.8, 26.1, 35.2} ms x (1+0.3b), mixed polarity. Gain `0.40*b^0.75`. Pre 22 -> 10 ms.
- Room: input high-passed at 300 Hz (24 dB/oct), 14 ms tail pre-delay. Size 0.22+0.16b, damping 0.6+0.25b, LP 6500-3500b. Send `0.55*b^1.6`.
- hpMid (reflection feed) 160 -> 220 Hz.
- Attack split: 150 Hz Q 0.5 biquad HP + 1-pole 300 Hz HP. Max boost 1.6 dB, low end still passes -37.5 dB residual. Attack 1-0.6b.
- Tone behind: shelf -6.5b, air -5b²-1.5b, presence -3b.
- KEEP LEVEL `1.0*sqrt(b)`, and the WIDE -1.2 dB correction removed (LUFS-matched).
- UI: ROOM % = roomWet / roomWetMax (unchanged look). Version 1.0.1.
- Tests: new `far` group (frozen 1.0.0 engine in Test/DepthEngine_v100.h, test-only hooks `testDirectOnly` / `testNoMS`). Old-version bit-exact checks now cover the front half only. The M/S tests are measured against the same engine with only M/S off. The noise KEEP-LEVEL checks are replaced by LUFS checks on drums/vocal/stab.

**Verification**
- `AutoDepthTest <out> far`: all pass. The front half (0-25) is bit-identical to 1.0.0. At 100 the impulse D/R went 6.0 -> 11.5 dB and RT60 2.11 -> 1.01 s. KEEP LEVEL stays within 1.2 LU (0.9 with WIDE).
- Full suite: everything passes except "one instance under 2% of a core" (2.1-4.1% under nice/taskpolicy -b; 1.0.0 measured 2.16% the same way). The LEARN group is flaky under background QoS on 1.0.0 too (pump timing).
- Release AU + VST3 built universal (minos 11.0), ad-hoc signed. Staged in TO CHECK/223. auval not run.

**Bugs / open**
- KEEP LEVEL is static. Fully decorrelated (all-side) material still drops about 5 dB at the back from narrowing.
- The test sounds are synthetic. Sam should check on real stems.

**Next**
- Sam tests 1.0.1 in Logic. If he OKs it: Developer ID sign, Windows CI, release as a free update.
