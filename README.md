# AutoDepth

99 Hertz plugin. Puts each track at a place in a room, from front to back, and shows every track together on the master.

AU (ADep / Hz99) + VST3, universal (arm64 + x86_64), macOS 11+. Zero latency.

## Modes

- **TRACK** (default). Drag the glowing sound in the room. Front/back sets DEPTH (0 = up front, 25 = as is, 100 = far back) and left/right sets PAN. CLOSER, FURTHER, CENTRE, WIDE, KEEP LEVEL, RENAME and the colour swatches are all buttons. **WIDE** (0.1.1) keeps the sound wide as it moves back: the direct sound isn't narrowed and the reflections and room spread wide (their side kept above ~200 Hz), so it sits at the back but fills the room. The master shows a WIDE sound with a wide flat halo.
- **MASTER**. Put one copy on the master bus and press MASTER. It shows every AutoDepth in the session as a dot (name, colour, size = live level). Dragging a dot moves that track's own DEPTH and PAN, with host automation gestures. The master copy passes audio through untouched.

## What DEPTH does (Source/DepthEngine.h, `cuesFor`)

At 25 (AS IS) the plugin is bit-transparent except for the pan. Let b = how far behind AS IS (0..1) and f = how far in front (0..1).

| cue | behind (b) | in front (f) |
|---|---|---|
| 4.5 kHz high shelf | -6.5 dB | +1.5 dB |
| 11 kHz air shelf | -6.5 dB at the back (curved) | none |
| 3 kHz presence | -3 dB | +2.5 dB |
| transient attack | softened to 40% (split 150 Hz Q 0.5 + 300 Hz 1-pole, never boosts) | unchanged |
| saturation | none | gentle, up to 0.35 |
| early reflections | gain up to 0.40 (curve b^0.75), first one 22 ms falling to 10 ms, 6 taps spread over ~35-46 ms, mixed polarity | none |
| room tail send | up to 0.55 (curve b^1.6); fed above 300 Hz (24 dB/oct), 14 ms after the reflections; RT60 about 0.3-1.0 s; darker and narrower with distance | none |
| width (side above 120 Hz) | narrows to 35% | unchanged |
| level | -5 dB (KEEP LEVEL: +1 dB x sqrt(b), matched in LUFS on drums/vocal/synth) | +1 dB (KEEP LEVEL: -1.5 dB) |

1.0.1 (far positions): 1.0.0 washed far sounds out: the reflections were squeezed into 3-11 ms at the back (combing the low mids), the tail ran to 2.1 s from a 160 Hz feed, the attack softener boosted 150-300 Hz on every hit, and KEEP LEVEL made far sounds 5-8 LU louder. The front half (0-25) is bit-identical to 1.0.0. `AutoDepthTest <out> far` renders 1.0.0 vs now at every depth line and prints the table.

Everything below 120 Hz goes straight through, mono-safe and dry. The reflections are fed through a 36 dB/oct high-pass at 220 Hz (1.0.0: 160 Hz). Targets glide over about 60 ms (coefficients every 32 samples, gains ramped per sample), so automation doesn't click.

## Master link (Source/Registry.h)

There is one registry per process: a function-local static singleton.
- Each instance signs in with an `Entry`. The audio thread writes depth, pan and level atomics only. It never takes a lock or allocates.
- Name, colour and the instance list live behind a CriticalSection, on the message thread only.
- A master drag calls `Registry::move(id, …)`, which looks up the instance under the lock and calls its `moveFromMaster`. That function wraps the parameter change in begin/end gestures. If the instance was deleted mid-drag, `move` returns false and the drag simply stops.

**Limit:** the link only sees instances in the same process. In Logic, plugins set to "Run in dedicated process", Rosetta copies mixed with native ones, and hosts that sandbox each plugin (Bitwig per-plugin hosting, for example) end up in separate processes. They won't show on the master. Each track still works on its own.

## Build

```
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
cmake --build build-release -j2
```

Tests: `-DAUTODEPTH_BUILD_TEST=ON`, then `AutoDepthTest <outdir> [group]`. Groups: identity cues impulse low clicks mono wide ms learn alloc link state ui cpu demo; `far` (only on request) = 1.0.0 vs now renders + table.
