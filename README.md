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
| 4.5 kHz high shelf | -8 dB | +1.5 dB |
| 11 kHz air shelf | -8.5 dB at the back (curved) | none |
| 3 kHz presence | -4.5 dB | +2.5 dB |
| transient attack | softened to 25% | unchanged |
| saturation | none | gentle, up to 0.35 |
| early reflections | gain up to 0.55, pre-delay 22 ms falling to 3 ms | none |
| room tail send | up to 0.9 (curve b^1.25), bigger, darker and narrower with distance | none |
| width (side above 120 Hz) | narrows to 35% | unchanged |
| level | -5 dB (KEEP LEVEL: +6.3 dB instead, making up for the lost top and width) | +1 dB (KEEP LEVEL: -1.5 dB) |

Everything below 120 Hz goes straight through, mono-safe and dry. The reflections are fed through a 36 dB/oct high-pass at 160 Hz. Targets glide over about 60 ms (coefficients every 32 samples, gains ramped per sample), so automation doesn't click.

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

Tests: `-DAUTODEPTH_BUILD_TEST=ON`, then `AutoDepthTest <outdir> [group]`. Groups: identity cues impulse low clicks mono alloc link state ui cpu demo.
