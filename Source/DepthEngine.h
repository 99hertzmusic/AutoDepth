#pragma once
// AutoDepth DSP: one DEPTH value moves every distance cue together.
//   DEPTH 0..100. 25 = AS IS (the signal passes through untouched). Below 25 = closer, above 25 = further back.
//   Back:  less air/top (distance absorption), presence dip at ~3 kHz, softer attack, early reflections that
//          arrive sooner after the direct sound, a short room tail that grows, narrower image, quieter
//          (or level-matched with KEEP LEVEL).
//   WIDE (0..1): moving back keeps the full width, and the reflections + room spread wide instead of
//          narrowing (the 'wide but at the back' sound). WIDE 0 = the original behaviour, bit for bit.
//          Behind AS IS, WIDE also works in mid/side: the MID dips around 300 Hz-5 kHz (up to -3 dB at the far
//          back) and the SIDES lift above ~250 Hz (up to +3 dB). Nothing below ~200 Hz; no side is invented
//          from a mono source (the lift only scales side that is already there).
//   Front: a small presence + top lift, a touch of saturation on the attack, slightly louder, fully dry.
// Nothing below ~120 Hz is widened, reverberated, saturated or shaped: the low end only follows the level.
// Zero latency. No allocation in process() (everything is sized in prepare()).

#include <juce_audio_basics/juce_audio_basics.h>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>

namespace adp
{
static constexpr float asIsDepth = 25.0f;
static constexpr float erGainMax = 0.40f, roomWetMax = 0.55f;
static constexpr float keepBackDb = 1.0f;   // KEEP LEVEL make-up at the far back (curve sqrt(b); 1.0.0 used 6.3 dB)

// What a DEPTH value does, in numbers the screen can show (and the engine uses).
struct Cues
{
    float back = 0, front = 0;      // 0..1 amounts either side of AS IS
    float shelfDb = 0, airDb = 0, presenceDb = 0;
    float attack = 1;               // how much of the attack is kept (1 = all)
    float saturation = 0;           // front only
    float erGain = 0, erPreMs = 22; // early reflections: level, gap after the direct sound
    float roomWet = 0;              // room tail send
    float width = 1;                // 1 = as is, 0.35 = narrow
    float levelDb = 0;
    float roomLowpassHz = 7000;
    float wide = 0;                 // 0..1
    float midDb = 0, sideDb = 0;    // WIDE behind AS IS: mid dip 300 Hz-5 kHz, side lift above 250 Hz
};

inline Cues cuesFor (float depth, bool keepLevel, float wide = 0.0f)
{
    Cues c;
    c.wide = juce::jlimit (0.0f, 1.0f, wide);
    depth = juce::jlimit (0.0f, 100.0f, depth);
    c.back  = juce::jlimit (0.0f, 1.0f, (depth - asIsDepth) / (100.0f - asIsDepth));
    c.front = juce::jlimit (0.0f, 1.0f, (asIsDepth - depth) / asIsDepth);
    const float b = c.back, f = c.front;
    // 1.0.1: behind AS IS the top falls less (1.0.0 took ~20 dB off 8-16 kHz at the back, which read as washed out,
    // not distant) and the presence/attack stay clearer. In front of AS IS nothing changed.
    c.shelfDb    = -6.5f * b + 1.5f * f;
    c.airDb      = -5.0f * b * b - 1.5f * b;
    c.presenceDb = -3.0f * b + 2.5f * f;
    c.attack     = 1.0f - 0.6f * b;
    c.saturation = 0.35f * f;
    // 1.0.1: the room stays behind the direct sound. Reflections and tail come in gently (they were up to
    // level with the direct sound from the middle back in 1.0.0, which washed far sounds out).
    c.erGain     = erGainMax * std::pow (b, 0.75f);
    c.erPreMs    = 22.0f - 12.0f * b;                 // far away: the walls arrive sooner after the source (22 -> 10 ms)
    c.roomWet    = roomWetMax * std::pow (b, 1.6f);
    c.width      = c.wide > 0.0f ? 1.0f - 0.65f * b * (1.0f - c.wide) : 1.0f - 0.65f * b;   // (separate so WIDE off stays bit-exact)
    // KEEP LEVEL makes up the lost top/width. 1.0.1: matched by loudness (LUFS) on drums, vocal and synth instead of
    // noise RMS (1.0.0's +6.3 dB made far sounds 5-8 LU LOUDER than the dry track).
    c.levelDb    = keepLevel ? (keepBackDb * std::sqrt (b) - 1.5f * f) : (-5.0f * b + 1.0f * f);
    // (1.0.0 took 1.2 dB off the make-up with WIDE on; with the smaller 1.0.1 make-up WIDE needs the same, measured in LUFS)
    c.roomLowpassHz = 6500.0f - 3500.0f * b;          // far rooms are darker
    if (c.wide > 0.0f)
    {
        c.midDb  = -3.0f * b * c.wide;
        c.sideDb =  3.0f * b * c.wide;
    }
    return c;
}

// RBJ biquad, transposed direct form II, up to 2 channels. Coefficient setters don't allocate.
struct Biquad
{
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    float z1[2] {}, z2[2] {};
    void reset() { z1[0] = z1[1] = z2[0] = z2[1] = 0; }
    inline float process (float x, int ch) noexcept
    {
        const float y = b0 * x + z1[ch];
        z1[ch] = b1 * x - a1 * y + z2[ch];
        z2[ch] = b2 * x - a2 * y;
        return y;
    }
    void set (double B0, double B1, double B2, double A0, double A1, double A2)
    {
        b0 = (float) (B0 / A0); b1 = (float) (B1 / A0); b2 = (float) (B2 / A0);
        a1 = (float) (A1 / A0); a2 = (float) (A2 / A0);
    }
    void identity() { b0 = 1; b1 = b2 = a1 = a2 = 0; }
    void highShelf (double sr, double f, double q, double db)
    {
        if (std::abs (db) < 1.0e-4) { identity(); return; }
        const double A = std::pow (10.0, db / 40.0), w = juce::MathConstants<double>::twoPi * f / sr;
        const double cs = std::cos (w), al = std::sin (w) / (2.0 * q), sA = 2.0 * std::sqrt (A) * al;
        set (A * ((A + 1) + (A - 1) * cs + sA), -2 * A * ((A - 1) + (A + 1) * cs), A * ((A + 1) + (A - 1) * cs - sA),
             (A + 1) - (A - 1) * cs + sA, 2 * ((A - 1) - (A + 1) * cs), (A + 1) - (A - 1) * cs - sA);
    }
    void peak (double sr, double f, double q, double db)
    {
        if (std::abs (db) < 1.0e-4) { identity(); return; }
        const double A = std::pow (10.0, db / 40.0), w = juce::MathConstants<double>::twoPi * f / sr;
        const double cs = std::cos (w), al = std::sin (w) / (2.0 * q);
        set (1 + al * A, -2 * cs, 1 - al * A, 1 + al / A, -2 * cs, 1 - al / A);
    }
    void highPass (double sr, double f, double q = 0.7071)
    {
        const double w = juce::MathConstants<double>::twoPi * f / sr, cs = std::cos (w), al = std::sin (w) / (2.0 * q);
        set ((1 + cs) / 2, -(1 + cs), (1 + cs) / 2, 1 + al, -2 * cs, 1 - al);
    }
    void lowPass (double sr, double f, double q = 0.7071)
    {
        const double w = juce::MathConstants<double>::twoPi * f / sr, cs = std::cos (w), al = std::sin (w) / (2.0 * q);
        set ((1 - cs) / 2, 1 - cs, (1 - cs) / 2, 1 + al, -2 * cs, 1 - al);
    }
};

class Engine
{
public:
    void prepare (double sampleRate, int maxBlock)
    {
        sr = sampleRate;
        maxN = juce::jmax (32, maxBlock);
        for (auto* v : { &dryL, &dryR, &erL, &erR, &gWet, &gLvl, &gPanL, &gPanR })
            v->assign ((size_t) maxN, 0.0f);
        delayLen = (int) std::ceil (sr * 0.12) + 4;
        delay.assign ((size_t) delayLen, 0.0f);
        for (auto& h : hpLow)  h.highPass (sr, 120.0);   // 36 dB/oct split: lows stay untouched
        for (auto& h : hpSide) h.highPass (sr, 120.0);
        for (auto& h : hpMid) h.highPass (sr, 220.0);   // 36 dB/oct: no low end (or boxy low mids) in the room (1.0.0: 160 Hz)
        for (auto& h : hpErSide) h.highPass (sr, 200.0);
        for (auto& h : hpRoomSide) h.highPass (sr, 200.0);
        for (auto& h : hpRoomIn) h.highPass (sr, 300.0);   // 24 dB/oct: the tail stays out of the low mids
        tailPre.assign ((size_t) (2 * juce::jmax (1, (int) std::round (0.014 * sr))), 0.0f);   // tail pre-delay ~14 ms
        tailPos = 0;
        msMidHp.highPass (sr, 300.0); msMidLp.lowPass (sr, 5000.0); msSideHp.highPass (sr, 250.0);
        reverb.setSampleRate (sr);
        juce::Reverb::Parameters p;
        p.roomSize = 0.5f; p.damping = 0.55f; p.wetLevel = 1.0f; p.dryLevel = 0.0f; p.width = 0.9f; p.freezeMode = 0.0f;
        reverb.setParameters (p);
        fastCoefA = coef (0.0004); fastCoefR = coef (0.030);
        slowCoefA = coef (0.020);  slowCoefR = coef (0.080);
        attLpCoef = 1.0f - (float) std::exp (-juce::MathConstants<double>::twoPi * 300.0 / sr);
        attHp[0].highPass (sr, 150.0, 0.5);
        smoothCoef = 1.0f - std::exp (-(float) subBlock / (float) (0.06 * sr));   // ~60 ms glide per sub-block
        reset();
    }

    void reset()
    {
        for (auto* q : { &shelf, &air, &pres, &roomLp }) q->reset();
        for (auto* a : { &hpMid, &hpLow, &hpSide }) for (auto& h : *a) h.reset();
        for (auto& h : hpErSide) h.reset();
        for (auto& h : hpRoomSide) h.reset();
        for (auto& h : hpRoomIn) h.reset();
        std::fill (tailPre.begin(), tailPre.end(), 0.0f);
        tailPos = 0;
        msMidHp.reset(); msMidLp.reset(); msSideHp.reset();
        std::fill (delay.begin(), delay.end(), 0.0f);
        writePos = 0;
        reverb.reset();
        fastEnv = slowEnv = 0;
        attLp[0] = attLp[1] = 0;
        attHp[0].reset();
        curDepth = targetDepth; curPan = targetPan;
        curWide = targetWide;
        cur = cuesFor (curDepth, keepLevel, curWide);
        prevGains = gainsFor (cur, curPan);
        updateFilters (cur);
        reverbActive = cur.roomWet > 0.0f;
    }

    void setTarget (float depth, float pan, bool keep, bool wide = false)
    {
        targetWide = wide ? 1.0f : 0.0f;
        targetDepth = juce::jlimit (0.0f, 100.0f, depth);
        targetPan = juce::jlimit (-1.0f, 1.0f, pan);
        keepLevel = keep;
    }
    float currentDepth() const { return curDepth; }
   #if AUTODEPTH_TEST
    bool testDirectOnly = false;   // tests: render the direct sound alone (no reflections, no room) to measure the wet share
    bool testNoMS = false;         // tests: WIDE without the 0.2 mid/side move (what 0.1.1's WIDE did)
   #endif
    // Sitting still exactly at AS IS, centred: the output is the input (used for a bit-exact learned spot).
    bool settledAsIs() const
    {
        return curDepth == asIsDepth && targetDepth == asIsDepth && curPan == 0.0f && targetPan == 0.0f
            && curWide == targetWide && ! reverbActive && prevGains.er == 0.0f && prevGains.wet == 0.0f;
    }

    // In place. numChannels 1 or 2.
    void process (float* L, float* R, int n)
    {
        for (int done = 0; done < n;)
        {
            const int chunk = juce::jmin (maxN, n - done);
            processChunk (L + done, R != nullptr ? R + done : nullptr, chunk);
            done += chunk;
        }
    }

private:
    struct Gains { float sat = 0, attack = 1, width = 1, er = 0, wet = 0, level = 1, panL = 1, panR = 1, cross = 0.35f, wide = 0, mid = 1, side = 1; };

    static Gains gainsFor (const Cues& c, float pan)
    {
        Gains g;
        g.sat = c.saturation; g.attack = c.attack; g.width = c.width; g.er = c.erGain; g.wet = c.roomWet;
        g.cross = 0.35f - 0.6f * c.wide;
        g.wide = c.wide;   // reflections: shared between sides (narrow) or opposite (wide)
        g.level = juce::Decibels::decibelsToGain (c.levelDb);
        if (c.midDb != 0.0f)  g.mid  = juce::Decibels::decibelsToGain (c.midDb);
        if (c.sideDb != 0.0f) g.side = juce::Decibels::decibelsToGain (c.sideDb);
        const float a = (pan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;   // equal power, centre = unity
        g.panL = std::cos (a) * juce::MathConstants<float>::sqrt2;
        g.panR = std::sin (a) * juce::MathConstants<float>::sqrt2;
        return g;
    }

    float coef (double seconds) const { return (float) std::exp (-1.0 / (seconds * sr)); }

    void updateFilters (const Cues& c)
    {
        shelf.highShelf (sr, 4500.0, 0.6, c.shelfDb);
        air.highShelf (sr, 11000.0, 0.7, c.airDb);
        pres.peak (sr, 3000.0, 0.9, c.presenceDb);
        roomLp.lowPass (sr, juce::jmin (c.roomLowpassHz, (float) (sr * 0.45)));
    }

    inline float readDelay (float delaySamples) const noexcept
    {
        float rp = (float) writePos - delaySamples;
        while (rp < 0) rp += (float) delayLen;
        const int i0 = (int) rp;
        const int i1 = i0 + 1 >= delayLen ? 0 : i0 + 1;
        const float fr = rp - (float) i0;
        return delay[(size_t) i0] + fr * (delay[(size_t) i1] - delay[(size_t) i0]);
    }

    void processChunk (float* L, float* R, int n)
    {
        const bool stereo = R != nullptr;
        // 1.0.1: reflections spread over ~35 ms after the first one (they were all squeezed into 3-11 ms at the far
        // back, which combed the low mids), uneven spacing and mixed polarity so they don't pile up into one note.
        static constexpr std::array<float, 6> tapMs { 0.0f, 5.9f, 11.3f, 17.8f, 26.1f, 35.2f };
        static constexpr std::array<float, 6> tapG  { 0.55f, -0.45f, 0.40f, 0.33f, -0.27f, 0.22f };

        for (int start = 0; start < n; start += subBlock)
        {
            const int m = juce::jmin (subBlock, n - start);
            // glide the position, then set this sub-block's filters and ramp the gains across it
            curDepth += smoothCoef * (targetDepth - curDepth);
            curPan   += smoothCoef * (targetPan - curPan);
            if (std::abs (targetDepth - curDepth) < 0.01f) curDepth = targetDepth;
            if (std::abs (targetPan - curPan) < 0.0005f) curPan = targetPan;
            if (curWide != targetWide)
            {
                curWide += smoothCoef * (targetWide - curWide);
                if (std::abs (targetWide - curWide) < 0.001f) curWide = targetWide;
            }
            const Cues c = cuesFor (curDepth, keepLevel, curWide);
            const bool filtersMoved = c.shelfDb != cur.shelfDb || c.airDb != cur.airDb || c.presenceDb != cur.presenceDb;
            cur = c;
            if (filtersMoved) updateFilters (c);
            const Gains g1 = gainsFor (c, curPan), g0 = prevGains;
            const float preSamples = (float) (c.erPreMs * 0.001 * sr);
            prevPre = prevPre < 0 ? preSamples : prevPre;
            const float pre0 = prevPre, pre1 = preSamples;
            const float spread = (float) (0.001 * sr) * (1.0f + 0.3f * c.back);   // samples per tap ms: a little bigger room further back
            bool ms = stereo && (g0.mid != 1.0f || g1.mid != 1.0f || g0.side != 1.0f || g1.side != 1.0f);
           #if AUTODEPTH_TEST
            if (testNoMS) ms = false;
           #endif
            if (! ms && msRunning) { msMidHp.reset(); msMidLp.reset(); msSideHp.reset(); }
            msRunning = ms;

            for (int k = 0; k < m; ++k)
            {
                const int i = start + k;
                const float t = (float) (k + 1) / (float) m;
                auto lerp = [t] (float a, float b) { return a + t * (b - a); };
                const float sat = lerp (g0.sat, g1.sat), att = lerp (g0.attack, g1.attack), wid = lerp (g0.width, g1.width);
                const float erg = lerp (g0.er, g1.er), pre = lerp (pre0, pre1), xc = lerp (g0.cross, g1.cross), wd = lerp (g0.wide, g1.wide);

                float xl = L[i], xr = stereo ? R[i] : xl;
                // attack shaping + saturation act on everything above ~120 Hz only
                const float hl = hp3 (hpLow, xl, 0), hr = stereo ? hp3 (hpLow, xr, 1) : hl;
                const float det = 0.5f * (std::abs (hl) + std::abs (hr));
                fastEnv = det > fastEnv ? fastCoefA * fastEnv + (1 - fastCoefA) * det : fastCoefR * fastEnv + (1 - fastCoefR) * det;
                slowEnv = det > slowEnv ? slowCoefA * slowEnv + (1 - slowCoefA) * det : slowCoefR * slowEnv + (1 - slowCoefR) * det;
                float gT = 1.0f;
                if (att < 0.999f)
                {
                    const float tr = juce::jlimit (0.0f, 4.0f, fastEnv / (slowEnv + 1.0e-6f) - 1.0f);
                    gT = 1.0f / (1.0f + (1.0f - att) * 1.6f * tr);
                }
                // 1.0.1: the attack is softened on a gentler split (12 dB/oct at 150 Hz, Q 0.5, plus 6 dB/oct at 300 Hz).
                // 1.0.0 used the 36 dB/oct 120 Hz high-pass: its phase turn put the softened part out of step with the
                // dry sound around 150-300 Hz, so 'softer attack' BOOSTED the low mids on every hit (up to +4.3 dB at
                // ~200 Hz). Now at most +1.6 dB, and the lows below ~90 Hz stay at least as untouched.
                {
                    const float al = attHp[0].process (xl, 0), ar = stereo ? attHp[0].process (xr, 1) : al;
                    attLp[0] += attLpCoef * (al - attLp[0]);
                    attLp[1] += attLpCoef * (ar - attLp[1]);
                    xl += (gT - 1.0f) * (al - attLp[0]);
                    xr += (gT - 1.0f) * (ar - attLp[1]);
                }
                if (sat > 0.0001f)
                {
                    xl += sat * (std::tanh (1.8f * hl) / 1.8f - hl);
                    xr += sat * (std::tanh (1.8f * hr) / 1.8f - hr);
                }
                // tone: distance absorption / presence
                xl = pres.process (air.process (shelf.process (xl, 0), 0), 0);
                if (stereo) xr = pres.process (air.process (shelf.process (xr, 1), 1), 1); else xr = xl;
                // width: narrow the side above 120 Hz
                float mid = 0.5f * (xl + xr), side = 0.5f * (xl - xr);
                if (stereo && wid < 0.9999f)
                    side -= (1.0f - wid) * hp3 (hpSide, side, 0);
                else if (stereo)
                    hp3 (hpSide, side, 0);   // keep the filter's state current
                if (ms)   // WIDE behind AS IS: dip the mid band, lift the sides above ~250 Hz (both scale with distance).
                {         // The room is fed from the dipped mid, so it dips too; the side lift only scales side already there.
                    const float mg = lerp (g0.mid, g1.mid), sg = lerp (g0.side, g1.side);
                    mid  += (mg - 1.0f) * msMidLp.process (msMidHp.process (mid, 0), 0);
                    side += (sg - 1.0f) * msSideHp.process (side, 0);
                }
                dryL[(size_t) i] = mid + side;
                dryR[(size_t) i] = mid - side;
                // early reflections from the mid above 160 Hz
                delay[(size_t) writePos] = hp3 (hpMid, mid, 0);
                float el = 0, er = 0;
                if (erg > 0.0001f)
                    for (size_t tp = 0; tp < tapMs.size(); ++tp)
                    {
                        const float v = tapG[tp] * readDelay (juce::jmin ((float) delayLen - 2.0f, pre + spread * tapMs[tp]));
                        if ((tp & 1) == 0) { el += v; er += xc * v; } else { er += v; el += xc * v; }
                    }
                if (wd > 0.0f)   // WIDE: the reflections' extra spread stays out of the low end
                {
                    const float em = 0.5f * (el + er), es = 0.5f * (el - er);
                    const float esh = hpErSide[1].process (hpErSide[0].process (es, 0), 0);
                    const float esw = es + wd * (esh - es);
                    el = em + esw; er = em - esw;
                }
                else { hpErSide[0].reset(); hpErSide[1].reset(); }
                if (++writePos >= delayLen) writePos = 0;
                erL[(size_t) i] = el * erg;
                erR[(size_t) i] = er * erg;
                gWet[(size_t) i]  = lerp (g0.wet, g1.wet);
                gLvl[(size_t) i]  = lerp (g0.level, g1.level);
                gPanL[(size_t) i] = lerp (g0.panL, g1.panL);
                gPanR[(size_t) i] = lerp (g0.panR, g1.panR);
            }
            prevGains = g1;
            prevPre = pre1;
        }

        // the room tail, fed by the reflections (only runs while it's needed)
        const bool wantRoom = prevGains.wet > 0.0f || gWet[0] > 0.0f;
        if (wantRoom && ! reverbActive)
        {
            reverb.reset(); roomLp.reset();
            for (auto& h : hpRoomIn) h.reset();
            std::fill (tailPre.begin(), tailPre.end(), 0.0f);
        }
        reverbActive = wantRoom;

       #if AUTODEPTH_TEST
        if (testDirectOnly) { std::fill (erL.begin(), erL.begin() + n, 0.0f); std::fill (erR.begin(), erR.begin() + n, 0.0f); reverbActive = false; }
       #endif
        for (int i = 0; i < n; ++i)
        {
            dryL[(size_t) i] += erL[(size_t) i];
            dryR[(size_t) i] += erR[(size_t) i];
        }
        if (reverbActive)   // the reflections feed the room tail
        {
            juce::Reverb::Parameters p = reverb.getParameters();
            // 1.0.1: a short, dark room (about 0.5-0.8 s, was up to 2 s), fed above ~300 Hz only and ~14 ms after the
            // reflections, so the tail sits behind the sound instead of filling the low mids.
            const float size = 0.22f + 0.16f * cur.back, damp = 0.6f + 0.25f * cur.back;
            const float rw0 = 0.9f - 0.55f * cur.back, rw = rw0 + cur.wide * (1.0f - rw0);   // far sounds: narrower tail (WIDE: full width)
            if (std::abs (p.roomSize - size) > 0.002f || std::abs (p.width - rw) > 0.002f || std::abs (p.damping - damp) > 0.002f)
            { p.roomSize = size; p.width = rw; p.damping = damp; reverb.setParameters (p); }
            const int tpLen = (int) tailPre.size() / 2;
            for (int i = 0; i < n; ++i)
            {
                const float il = hpRoomIn[1].process (hpRoomIn[0].process (erL[(size_t) i], 0), 0);
                const float ir = hpRoomIn[1].process (hpRoomIn[0].process (erR[(size_t) i], 1), 1);
                erL[(size_t) i] = tailPre[(size_t) (2 * tailPos)];
                erR[(size_t) i] = tailPre[(size_t) (2 * tailPos + 1)];
                tailPre[(size_t) (2 * tailPos)] = il; tailPre[(size_t) (2 * tailPos + 1)] = ir;
                if (++tailPos >= tpLen) tailPos = 0;
            }
            reverb.processStereo (erL.data(), erR.data(), n);   // erL/erR now hold the room
            const float rwd = cur.wide;
            for (int i = 0; i < n; ++i)
            {
                const float w = gWet[(size_t) i];
                float rl = roomLp.process (erL[(size_t) i], 0), rr = roomLp.process (erR[(size_t) i], 1);
                if (rwd > 0.0f)   // WIDE: the wider room keeps its side out of the low end
                {
                    const float rm = 0.5f * (rl + rr), rs = 0.5f * (rl - rr);
                    const float rsh = hpRoomSide[1].process (hpRoomSide[0].process (rs, 0), 0);
                    const float rsw = rs + rwd * (rsh - rs);
                    rl = rm + rsw; rr = rm - rsw;
                }
                dryL[(size_t) i] += w * rl;
                dryR[(size_t) i] += w * rr;
            }
            if (rwd <= 0.0f) { hpRoomSide[0].reset(); hpRoomSide[1].reset(); }
        }
        for (int i = 0; i < n; ++i)
        {
            const float lv = gLvl[(size_t) i];
            if (stereo)
            {
                L[i] = dryL[(size_t) i] * lv * gPanL[(size_t) i];
                R[i] = dryR[(size_t) i] * lv * gPanR[(size_t) i];
            }
            else
                L[i] = 0.5f * (dryL[(size_t) i] + dryR[(size_t) i]) * lv;
        }
    }

    double sr = 44100.0;
    int maxN = 512;
    static constexpr int subBlock = 32;
    float targetDepth = asIsDepth, curDepth = asIsDepth, targetPan = 0, curPan = 0;
    bool keepLevel = false;
    float targetWide = 0, curWide = 0;
    Cues cur;
    Gains prevGains;
    float prevPre = -1.0f;
    Biquad shelf, air, pres, roomLp;
    std::array<Biquad, 3> hpMid, hpLow, hpSide;
    std::array<Biquad, 2> hpErSide, hpRoomSide, hpRoomIn;
    std::vector<float> tailPre;   // interleaved L/R
    int tailPos = 0;
    Biquad msMidHp, msMidLp, msSideHp;
    bool msRunning = false;
    static float hp3 (std::array<Biquad, 3>& h, float x, int ch) noexcept { return h[2].process (h[1].process (h[0].process (x, ch), ch), ch); }
    std::vector<float> dryL, dryR, erL, erR, gWet, gLvl, gPanL, gPanR, delay;
    int delayLen = 1, writePos = 0;
    juce::Reverb reverb;
    bool reverbActive = false;
    float attLp[2] {}, attLpCoef = 0.04f;
    std::array<Biquad, 1> attHp;   // the attack split (with attLp: 150 Hz Q 0.5 high-pass, then a one-pole 300 Hz high-pass)
    float fastEnv = 0, slowEnv = 0, fastCoefA = 0, fastCoefR = 0, slowCoefA = 0, slowCoefR = 0, smoothCoef = 0.1f;
};
} // namespace adp
