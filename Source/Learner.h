#pragma once
// AutoDepth LEARN: listen to the track (audio untouched) and work out where it already sits, from the same
// distance cues the plugin moves:
//   AIR       energy 8-16 kHz vs 500 Hz-2 kHz      (far sounds lose their top)
//   PRESENCE  energy 2-5 kHz vs 500 Hz-2 kHz       (far sounds lose their bite)
//   ATTACK    how fast each hit rises (10% -> 90%)  (far sounds have softer attacks)
//   ROOM      how deep the gaps between hits are    (a room/reverb fills the gaps; dry sounds drop away)
//   WIDTH     side vs mid above 120 Hz              (shown, not used for depth: wide can be near or far)
//   LEVEL     average loudness                      (used by the master to rank tracks against each other)
// HEARD DEPTH 0..100 combines AIR, PRESENCE, ATTACK and ROOM (same scale as the DEPTH control).
// Audio thread: feed(). Message thread: start(), then poll isDone() and read result().
// No allocation after construction; the audio thread only touches plain members and atomics.

#include <juce_audio_basics/juce_audio_basics.h>
#include "DepthEngine.h"
#include <array>
#include <atomic>
#include <cmath>

namespace adp
{
struct Heard
{
    float depth = asIsDepth;          // 0..100
    float airDb = 0, presenceDb = 0;  // band ratios (dB)
    float crestDb = 0, gapDb = 0;     // peak-to-average (50 ms windows), room (gap depth)
    float riseMs = -1;                // median-ish attack time of the hits (-1: no clear hits, use crest)
    float widthDb = -100;             // side vs mid above 120 Hz
    float levelDb = -100;             // average loudness of the sound (dBFS)
    float farAir = 0, farPresence = 0, farAttack = 0, farRoom = 0;   // 0 = close, 1 = far (each cue)
};

// Turn measured cues into far-ness scores and a HEARD DEPTH (also used by the tests).
inline void scoreHeard (Heard& h)
{
    auto clamp01 = [] (float v) { return juce::jlimit (0.0f, 1.0f, v); };
    // pink noise reads AIR about -3 dB, PRESENCE about -2 dB. A dry bright sound sits near that; a dark, far one well below.
    h.farAir      = clamp01 ((-h.airDb - 6.0f) / 36.0f);
    h.farPresence = clamp01 ((-h.presenceDb - 3.0f) / 15.0f);
    h.farAttack   = h.riseMs >= 0.0f ? clamp01 ((h.riseMs - 3.0f) / 17.0f) : clamp01 ((17.0f - h.crestDb) / 9.0f);
    h.farRoom     = clamp01 ((34.0f - h.gapDb) / 28.0f);
    const float far = 0.33f * h.farAir + 0.17f * h.farPresence + 0.15f * h.farAttack + 0.35f * h.farRoom;
    h.depth = juce::jlimit (0.0f, 100.0f, 4.0f + 92.0f * far);
}

// Plain words for the readout: "BRIGHT · DRY · SHARP ATTACK · NARROW".
inline juce::String heardWords (const Heard& h)
{
    const juce::String dot = juce::String (" ") + juce::String (juce::CharPointer_UTF8 ("\xc2\xb7")) + " ";
    const float tone = 0.65f * h.farAir + 0.35f * h.farPresence;
    juce::String s = tone < 0.33f ? "BRIGHT" : (tone < 0.66f ? "WARM" : "DARK");
    s << dot << (h.farRoom < 0.35f ? "DRY" : (h.farRoom < 0.7f ? "SOME ROOM" : "ROOMY"));
    s << dot << (h.farAttack < 0.5f ? "SHARP ATTACK" : "SOFT ATTACK");
    s << dot << (h.widthDb < -30.0f ? "MONO" : (h.widthDb < -14.0f ? "NARROW" : (h.widthDb < -7.0f ? "STEREO" : "WIDE")));
    return s;
}

class Learner
{
public:
    static constexpr float needSeconds = 8.0f;   // seconds of the track playing to listen to

    void prepare (double sampleRate)
    {
        sr = sampleRate;
        for (auto& h : hpM) h.highPass (sr, 120.0);
        for (auto& h : hpS) h.highPass (sr, 120.0);
        bodyHp.highPass (sr, 500.0);  bodyLp.lowPass (sr, 2000.0);
        presHp.highPass (sr, 2000.0); presLp.lowPass (sr, 5000.0);
        for (auto& h : airHp) h.highPass (sr, 8000.0);
        frameLen = juce::jmax (16, (int) std::round (sr * 0.010));
        msLen = juce::jmax (8, (int) std::round (sr * 0.001));
        clearState();
    }

    // message thread
    void start()   { startRequest.store (true); done.store (false); learning.store (true); progress.store (0.0f); }
    void cancel()  { learning.store (false); startRequest.store (false); }
    bool isLearning() const { return learning.load(); }
    bool isDone() const     { return done.load(); }
    float getProgress() const { return progress.load(); }
    // after isDone(): the result (audio thread no longer writes)
    Heard result() const
    {
        Heard h;
        const double body = eBody + 1e-20;
        h.airDb      = (float) (10.0 * std::log10 ((eAir + 1e-20) / body));
        h.presenceDb = (float) (10.0 * std::log10 ((ePres + 1e-20) / body));
        h.widthDb    = (float) (10.0 * std::log10 ((eSide + 1e-20) / (eMid + 1e-20)));
        h.crestDb    = crestCount > 0 ? (float) (crestSum / crestCount) : 0.0f;
        h.levelDb    = activeFrames > 0 ? (float) (10.0 * std::log10 (eLevel / (double) (activeFrames * frameLen) + 1e-20)) : -100.0f;
        h.gapDb      = percentile (0.95f) - percentile (0.10f);
        h.riseMs     = onsets >= 3 ? (float) std::exp (logRiseSum / onsets) : -1.0f;   // geometric mean
        scoreHeard (h);
        return h;
    }

    // audio thread. Reads only: the audio is never changed.
    void feed (const float* L, const float* R, int n) noexcept
    {
        if (startRequest.exchange (false)) clearState();
        if (! learning.load (std::memory_order_relaxed)) return;
        for (int i = 0; i < n; ++i)
        {
            const float l = L[i], r = R != nullptr ? R[i] : l;
            const float m = 0.5f * (l + r), s = 0.5f * (l - r);
            float hm = m, hs = s;
            for (auto& h : hpM) hm = h.process (hm, 0);
            for (auto& h : hpS) hs = h.process (hs, 0);
            const float body = bodyLp.process (bodyHp.process (m, 0), 0);
            const float pres = presLp.process (presHp.process (m, 0), 0);
            float air = m;
            for (auto& h : airHp) air = h.process (air, 0);
            fMid += hm * hm; fSide += hs * hs; fBody += body * body; fPres += pres * pres; fAir += air * air;
            fAll += m * m;
            fPeak = juce::jmax (fPeak, std::abs (hm));
            msPeak = juce::jmax (msPeak, std::abs (hm));
            if (++msPos >= msLen) endMs();
            if (++fPos >= frameLen) endFrame();
            if (! learning.load (std::memory_order_relaxed)) return;
        }
    }

private:
    void clearState()
    {
        for (auto* a : { &hpM, &hpS }) for (auto& h : *a) h.reset();
        for (auto& h : airHp) h.reset();
        for (auto* q : { &bodyHp, &bodyLp, &presHp, &presLp }) q->reset();
        eMid = eSide = eBody = ePres = eAir = eLevel = 0;
        crestSum = 0; crestCount = 0; activeFrames = 0; heardFrames = 0;
        fMid = fSide = fBody = fPres = fAir = fAll = 0; fPeak = 0; fPos = 0;
        wE = 0; wPeak = 0; wFrames = 0; holdFrames = 0;
        ring.fill (0.0f); ringPos = 0; msPos = 0; msPeak = 0; sinceOnset = 1000; collect = -1; onsets = 0; logRiseSum = 0;
        hist.fill (0);
        progress.store (0.0f);
    }

    void endFrame() noexcept
    {
        const float rmsDb = 10.0f * std::log10 (fAll / (float) fPos + 1e-20f);
        const bool active = rmsDb > -60.0f;
        if (active) holdFrames = 100;                  // gaps up to 1 s inside the music still count
        else if (holdFrames > 0) --holdFrames;
        if (holdFrames > 0)
        {
            // every frame inside the music: the level spread (gaps) and the attack windows
            const int bin = juce::jlimit (0, numBins - 1, (int) ((rmsDb + 100.0f) * 2.0f));
            ++hist[(size_t) bin]; ++heardFrames;
            wE += fMid; wPeak = juce::jmax (wPeak, fPeak);
            if (++wFrames >= 5)
            {
                const double wr = std::sqrt (wE / (5.0 * fPos) + 1e-20);
                if (wr > 1.0e-4)   // window has sound above about -80 dB
                {
                    crestSum += 20.0 * std::log10 (wPeak / wr + 1e-12);
                    ++crestCount;
                }
                wE = 0; wPeak = 0; wFrames = 0;
            }
        }
        if (active)
        {
            eMid += fMid; eSide += fSide; eBody += fBody; ePres += fPres; eAir += fAir; eLevel += fAll;
            ++activeFrames;
        }
        if (holdFrames > 0 && activeFrames > 0)   // seconds of the track playing (short gaps count)
        {
            const float p = juce::jmin (1.0f, (float) heardFrames * (float) frameLen / (float) (needSeconds * sr));
            progress.store (p);
            if (p >= 1.0f) { learning.store (false); done.store (true); }
        }
        fMid = fSide = fBody = fPres = fAir = fAll = 0; fPeak = 0; fPos = 0;
    }

    // 1 ms peak envelope: find hits (a jump of 12 dB over the last 30 ms) and time their rise
    void endMs() noexcept
    {
        ring[(size_t) ringPos] = msPeak;
        msPeak = 0; msPos = 0;
        const int now = ringPos;
        ringPos = (ringPos + 1) % ringLen;
        ++sinceOnset;
        auto at = [this, now] (int back) { return ring[(size_t) ((now - back + ringLen * 4) % ringLen)]; };
        if (collect >= 0 && --collect < 0)
        {
            // window: 40 ms before the hit was seen, to 48 ms after. Rise = 10% -> 90% of the way from the floor
            // before the hit (a room fills the gaps) to its peak.
            const int span = 89, pre = 30;
            float mx = 0, floor = 1.0e9f;
            for (int k = 0; k < span; ++k) mx = juce::jmax (mx, at (k));
            for (int k = span - pre; k < span; ++k) floor = juce::jmin (floor, at (k));
            const float lo = floor + 0.1f * (mx - floor), hi = floor + 0.9f * (mx - floor);
            int t10 = -1, t90 = -1;
            for (int k = span - 1; k >= 0; --k)   // oldest first
            {
                const float v = at (k);
                if (t10 < 0 && v >= lo && k < span - pre / 2) t10 = span - 1 - k;
                if (t10 >= 0 && v >= hi) { t90 = span - 1 - k; break; }
            }
            if (mx > 1.0e-4f && mx > 2.0f * floor && t10 >= 0 && t90 >= t10)
            {
                logRiseSum += std::log ((double) juce::jmax (0.5f, (float) (t90 - t10) + 0.5f));
                ++onsets;
            }
        }
        if (sinceOnset > 60 && collect < 0)
        {
            float mn = 1.0e9f;
            for (int k = 1; k <= 30; ++k) mn = juce::jmin (mn, at (k));
            if (at (0) > 4.0f * mn + 1.0e-4f && at (0) > 1.0e-3f)
            {
                sinceOnset = 0;
                collect = 48;
            }
        }
    }

    float percentile (float q) const
    {
        if (heardFrames <= 0) return 0.0f;
        const int target = (int) std::ceil (q * (float) heardFrames);
        int acc = 0;
        for (int b = 0; b < numBins; ++b)
        {
            acc += hist[(size_t) b];
            if (acc >= target) return (float) b * 0.5f - 100.0f;
        }
        return 0.0f;
    }

    static constexpr int numBins = 200;   // -100..0 dB in 0.5 dB steps
    double sr = 48000.0;
    std::array<Biquad, 2> hpM, hpS, airHp;
    Biquad bodyHp, bodyLp, presHp, presLp;
    int frameLen = 480, fPos = 0, wFrames = 0, holdFrames = 0;
    float fMid = 0, fSide = 0, fBody = 0, fPres = 0, fAir = 0, fAll = 0, fPeak = 0, wPeak = 0;
    double wE = 0;
    double eMid = 0, eSide = 0, eBody = 0, ePres = 0, eAir = 0, eLevel = 0, crestSum = 0;
    int crestCount = 0, activeFrames = 0, heardFrames = 0;
    std::array<int, numBins> hist {};
    static constexpr int ringLen = 128;
    std::array<float, ringLen> ring {};
    int ringPos = 0, msPos = 0, msLen = 48, sinceOnset = 1000, collect = -1, onsets = 0;
    float msPeak = 0;
    double logRiseSum = 0;
    std::atomic<bool> startRequest { false }, learning { false }, done { false };
    std::atomic<float> progress { 0.0f };
};
} // namespace adp
