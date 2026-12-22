// AutoDepth offline tests (not shipped).
//   AutoDepthTest <outdir> [only]   every test (or one group: identity cues impulse low clicks mono wide ms learn cpu alloc link state ui demo; far = 1.0.0 vs now renders)
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_dsp/juce_dsp.h>
#include "../Source/PluginProcessor.h"
#include "../Source/PluginEditor.h"
#include "DepthEngine_v010.h"
#include "DepthEngine_v011.h"
#include "DepthEngine_v100.h"
#include <atomic>
#include <cstdio>
#include <new>
#include <random>

static thread_local bool countAllocs = false;
static std::atomic<int> allocCount { 0 };
void* operator new (std::size_t n)
{
    if (countAllocs) ++allocCount;
    if (void* p = std::malloc (n == 0 ? 1 : n)) return p;
    throw std::bad_alloc();
}
void* operator new[] (std::size_t n) { return operator new (n); }
void operator delete (void* p) noexcept { std::free (p); }
void operator delete[] (void* p) noexcept { std::free (p); }
void operator delete (void* p, std::size_t) noexcept { std::free (p); }
void operator delete[] (void* p, std::size_t) noexcept { std::free (p); }

using APP = AutoDepthAudioProcessor;
using adp::Biquad;
using Buf = juce::AudioBuffer<float>;
static double SR = 48000.0;
static constexpr int BS = 512;
static int failures = 0;
static juce::File outDir;
static void check (bool ok, const juce::String& what)
{
    std::printf ("  [%s] %s\n", ok ? "PASS" : "FAIL", what.toRawUTF8());
    if (! ok) ++failures;
}
static juce::String f1 (double v) { return juce::String (v, 1); }
static juce::String f2 (double v) { return juce::String (v, 2); }
static double db (double e) { return 10.0 * std::log10 (e + 1e-20); }

static std::unique_ptr<APP> makeProc (float depth, float pan = 0, bool keep = false)
{
    auto p = std::make_unique<APP>();
    p->setPlayConfigDetails (2, 2, SR, BS);
    p->apvts.getParameter ("depth")->setValueNotifyingHost (p->apvts.getParameter ("depth")->convertTo0to1 (depth));
    p->apvts.getParameter ("pan")->setValueNotifyingHost (p->apvts.getParameter ("pan")->convertTo0to1 (pan * 100.0f));
    p->apvts.getParameter ("keep")->setValueNotifyingHost (keep ? 1.0f : 0.0f);
    p->prepareToPlay (SR, BS);
    return p;
}
static void setDepth (APP& p, float d) { p.apvts.getParameter ("depth")->setValueNotifyingHost (p.apvts.getParameter ("depth")->convertTo0to1 (d)); }

static void run (APP& p, Buf& b)
{
    juce::MidiBuffer m;
    for (int s = 0; s < b.getNumSamples(); s += BS)
    {
        const int n = juce::jmin (BS, b.getNumSamples() - s);
        Buf view (b.getArrayOfWritePointers(), b.getNumChannels(), s, n);
        p.processBlock (view, m);
    }
}

static Buf noise (double seconds, bool decorrelated, unsigned seed = 1, float amp = 0.2f)
{
    std::mt19937 rng (seed);
    std::normal_distribution<float> nd (0.0f, 1.0f);
    Buf b (2, (int) (seconds * SR));
    // pink-ish: a little low-pass tilt so it isn't all treble
    float zl = 0, zr = 0;
    for (int i = 0; i < b.getNumSamples(); ++i)
    {
        const float a = nd (rng), c = decorrelated ? nd (rng) : a;
        zl = 0.6f * zl + a; zr = 0.6f * zr + c;
        b.setSample (0, i, amp * zl * 0.4f);
        b.setSample (1, i, amp * zr * 0.4f);
    }
    return b;
}

// average power per band (Hann frames, FFT 8192), from `skip` seconds on
static double bandEnergy (const float* x, int n, double lo, double hi, double skip = 0.5)
{
    constexpr int order = 13, N = 1 << order;
    juce::dsp::FFT fft (order);
    std::vector<float> buf ((size_t) N * 2);
    double e = 0; int frames = 0;
    for (int s = (int) (skip * SR); s + N <= n; s += N / 2)
    {
        std::fill (buf.begin(), buf.end(), 0.0f);
        for (int i = 0; i < N; ++i) buf[(size_t) i] = x[s + i] * (0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * i / (N - 1)));
        fft.performFrequencyOnlyForwardTransform (buf.data());
        for (int k = 1; k < N / 2; ++k)
        {
            const double f = k * SR / N;
            if (f >= lo && f < hi) e += (double) buf[(size_t) k] * buf[(size_t) k];
        }
        ++frames;
    }
    return e / juce::jmax (1, frames);
}
static std::vector<float> mono (const Buf& b, bool side = false)
{
    std::vector<float> v ((size_t) b.getNumSamples());
    for (int i = 0; i < b.getNumSamples(); ++i) v[(size_t) i] = 0.5f * (b.getSample (0, i) + (side ? -1.0f : 1.0f) * b.getSample (1, i));
    return v;
}
static double rms (const float* x, int n, int from = 0)
{
    double s = 0; for (int i = from; i < n; ++i) s += (double) x[i] * x[i];
    return std::sqrt (s / juce::jmax (1, n - from));
}

static void writeWav (const juce::File& f, const Buf& b)
{
    f.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> os (f.createOutputStream().release());
    if (auto* w = wav.createWriterFor (os.get(), SR, (unsigned) b.getNumChannels(), 24, {}, 0))
    {
        os.release();
        std::unique_ptr<juce::AudioFormatWriter> writer (w);
        writer->writeFromAudioSampleBuffer (b, 0, b.getNumSamples());
    }
}

// ── 1. AS IS = untouched ─────────────────────────────────────────────────────
static void identityTests()
{
    std::printf ("\n== AS IS passes audio untouched ==\n");
    auto p = makeProc (adp::asIsDepth);
    auto in = noise (2.0, true), out = in;
    run (*p, out);
    float maxDiff = 0;
    for (int c = 0; c < 2; ++c) for (int i = 0; i < in.getNumSamples(); ++i) maxDiff = juce::jmax (maxDiff, std::abs (in.getSample (c, i) - out.getSample (c, i)));
    check (maxDiff < 1.0e-5f, "depth 25 (AS IS): max difference " + juce::String (maxDiff, 8));
}

// ── 2. depth sweep moves every cue the right way ─────────────────────────────
static void cueTests()
{
    std::printf ("\n== DEPTH moves the cues (noise, decorrelated L/R) ==\n");
    const float depths[] = { 0.0f, 25.0f, 50.0f, 75.0f, 100.0f };
    auto in = noise (4.0, true, 7);
    std::vector<double> hf, pres, widthDb, level, levelKeep;
    std::printf ("   depth   air(8-16k)  presence(2.5-4.5k)  side/mid>300Hz   level   level KEEP\n");
    for (float d : depths)
    {
        auto o = in; auto p = makeProc (d); run (*p, o);
        auto ok = in; auto pk = makeProc (d, 0, true); run (*pk, ok);
        const auto m = mono (o), s = mono (o, true);
        const double ref = bandEnergy (m.data(), (int) m.size(), 250, 1000);
        hf.push_back (db (bandEnergy (m.data(), (int) m.size(), 8000, 16000) / ref));
        pres.push_back (db (bandEnergy (m.data(), (int) m.size(), 2500, 4500) / ref));
        widthDb.push_back (db (bandEnergy (s.data(), (int) s.size(), 300, 12000) / bandEnergy (m.data(), (int) m.size(), 300, 12000)));
        const int from = (int) (0.5 * SR);
        level.push_back (20 * std::log10 (rms (o.getReadPointer (0), o.getNumSamples(), from)));
        levelKeep.push_back (20 * std::log10 (rms (ok.getReadPointer (0), ok.getNumSamples(), from)));
        std::printf ("   %5.0f   %8.2f    %8.2f           %8.2f       %7.2f   %7.2f\n", d, hf.back(), pres.back(), widthDb.back(), level.back(), levelKeep.back());
    }
    auto falling = [] (const std::vector<double>& v, size_t from) { for (size_t i = from + 1; i < v.size(); ++i) if (v[i] >= v[i - 1]) return false; return true; };
    check (falling (hf, 0), "air (8-16 kHz) falls every step from front to back");
    check (falling (pres, 0), "presence (2.5-4.5 kHz) falls every step from front to back");
    check (falling (widthDb, 1), "the image narrows every step behind AS IS");
    check (falling (level, 0), "it gets quieter as it moves back (KEEP LEVEL off)");
    check (hf[4] - hf[1] < -8.0, "far back: air down " + f1 (hf[1] - hf[4]) + " dB (> 8)");
    // 1.0.1: KEEP LEVEL is matched by loudness on real-ish sounds (far group, LUFS). Fully decorrelated hiss is the
    // worst case (all side, all top) and still drops at the back; it only has to be well above KEEP LEVEL off.
    check (levelKeep[4] > level[4] + 3.0, "KEEP LEVEL: far back " + f2 (levelKeep[4] - level[4]) + " dB louder than with KEEP LEVEL off (> 3; loudness match is checked in the far group)");
}

// ── 3. impulse: direct vs room, reflection timing ───────────────────────────
static void impulseTests()
{
    std::printf ("\n== Clicks: direct sound vs room, early reflections ==\n");
    const float depths[] = { 25.0f, 50.0f, 75.0f, 100.0f };
    std::vector<double> drr, erMs;
    for (float d : depths)
    {
        auto p = makeProc (d);
        Buf b (2, (int) (1.5 * SR)); b.clear();
        run (*p, b);   // settle
        b.clear();
        const int at = 1000;
        b.setSample (0, at, 0.8f); b.setSample (1, at, 0.8f);
        run (*p, b);
        const auto m = mono (b);
        double direct = 0, room = 0;
        for (int i = at; i < at + (int) (0.0015 * SR); ++i) direct += (double) m[(size_t) i] * m[(size_t) i];
        for (int i = at + (int) (0.0015 * SR); i < at + (int) (0.4 * SR); ++i) room += (double) m[(size_t) i] * m[(size_t) i];
        drr.push_back (db (direct / (room + 1e-20)));
        // first reflection: the direct sound is identical in L and R (centred impulse), so the side
        // signal holds only the reflections; find the first sample reaching a quarter of its peak
        const auto sd = mono (b, true);
        float big = 0; const int w0 = at, w1 = at + (int) (0.06 * SR);
        for (int i = w0; i < w1; ++i) big = juce::jmax (big, std::abs (sd[(size_t) i]));
        int first = -1;
        for (int i = w0; i < w1 && big > 1.0e-5f; ++i) if (std::abs (sd[(size_t) i]) > 0.25f * big) { first = i; break; }
        erMs.push_back (first < 0 ? -1.0 : (first - at) * 1000.0 / SR);
        std::printf ("   depth %5.0f   direct/room %7.2f dB   first reflection %6.2f ms\n", d, drr.back(), erMs.back());
    }
    bool drrFalls = true; for (size_t i = 1; i < drr.size(); ++i) drrFalls &= drr[i] < drr[i - 1];
    check (drrFalls, "direct-to-room ratio falls as it moves back");
    check (erMs[1] > 0 && erMs[2] > 0 && erMs[3] > 0 && erMs[1] > erMs[2] && erMs[2] > erMs[3],
           "reflections arrive sooner after the direct sound further back (" + f1 (erMs[1]) + " > " + f1 (erMs[2]) + " > " + f1 (erMs[3]) + " ms)");
    check (drr[0] > 60.0, "AS IS adds no room (" + f1 (drr[0]) + " dB)");
}

// ── 4. the low end only follows the level ────────────────────────────────────
static void lowTests()
{
    std::printf ("\n== Below 120 Hz: mono and dry ==\n");
    // 55 Hz sine (mono) + decorrelated hiss on top
    auto in = noise (4.0, true, 3, 0.05f);
    for (int i = 0; i < in.getNumSamples(); ++i)
    {
        const float s = 0.4f * std::sin (juce::MathConstants<float>::twoPi * 55.0f * (float) i / (float) SR);
        in.addSample (0, i, s); in.addSample (1, i, s);
    }
    for (float d : { 0.0f, 100.0f })
    {
        auto out = in; auto p = makeProc (d); run (*p, out);
        const auto c = adp::cuesFor (d, false);
        const float g = juce::Decibels::decibelsToGain (c.levelDb);
        const auto mi = mono (in), mo = mono (out), so = mono (out, true);
        // residual: out - in*gain in the 30-90 Hz band
        std::vector<float> res (mi.size());
        for (size_t i = 0; i < mi.size(); ++i) res[i] = mo[i] - g * mi[i];
        const double e = bandEnergy (mo.data(), (int) mo.size(), 30, 90), r = bandEnergy (res.data(), (int) res.size(), 30, 90);
        // the hiss is decorrelated, so the input has some side of its own: compare against input side x level
        const auto si = mono (in, true);
        std::vector<float> sres (si.size());
        for (size_t i = 0; i < si.size(); ++i) sres[i] = so[i] - g * si[i];
        const double side = bandEnergy (sres.data(), (int) sres.size(), 30, 90);
        check (db (r / e) < -30.0, "depth " + f1 (d) + ": low end = input x level, residual " + f1 (db (r / e)) + " dB (< -30)");
        check (db (side / e) < -50.0, "depth " + f1 (d) + ": nothing stereo added below 90 Hz (" + f1 (db (side / e)) + " dB)");
    }
}

// ── 5. no clicks when moving ─────────────────────────────────────────────────
static void clickTests()
{
    std::printf ("\n== Moving it while it plays: no clicks ==\n");
    Buf in (2, (int) (3.0 * SR));
    for (int i = 0; i < in.getNumSamples(); ++i)
    {
        const float s = 0.25f * std::sin (juce::MathConstants<float>::twoPi * 330.0f * (float) i / (float) SR);
        in.setSample (0, i, s); in.setSample (1, i, s);
    }
    auto out = in;
    auto p = makeProc (0.0f);
    juce::MidiBuffer m;
    const int blocks = out.getNumSamples() / BS;
    for (int k = 0; k < blocks; ++k)
    {
        const float t = (float) k / (float) blocks;                       // 0 -> 100 -> 0, plus a jump
        float d = t < 0.5f ? 200.0f * t : 200.0f * (1.0f - t);
        if (k == blocks / 4) d = 100.0f;                                  // a sudden jump (automation step)
        setDepth (*p, d);
        Buf view (out.getArrayOfWritePointers(), 2, k * BS, BS);
        p->processBlock (view, m);
    }
    const auto mo = mono (out);
    const double total = bandEnergy (mo.data(), blocks * BS, 20, 20000, 0.1), hf = bandEnergy (mo.data(), blocks * BS, 7000, 20000, 0.1);
    check (db (hf / total) < -60.0, "330 Hz tone swept front -> back -> front with a jump: energy above 7 kHz " + f1 (db (hf / total)) + " dB (< -60)");
    float maxStep = 0;
    for (int i = (int) (0.1 * SR); i < blocks * BS; ++i) maxStep = juce::jmax (maxStep, std::abs (mo[(size_t) i] - mo[(size_t) i - 1]));
    const float sineStep = 0.25f * juce::MathConstants<float>::twoPi * 330.0f / (float) SR * 1.8f;
    check (maxStep < sineStep, "largest sample-to-sample step " + juce::String (maxStep, 4) + " (a clean tone moves up to " + juce::String (sineStep, 4) + ")");
}

// ── 6. mono compatibility ────────────────────────────────────────────────────
static void monoTests()
{
    std::printf ("\n== Mono compatibility ==\n");
    auto in = noise (4.0, true, 11);
    auto ratio = [] (const Buf& b)
    {
        double st = 0, mo = 0;
        for (int i = (int) (0.5 * SR); i < b.getNumSamples(); ++i)
        {
            const double l = b.getSample (0, i), r = b.getSample (1, i);
            st += l * l + r * r; mo += 0.5 * (l + r) * (l + r);
        }
        return db (mo / st);
    };
    const double r0 = ratio (in);
    for (float d : { 50.0f, 100.0f })
    {
        auto out = in; auto p = makeProc (d); run (*p, out);
        const double r = ratio (out);
        check (r > r0 - 1.0, "depth " + f1 (d) + ": mono sum keeps " + f2 (r) + " dB of the stereo energy (input " + f2 (r0) + ")");
    }
    // a mono track (1 in, 1 out) also works
    auto p = std::make_unique<APP>();
    p->setPlayConfigDetails (1, 1, SR, BS);
    setDepth (*p, 90.0f);
    p->prepareToPlay (SR, BS);
    Buf b (1, (int) SR); for (int i = 0; i < b.getNumSamples(); ++i) b.setSample (0, i, 0.1f * std::sin ((float) i * 0.05f));
    run (*p, b);
    check (std::isfinite (b.getSample (0, 1000)) && rms (b.getReadPointer (0), b.getNumSamples()) > 0.01, "mono in / mono out runs");
}

// ── 7. CPU ───────────────────────────────────────────────────────────────────
static void cpuTests()
{
    std::printf ("\n== CPU (20 instances) ==\n");
    std::vector<std::unique_ptr<APP>> ps;
    for (int i = 0; i < 20; ++i) ps.push_back (makeProc (30.0f + 3.5f * (float) i, 0.0f, i % 2 == 0));
    auto src = noise (1.0, true, 5);
    Buf b (2, BS);
    juce::MidiBuffer m;
    const int blocksPer = (int) (10.0 * SR / BS);   // 10 s of audio each
    const auto t0 = juce::Time::getHighResolutionTicks();
    for (int k = 0; k < blocksPer; ++k)
        for (auto& p : ps)
        {
            const int off = (k * BS) % (src.getNumSamples() - BS);
            for (int c = 0; c < 2; ++c) b.copyFrom (c, 0, src, c, off, BS);
            p->processBlock (b, m);
        }
    const double secs = juce::Time::highResolutionTicksToSeconds (juce::Time::getHighResolutionTicks() - t0);
    const double perBlockUs = secs / (blocksPer * 20.0) * 1.0e6, rt = secs / (10.0 * 20.0) * 100.0;
    std::printf ("   %.1f us per 512-sample block per instance = %.3f%% of real time per instance (background priority, may run slow)\n", perBlockUs, rt);
    check (rt < 2.0, "one instance under 2% of a core (" + juce::String (rt, 3) + "%)");
}

// ── 8. no allocations on the audio thread ────────────────────────────────────
static void allocTests()
{
    std::printf ("\n== No allocations in processBlock ==\n");
    auto p = makeProc (40.0f);
    auto src = noise (2.0, true);
    Buf b (2, BS); juce::MidiBuffer m;
    for (int c = 0; c < 2; ++c) b.copyFrom (c, 0, src, c, 0, BS);
    p->processBlock (b, m);
    allocCount = 0; countAllocs = true;
    for (int k = 0; k < 300; ++k)
    {
        setDepth (*p, (float) ((k * 7) % 101));
        for (int c = 0; c < 2; ++c) b.copyFrom (c, 0, src, c, (k * BS) % (src.getNumSamples() - BS), BS);
        p->processBlock (b, m);
    }
    countAllocs = false;
    check (allocCount.load() == 0, "300 blocks with depth jumping around: " + juce::String (allocCount.load()) + " allocations");
}

// ── 9. the master link ───────────────────────────────────────────────────────
struct GestureCounter : juce::AudioProcessorListener
{
    int begins = 0, ends = 0, changes = 0;
    void audioProcessorParameterChanged (juce::AudioProcessor*, int, float) override { ++changes; }
    void audioProcessorChanged (juce::AudioProcessor*, const ChangeDetails&) override {}
    void audioProcessorParameterChangeGestureBegin (juce::AudioProcessor*, int) override { ++begins; }
    void audioProcessorParameterChangeGestureEnd (juce::AudioProcessor*, int) override { ++ends; }
};

static void linkTests()
{
    std::printf ("\n== MASTER sees and moves every track ==\n");
    auto& reg = adp::Registry::get();
    const int before = reg.count();
    auto a = makeProc (25), b = makeProc (25), c = makeProc (25), mst = makeProc (25);
    a->setTrackName ("Kick", true); b->setTrackName ("Vocal", true); c->setTrackName ("Pad", true);
    mst->setMaster (true);
    auto snap = reg.snapshot();
    int tracks = 0, masters = 0;
    for (auto& e : snap) { if (e.master) ++masters; else if (e.id == a->getId() || e.id == b->getId() || e.id == c->getId()) ++tracks; }
    check (reg.count() == before + 4 && tracks == 3 && masters >= 1, "4 instances signed in: 3 tracks + 1 master");
    bool names = false; for (auto& e : snap) if (e.id == b->getId()) names = e.name == "VOCAL";
    check (names, "the master sees the track's name");

    GestureCounter gc; b->addListener (&gc);
    check (reg.move (b->getId(), 80.0f, -0.5f, 0) && reg.move (b->getId(), 81.0f, -0.5f, 1) && reg.move (b->getId(), 82.0f, -0.5f, 2),
           "drag a dot on the master: start, move, end");
    b->removeListener (&gc);
    check (std::abs (b->getDepth() - 82.0f) < 0.05f && std::abs (b->getPan() + 0.5f) < 0.005f, "that track's own AutoDepth moved: depth " + f1 (b->getDepth()) + ", pan " + f2 (b->getPan()));
    check (std::abs (a->getDepth() - 25.0f) < 0.01f && std::abs (c->getDepth() - 25.0f) < 0.01f, "the other tracks didn't move");
    check (gc.begins == 2 && gc.ends == 2 && gc.changes >= 6, "the host sees one gesture per parameter (" + juce::String (gc.begins) + " begins, " + juce::String (gc.ends) + " ends)");
    check (! reg.move (mst->getId(), 50.0f, 0.0f, -1), "a master can't be moved");

    // delete a track while the master is dragging it
    check (reg.move (c->getId(), 60.0f, 0.2f, 0), "start dragging Pad");
    const int cid = c->getId();
    c.reset();
    const bool moved = reg.move (cid, 61.0f, 0.2f, 1), ended = reg.move (cid, 61.0f, 0.2f, 2);
    check (! moved && ! ended && reg.count() == before + 3, "Pad deleted mid-drag: the drag just stops, nothing crashes");

    // the master passes audio untouched even with its own depth set far back
    setDepth (*mst, 100.0f);
    auto in = noise (1.0, true), out = in;
    run (*mst, out);
    float diff = 0; for (int ch = 0; ch < 2; ++ch) for (int i = 0; i < in.getNumSamples(); ++i) diff = juce::jmax (diff, std::abs (in.getSample (ch, i) - out.getSample (ch, i)));
    check (diff == 0.0f, "MASTER passes audio through untouched");
}

// ── 9b. WIDE: at the back but still wide ─────────────────────────────────────
static void setWideParam (APP& p, bool on) { p.apvts.getParameter ("wide")->setValueNotifyingHost (on ? 1.0f : 0.0f); }

template <typename E>
static Buf engineRender (const Buf& in, const std::vector<float>& depthPerBlock, bool keep)
{
    E e; e.setTarget (depthPerBlock[0], 0.15f, keep); e.prepare (SR, BS);
    Buf out = in;
    int blk = 0;
    for (int s = 0; s < out.getNumSamples(); s += BS, ++blk)
    {
        const int n = juce::jmin (BS, out.getNumSamples() - s);
        e.setTarget (depthPerBlock[(size_t) juce::jmin (blk, (int) depthPerBlock.size() - 1)], 0.15f, keep);
        e.process (out.getWritePointer (0, s), out.getWritePointer (1, s), n);
    }
    return out;
}

static double sideToMid (const Buf& b, double lo, double hi)
{
    auto m = mono (b), sd = mono (b, true);
    return db (bandEnergy (sd.data(), (int) sd.size(), lo, hi) / bandEnergy (m.data(), (int) m.size(), lo, hi));
}

static void wideTests()
{
    std::printf ("\n== WIDE ==\n");
    // 1. WIDE off is the 0.1.0 sound, bit for bit (still depths and a moving sweep, KEEP LEVEL off and on)
    {
        auto in = noise (3.0, true, 21);
        float worst = 0;
        for (bool keep : { false, true })
        {
            for (float d : { 0.0f, 10.0f, 20.0f, 25.0f })   // 1.0.1 changed behind AS IS on purpose (see the far group)
            {
                const std::vector<float> dp { d };
                auto a = engineRender<adp::Engine> (in, dp, keep), b = engineRender<adp010::Engine> (in, dp, keep);
                for (int c = 0; c < 2; ++c) for (int i = 0; i < a.getNumSamples(); ++i) worst = juce::jmax (worst, std::abs (a.getSample (c, i) - b.getSample (c, i)));
            }
            std::vector<float> sweep;
            for (int i = 0; i < 300; ++i) sweep.push_back ((float) (12.5 + 12.5 * std::sin (i * 0.07)));
            auto a = engineRender<adp::Engine> (in, sweep, keep), b = engineRender<adp010::Engine> (in, sweep, keep);
            for (int c = 0; c < 2; ++c) for (int i = 0; i < a.getNumSamples(); ++i) worst = juce::jmax (worst, std::abs (a.getSample (c, i) - b.getSample (c, i)));
        }
        check (worst == 0.0f, "WIDE off, AS IS and in front = AutoDepth 0.1.0 bit for bit at 4 depths + a moving sweep, KEEP LEVEL off/on (max diff " + juce::String (worst, 10) + ")");
    }
    // 2. width at the back: a partly wide source (side 6 dB under mid)
    Buf src (2, (int) (4.0 * SR));
    {
        auto common = noise (4.0, false, 31), apart = noise (4.0, true, 32);
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < src.getNumSamples(); ++i) src.setSample (c, i, common.getSample (c, i) + 0.6f * apart.getSample (c, i));
    }
    const double sIn = sideToMid (src, 150.0, 16000.0);
    double sOff = 0, sOn = 0;
    for (bool w : { false, true })
    {
        auto out = src; auto p = makeProc (100.0f); setWideParam (*p, w); p->prepareToPlay (SR, BS); run (*p, out);
        (w ? sOn : sOff) = sideToMid (out, 150.0, 16000.0);
    }
    check (sOn >= sIn - 0.05, "depth 100, WIDE on: side vs mid " + f1 (sOn) + " dB keeps the input's " + f1 (sIn) + " dB (WIDE off narrows to " + f1 (sOff) + ")");
    check (sOn > sOff + 2.0, "depth 100: WIDE on is " + f1 (sOn - sOff) + " dB wider than WIDE off (> 2)");

    // 3. the room: mono burst in, how alike are L and R in the tail
    auto tailCorr = [] (bool w)
    {
        Buf b (2, (int) (1.5 * SR)); b.clear();
        std::mt19937 rng (5); std::normal_distribution<float> nd (0.0f, 0.3f);
        for (int i = 0; i < (int) (0.02 * SR); ++i) { const float v = nd (rng); b.setSample (0, i, v); b.setSample (1, i, v); }
        auto p = makeProc (100.0f); setWideParam (*p, w); p->prepareToPlay (SR, BS); run (*p, b);
        double lr = 0, ll = 0, rr = 0;
        for (int i = (int) (0.06 * SR); i < (int) (0.9 * SR); ++i)
        {
            const double l = b.getSample (0, i), r = b.getSample (1, i);
            lr += l * r; ll += l * l; rr += r * r;
        }
        return lr / std::sqrt (ll * rr + 1e-30);
    };
    const double cOff = tailCorr (false), cOn = tailCorr (true);
    check (cOn < cOff - 0.15, "room tail L/R correlation: WIDE on " + f2 (cOn) + " vs off " + f2 (cOff) + " (wider)");

    // 4. low end: nothing stereo added below 90 Hz, mono source
    {
        auto in = noise (4.0, false, 41, 0.3f);
        auto out = in; auto p = makeProc (100.0f); setWideParam (*p, true); p->prepareToPlay (SR, BS); run (*p, out);
        auto sd = mono (out, true), m = mono (out);
        const double sLow = db (bandEnergy (sd.data(), (int) sd.size(), 20.0, 90.0) / bandEnergy (m.data(), (int) m.size(), 20.0, 90.0));
        check (sLow < -50.0, "WIDE on, depth 100: side below 90 Hz " + f1 (sLow) + " dB (< -50, low end stays mono)");
    }
    // 5. mono compatibility with WIDE on
    auto monoLoss = [] (const Buf& b)
    {
        double st = 0, mo = 0;
        for (int i = (int) (0.5 * SR); i < b.getNumSamples(); ++i)
        {
            const double l = b.getSample (0, i), r = b.getSample (1, i);
            st += 0.5 * (l * l + r * r); mo += 0.25 * (l + r) * (l + r);
        }
        return db (mo / st);
    };
    for (float d : { 50.0f, 100.0f })
    {
        auto in = noise (4.0, false, 51);      // a mono source: any loss is what WIDE adds
        auto out = in; auto p = makeProc (d); setWideParam (*p, true); p->prepareToPlay (SR, BS); run (*p, out);
        const double l = monoLoss (out);
        check (l > -3.0, "depth " + f1 (d) + ", WIDE on, mono source: mono fold-down loses " + f2 (-l) + " dB (< 3)");
        auto in2 = src; auto p2 = makeProc (d); setWideParam (*p2, true); p2->prepareToPlay (SR, BS); run (*p2, in2);
        const double l2 = monoLoss (in2), l0 = monoLoss (src);
        check (l2 > l0 - 3.0, "depth " + f1 (d) + ", WIDE on, wide source: mono fold-down " + f2 (l2) + " dB vs input " + f2 (l0) + " (within 3)");
    }
    // 6. KEEP LEVEL still holds with WIDE
    {
        auto in = noise (3.0, true, 61);
        double lv0 = 0, lo = 1e9, hi = -1e9;
        for (float d : { 25.0f, 50.0f, 75.0f, 100.0f })
        {
            auto out = in; auto p = makeProc (d, 0, true); setWideParam (*p, true); p->prepareToPlay (SR, BS); run (*p, out);
            const double l = 20.0 * std::log10 (rms (out.getReadPointer (0), out.getNumSamples(), (int) (0.5 * SR)) + rms (out.getReadPointer (1), out.getNumSamples(), (int) (0.5 * SR)));
            if (d == 25.0f) lv0 = l;
            lo = juce::jmin (lo, l - lv0); hi = juce::jmax (hi, l - lv0);
        }
        check (hi < 1.0, "KEEP LEVEL + WIDE on hiss: never louder than AS IS (+" + f2 (hi) + " dB, lowest " + f2 (lo) + "; loudness match on music is in the far group)");
    }
    // 7. switching WIDE while a tone plays doesn't click
    {
        const int n = (int) (4.0 * SR);
        Buf b (2, n);
        for (int i = 0; i < n; ++i) { const float v = 0.3f * std::sin (juce::MathConstants<float>::twoPi * 330.0f * (float) i / (float) SR); b.setSample (0, i, v); b.setSample (1, i, v * 0.9f); }
        auto p = makeProc (80.0f);
        juce::MidiBuffer m;
        int blk = 0;
        for (int s = 0; s < n; s += BS, ++blk)
        {
            if (blk % 40 == 20) setWideParam (*p, (blk / 40) % 2 == 0);
            Buf view (b.getArrayOfWritePointers(), 2, s, juce::jmin (BS, n - s));
            p->processBlock (view, m);
        }
        auto mm = mono (b), sd = mono (b, true);
        const double hf = bandEnergy (mm.data(), n, 7000.0, 20000.0) + bandEnergy (sd.data(), n, 7000.0, 20000.0);
        const double total = bandEnergy (mm.data(), n, 20.0, 20000.0) + bandEnergy (sd.data(), n, 20.0, 20000.0);
        check (db (hf / total) < -60.0, "330 Hz tone, WIDE switched on/off 4 times: energy above 7 kHz " + f1 (db (hf / total)) + " dB (< -60)");
    }
    // 8. saved with the song; a 0.1.0 song loads with WIDE off
    {
        auto a = makeProc (70.0f); a->setWide (true);
        juce::MemoryBlock mb; a->getStateInformation (mb);
        auto b = makeProc (25);
        b->setStateInformation (mb.getData(), (int) mb.getSize());
        check (b->getWide() && std::abs (b->getDepth() - 70.0f) < 0.01f, "WIDE comes back with the song");
        auto xml = juce::AudioProcessor::getXmlFromBinary (mb.getData(), (int) mb.getSize());
        for (auto* c = xml->getFirstChildElement(); c != nullptr;)
        {
            auto* next = c->getNextElement();
            if (c->getStringAttribute ("id") == "wide") xml->removeChildElement (c, true);
            c = next;
        }
        juce::MemoryBlock old; juce::AudioProcessor::copyXmlToBinary (*xml, old);
        auto d = makeProc (25);
        d->setStateInformation (old.getData(), (int) old.getSize());
        check (! d->getWide() && std::abs (d->getDepth() - 70.0f) < 0.01f, "a song saved before WIDE existed loads with WIDE off");
    }
}

// ── 9b. WIDE mid/side (0.2) ──────────────────────────────────────────────────
template <typename E>
static Buf renderWide (const Buf& in, const std::vector<float>& depthPerBlock, bool wide, bool keep = false)
{
    E e; e.setTarget (depthPerBlock[0], 0.0f, keep, wide); e.prepare (SR, BS);
    Buf out = in;
    int blk = 0;
    for (int s = 0; s < out.getNumSamples(); s += BS, ++blk)
    {
        const int n = juce::jmin (BS, out.getNumSamples() - s);
        e.setTarget (depthPerBlock[(size_t) juce::jmin (blk, (int) depthPerBlock.size() - 1)], 0.0f, keep, wide);
        e.process (out.getWritePointer (0, s), out.getWritePointer (1, s), n);
    }
    return out;
}
// 1.0.1 changed the sound behind AS IS for everything, so the M/S move (0.2) is measured against the same engine
// with only the M/S stage switched off (= 0.1.1's WIDE on today's engine).
static Buf renderNoMS (const Buf& in, const std::vector<float>& depthPerBlock)
{
    adp::Engine e; e.setTarget (depthPerBlock[0], 0.0f, false, true); e.prepare (SR, BS);
    e.testNoMS = true;
    Buf out = in;
    for (int s = 0; s < out.getNumSamples(); s += BS)
        e.process (out.getWritePointer (0, s), out.getWritePointer (1, s), juce::jmin (BS, out.getNumSamples() - s));
    return out;
}
static double bandDb (const std::vector<float>& v, double lo, double hi) { return db (bandEnergy (v.data(), (int) v.size(), lo, hi)); }

static void msTests()
{
    std::printf ("\n== WIDE pushes back in mid/side ==\n");
    // source: wide noise above 400 Hz + a mono low end (60 + 150 Hz)
    const int n = (int) (5.0 * SR);
    Buf src (2, n);
    {
        auto wideN = noise (5.0, true, 71), common = noise (5.0, false, 72);
        Biquad h[2][2];
        for (int c = 0; c < 2; ++c) { h[c][0].highPass (SR, 400.0); h[c][1].highPass (SR, 400.0); }
        for (int i = 0; i < n; ++i)
        {
            const float lowv = 0.25f * std::sin (juce::MathConstants<float>::twoPi * 60.0f * (float) i / (float) SR)
                             + 0.12f * std::sin (juce::MathConstants<float>::twoPi * 150.0f * (float) i / (float) SR);
            for (int c = 0; c < 2; ++c)
            {
                const float x = 0.5f * wideN.getSample (c, i) + 0.6f * common.getSample (c, i);
                src.setSample (c, i, h[c][1].process (h[c][0].process (x, 0), 0) + lowv);
            }
        }
    }
    const std::vector<float> d100 { 100.0f };
    auto now = renderWide<adp::Engine> (src, d100, true), was = renderNoMS (src, d100);
    auto mN = mono (now), mW = mono (was), sN = mono (now, true), sW = mono (was, true);
    const double midDip = bandDb (mN, 700.0, 2500.0) - bandDb (mW, 700.0, 2500.0);
    const double sideAll = bandDb (sN, 500.0, 12000.0) - bandDb (sW, 500.0, 12000.0);
    // the side lift on its own: a side-only source (L = -R) has no mid, so no room - only the direct side
    double sideUp = 0, sideUpLow = 0;
    {
        auto sOnly = src;
        for (int i = 0; i < n; ++i) { const float sd = 0.5f * (src.getSample (0, i) - src.getSample (1, i)); sOnly.setSample (0, i, sd); sOnly.setSample (1, i, -sd); }
        auto a = renderWide<adp::Engine> (sOnly, d100, true), b = renderNoMS (sOnly, d100);
        auto sa = mono (a, true), sb = mono (b, true);
        sideUp = bandDb (sa, 500.0, 12000.0) - bandDb (sb, 500.0, 12000.0);
        sideUpLow = bandDb (sa, 400.0, 500.0) - bandDb (sb, 400.0, 500.0);
    }
    const double midLow = bandDb (mN, 40.0, 180.0) - bandDb (mW, 40.0, 180.0);
    const double sideLow = bandDb (sN, 20.0, 200.0) - bandDb (sW, 20.0, 200.0);
    const double sideSub = bandDb (sN, 20.0, 120.0) - bandDb (mN, 20.0, 120.0);
    check (midDip < -2.4 && midDip > -3.2, "WIDE on, depth 100: mid 700 Hz-2.5 kHz " + f2 (midDip) + " dB vs WIDE without M/S (about -3)");
    check (sideUp > 2.7 && sideUp < 3.2 && sideUpLow > 2.0, "WIDE on, depth 100: sides above 500 Hz " + f2 (sideUp) + " dB vs WIDE without M/S (about +3; 400-500 Hz " + f2 (sideUpLow) + ")");
    check (sideAll > 1.0, "WIDE on, depth 100, whole mix: sides " + f2 (sideAll) + " dB vs WIDE without M/S (the room's side isn't lifted)");
    check (std::abs (midLow) < 0.3, "WIDE on, depth 100: mid below 180 Hz " + f2 (midLow) + " dB vs WIDE without M/S (unchanged)");
    check (std::abs (sideLow) < 1.0 && sideSub < -50.0, "WIDE on, depth 100: side below 200 Hz " + f2 (sideLow) + " dB vs WIDE without M/S (untouched), below 120 Hz " + f1 (sideSub) + " dB under the mid");
    // every third-octave of the mono fold-down: within 3 dB of WIDE without M/S, nothing cancels
    double worst = 0; double worstF = 0;
    for (double f = 250.0; f < 16000.0; f *= 1.26)
    {
        const double d = bandDb (mN, f, f * 1.26) - bandDb (mW, f, f * 1.26);
        if (d < worst) { worst = d; worstF = f; }
    }
    check (worst > -3.1, "mono fold-down, every third-octave 250 Hz-16 kHz: worst " + f2 (worst) + " dB at " + juce::String ((int) worstF) + " Hz (within 3 dB, no cancelling)");
    // depth 62 (half way back): half the move
    {
        const std::vector<float> d62 { 62.5f };
        auto a = renderWide<adp::Engine> (src, d62, true), b = renderNoMS (src, d62);
        auto ma = mono (a), mb = mono (b);
        const double dip = bandDb (ma, 700.0, 2500.0) - bandDb (mb, 700.0, 2500.0);
        check (dip < -1.1 && dip > -1.9, "WIDE on, half way back: mid dip " + f2 (dip) + " dB (scales with distance)");
    }
    // forward of AS IS: no mid/side change
    {
        const std::vector<float> d10 { 10.0f };
        auto a = renderWide<adp::Engine> (src, d10, true), b = renderWide<adp011::Engine> (src, d10, true);
        float md = 0;
        for (int c = 0; c < 2; ++c) for (int i = 0; i < n; ++i) md = juce::jmax (md, std::abs (a.getSample (c, i) - b.getSample (c, i)));
        check (md == 0.0f, "WIDE on, in front of AS IS: same as 0.1.1 bit for bit (max diff " + juce::String (md, 10) + ")");
    }
    // a mono source: the side lift has nothing to lift
    {
        auto m = noise (4.0, false, 73);
        auto a = renderWide<adp::Engine> (m, d100, true), b = renderNoMS (m, d100);
        auto sa = mono (a, true), sb = mono (b, true);
        const double extra = bandDb (sa, 300.0, 12000.0) - bandDb (sb, 300.0, 12000.0);
        check (extra < 0.5, "mono source, WIDE on, depth 100: side " + f2 (extra) + " dB vs WIDE without M/S (no fake width added)");
    }
    // WIDE off: 0.1.1 bit for bit (still depths and a sweep)
    {
        auto in = noise (3.0, true, 74);
        float md = 0;
        std::vector<float> sweep;
        for (int i = 0; i < 300; ++i) sweep.push_back ((float) (50.0 + 50.0 * std::sin (i * 0.07)));
        for (auto& v : sweep) v = 12.5f + (v - 50.0f) * 0.25f;   // 1.0.1 changed behind AS IS on purpose: the front half must still match
        for (auto dp : { std::vector<float> { 0.0f }, std::vector<float> { 10.0f }, std::vector<float> { 25.0f }, sweep })
            for (bool keep : { false, true })
            {
                auto a = renderWide<adp::Engine> (in, dp, false, keep), b = renderWide<adp011::Engine> (in, dp, false, keep);
                for (int c = 0; c < 2; ++c) for (int i = 0; i < a.getNumSamples(); ++i) md = juce::jmax (md, std::abs (a.getSample (c, i) - b.getSample (c, i)));
            }
        check (md == 0.0f, "WIDE off, AS IS and in front: AutoDepth 0.1.1 bit for bit (3 depths + a sweep, KEEP LEVEL off/on, max diff " + juce::String (md, 10) + ")");
    }
    // automating depth + switching WIDE on a tone: no clicks
    {
        const int nn = (int) (6.0 * SR);
        Buf b (2, nn);
        for (int i = 0; i < nn; ++i)
        {
            const float v = 0.3f * std::sin (juce::MathConstants<float>::twoPi * 440.0f * (float) i / (float) SR);
            const float w = 0.2f * std::sin (juce::MathConstants<float>::twoPi * 660.0f * (float) i / (float) SR);
            b.setSample (0, i, v + w); b.setSample (1, i, v - w);
        }
        auto p = makeProc (25.0f);
        juce::MidiBuffer mm;
        int blk = 0;
        for (int s = 0; s < nn; s += BS, ++blk)
        {
            setDepth (*p, (float) (62.5 + 37.5 * std::sin (blk * 0.02)));
            if (blk % 50 == 25) setWideParam (*p, (blk / 50) % 2 == 0);
            Buf view (b.getArrayOfWritePointers(), 2, s, juce::jmin (BS, nn - s));
            p->processBlock (view, mm);
        }
        auto m1 = mono (b), s1 = mono (b, true);
        const double hf = bandEnergy (m1.data(), nn, 7000.0, 20000.0) + bandEnergy (s1.data(), nn, 7000.0, 20000.0);
        const double tot = bandEnergy (m1.data(), nn, 20.0, 20000.0) + bandEnergy (s1.data(), nn, 20.0, 20000.0);
        check (db (hf / tot) < -60.0, "tones, depth automated 25-100 + WIDE switched 6 times: energy above 7 kHz " + f1 (db (hf / tot)) + " dB (< -60, no clicks)");
    }
    // the readout shows the move
    {
        const auto c = adp::cuesFor (100.0f, false, 1.0f), c2 = adp::cuesFor (100.0f, false, 0.0f), c3 = adp::cuesFor (10.0f, false, 1.0f);
        check (std::abs (c.midDb + 3.0f) < 0.01f && std::abs (c.sideDb - 3.0f) < 0.01f && c2.midDb == 0.0f && c3.midDb == 0.0f,
               "cues: WIDE far back = MID " + f1 (c.midDb) + " dB, SIDES +" + f1 (c.sideDb) + " dB; WIDE off / in front = 0");
    }
}

// ── 9c. LEARN ────────────────────────────────────────────────────────────────
// A test sound with a known treatment. amount 0 = dry, bright, sharp attack (front); 1 = dark, roomy, soft (back).
static Buf treatedDrums (float amount, unsigned seed, double secs = 10.0)
{
    const int n = (int) (secs * SR);
    Buf b (2, n);
    std::mt19937 rng (seed); std::normal_distribution<float> nd (0.0f, 1.0f);
    const double hit = 0.25;                                  // 4 hits a second
    const float attackS = 0.0005f + 0.03f * amount;           // soft attack at the back
    const double lpHz = 18000.0 * std::pow (2400.0 / 18000.0, (double) amount);
    Biquad lp[2][2];
    for (int c = 0; c < 2; ++c) for (int k = 0; k < 2; ++k) lp[c][k].lowPass (SR, juce::jmin (lpHz, SR * 0.45));
    for (int i = 0; i < n; ++i)
    {
        const double t = std::fmod (i / SR, hit);
        const float env = (float) (juce::jmin (1.0, t / attackS) * std::exp (-t / 0.045));
        const float a = nd (rng), c2 = nd (rng);
        for (int c = 0; c < 2; ++c)
        {
            const float x = 0.3f * env * (0.8f * a + 0.2f * (c == 0 ? c2 : -c2));
            b.setSample (c, i, lp[c][1].process (lp[c][0].process (x, 0), 0));
        }
    }
    if (amount > 0.0f)   // room
    {
        juce::Reverb rv; rv.setSampleRate (SR);
        juce::Reverb::Parameters p; p.roomSize = 0.55f + 0.3f * amount; p.damping = 0.4f; p.wetLevel = 1.0f; p.dryLevel = 0.0f; p.width = 1.0f;
        rv.setParameters (p);
        Buf wet = b;
        rv.processStereo (wet.getWritePointer (0), wet.getWritePointer (1), n);
        const float w = 0.9f * amount;
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < n; ++i) b.setSample (c, i, (1.0f - 0.4f * amount) * b.getSample (c, i) + w * 0.35f * wet.getSample (c, i));
    }
    return b;
}
// a pad/synth with a known treatment (sustained, so ROOM reads from the tails between chords)
static Buf treatedSynth (float amount, double secs = 10.0)
{
    const int n = (int) (secs * SR);
    Buf b (2, n);
    const double lpHz = 16000.0 * std::pow (2000.0 / 16000.0, (double) amount);
    Biquad lp[2][2];
    for (int c = 0; c < 2; ++c) for (int k = 0; k < 2; ++k) lp[c][k].lowPass (SR, juce::jmin (lpHz, SR * 0.45));
    double ph[3] {};
    const double fs[3] = { 220.0, 277.18, 329.63 };
    const float attackS = 0.002f + 0.06f * amount;
    for (int i = 0; i < n; ++i)
    {
        const double t = std::fmod (i / SR, 0.5);
        const float env = (float) (juce::jmin (1.0, t / attackS) * (t < 0.2 ? 1.0 : std::exp (-(t - 0.2) / 0.01)));
        float x = 0;
        for (int v = 0; v < 3; ++v) { ph[v] += fs[v] / SR; ph[v] -= std::floor (ph[v]); x += (float) (2.0 * ph[v] - 1.0); }
        x *= 0.1f * env;
        for (int c = 0; c < 2; ++c) b.setSample (c, i, lp[c][1].process (lp[c][0].process (x, 0), 0));
    }
    if (amount > 0.0f)
    {
        juce::Reverb rv; rv.setSampleRate (SR);
        juce::Reverb::Parameters p; p.roomSize = 0.6f + 0.3f * amount; p.damping = 0.4f; p.wetLevel = 1.0f; p.dryLevel = 0.0f; p.width = 1.0f;
        rv.setParameters (p);
        Buf wet = b;
        rv.processStereo (wet.getWritePointer (0), wet.getWritePointer (1), n);
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < n; ++i) b.setSample (c, i, (1.0f - 0.4f * amount) * b.getSample (c, i) + 0.35f * amount * wet.getSample (c, i));
    }
    return b;
}

static void pump (int ms = 120) { juce::MessageManager::getInstance()->runDispatchLoopUntil (ms); }

// learn a buffer on a fresh AutoDepth, return the processor (learned)
static std::unique_ptr<APP> learnOn (const Buf& src, float depth = 25.0f)
{
    auto p = makeProc (depth);
    p->startLearn();
    Buf b = src;
    run (*p, b);
    pump();
    return p;
}

static void learnTests()
{
    std::printf ("\n== LEARN: where does it already sit? ==\n");
    // 1. dry bright sharp = front, dark roomy soft = back
    float front = 0, back = 0;
    {
        auto pf = learnOn (treatedDrums (0.0f, 81)), pb = learnOn (treatedDrums (1.0f, 81));
        const auto& hf = pf->getHeard(); const auto& hb = pb->getHeard();
        front = hf.depth; back = hb.depth;
        std::printf ("   dry drums:     depth %.1f  air %.1f pres %.1f rise %.1f ms gap %.1f width %.1f  -> %s\n", hf.depth, hf.airDb, hf.presenceDb, hf.riseMs, hf.gapDb, hf.widthDb, adp::heardWords (hf).toRawUTF8());
        std::printf ("   treated drums: depth %.1f  air %.1f pres %.1f rise %.1f ms gap %.1f width %.1f  -> %s\n", hb.depth, hb.airDb, hb.presenceDb, hb.riseMs, hb.gapDb, hb.widthDb, adp::heardWords (hb).toRawUTF8());
        check (pf->hasLearned() && pb->hasLearned(), "LEARN finishes after 8 s of sound");
        check (front < 30.0f, "dry, bright, sharp drums learn as FRONT (" + f1 (front) + ", " + adp::sitsZone (front) + ")");
        check (back > 65.0f, "same drums low-passed + reverb + soft attack learn as BACK (" + f1 (back) + ", " + adp::sitsZone (back) + ")");
        check (adp::heardWords (hf).contains ("BRIGHT") && adp::heardWords (hf).contains ("DRY") && adp::heardWords (hf).contains ("SHARP"),
               "dry drums read: " + adp::heardWords (hf));
        check (adp::heardWords (hb).contains ("DARK") && adp::heardWords (hb).contains ("ROOM") && adp::heardWords (hb).contains ("SOFT"),
               "treated drums read: " + adp::heardWords (hb));
    }
    // 2. five steps of treatment come out in order (drums and a synth)
    for (int kind = 0; kind < 2; ++kind)
    {
        std::vector<float> d;
        juce::String list;
        for (int k = 0; k < 5; ++k)
        {
            const float amt = (float) k / 4.0f;
            auto p = learnOn (kind == 0 ? treatedDrums (amt, 90 + (unsigned) k) : treatedSynth (amt));
            d.push_back (p->getHeard().depth);
            list << f1 (d.back()) << (k < 4 ? " < " : "");
        }
        bool ordered = true;
        for (int k = 1; k < 5; ++k) ordered = ordered && d[(size_t) k] > d[(size_t) k - 1] + 2.0f;
        check (ordered, juce::String (kind == 0 ? "drums" : "synth") + ", 5 steps dry -> treated learn in order: " + list);
    }
    // 3. LEARN never changes the audio (while listening, and after: the ball moves, the sound doesn't)
    {
        auto src = treatedDrums (0.3f, 95, 12.0);
        auto a = makeProc (60.0f), b = makeProc (60.0f);
        a->startLearn();
        Buf oa = src, ob = src;
        juce::MidiBuffer m;
        float diffWhile = 0, diffAfter = 0;
        bool finishedMidway = false;
        for (int s = 0; s < oa.getNumSamples(); s += BS)
        {
            const int n = juce::jmin (BS, oa.getNumSamples() - s);
            Buf va (oa.getArrayOfWritePointers(), 2, s, n), vb (ob.getArrayOfWritePointers(), 2, s, n);
            a->processBlock (va, m); b->processBlock (vb, m);
            float dmax = 0;
            for (int c = 0; c < 2; ++c) for (int i = 0; i < n; ++i) dmax = juce::jmax (dmax, std::abs (va.getSample (c, i) - vb.getSample (c, i)));
            if (a->hasLearned()) { diffAfter = juce::jmax (diffAfter, dmax); finishedMidway = true; }
            else diffWhile = juce::jmax (diffWhile, dmax);
            if (a->isLearning() == false && ! a->hasLearned()) pump (80);   // let the timer pick up the result
        }
        check (diffWhile == 0.0f, "while LEARNING the output is bit-identical to not learning (max diff " + juce::String (diffWhile, 10) + ")");
        check (finishedMidway && diffAfter < 1.0e-4f, "after LEARN (ball moved from 60 to " + f1 (a->getDepth()) + ") the sound is the same (max diff " + juce::String (diffAfter, 7) + ")");
    }
    // 4. the learned spot is AS IS, bit for bit
    {
        auto p = learnOn (treatedDrums (0.6f, 96));
        auto in = noise (3.0, true, 97), out = in;
        run (*p, out);
        float md = 0;
        for (int c = 0; c < 2; ++c) for (int i = 0; i < in.getNumSamples(); ++i) md = juce::jmax (md, std::abs (in.getSample (c, i) - out.getSample (c, i)));
        {
            int firstBad = -1, bad = 0;
            for (int i = 0; i < in.getNumSamples(); ++i) if (in.getSample (0, i) != out.getSample (0, i)) { if (firstBad < 0) firstBad = i; ++bad; }
            std::printf ("   (eff %.6f depth %.6f spot %.6f first diff at %d, %d samples)\n", p->effectiveDepth(), p->getDepth(), p->getLearnedDepth(), firstBad, bad);
        }
        check (md == 0.0f && std::abs (p->getDepth() - p->getLearnedDepth()) < 0.02f,
               "ball at the learned spot (" + f1 (p->getLearnedDepth()) + "): output = input bit for bit (max diff " + juce::String (md, 10) + ")");
        // moving it back from there really pushes it back; moving to the front really pulls it forward
        auto relAt = [&] (float d)
        {
            auto q = learnOn (treatedDrums (0.6f, 96));
            q->setDepthPan (d, 0.0f, -1);
            auto o = noise (3.0, true, 98); run (*q, o);
            auto mm = mono (o);
            return bandDb (mm, 6000.0, 16000.0);
        };
        auto o0 = noise (3.0, true, 98); auto m0 = mono (o0);
        const double ref = bandDb (m0, 6000.0, 16000.0);
        const double far = relAt (100.0f) - ref, near = relAt (0.0f) - ref;
        check (far < -6.0 && near > 0.5, "from the learned spot: ball at 100 = top " + f1 (far) + " dB (back), ball at 0 = top +" + f1 (near) + " dB (front)");
    }
    // 5. LEARN ALL: one button on the master, every track listens, then they're ranked together
    {
        struct T { const char* name; float amt; float gain; };
        const T ts[] = { { "VOCAL", 0.0f, 1.0f }, { "CHORDS", 0.3f, 1.0f }, { "SYNTH", 0.5f, 1.0f }, { "PAD", 0.8f, 1.0f }, { "BASS TOP", 1.0f, 1.0f } };
        std::vector<std::unique_ptr<APP>> ps;
        std::vector<Buf> srcs;
        for (auto& t : ts) { ps.push_back (makeProc (25.0f)); ps.back()->setTrackName (t.name, true); srcs.push_back (treatedDrums (t.amt, 100 + (unsigned) srcs.size())); }
        auto m = makeProc (25.0f); m->setMaster (true);
        m->learnAll();
        bool allListening = true;
        for (auto& p : ps) allListening = allListening && p->isLearning();
        check (allListening && m->isLearningAll(), "LEARN ALL on the master: all 5 tracks start listening at once");
        juce::MidiBuffer mid;
        for (int s = 0; s < srcs[0].getNumSamples(); s += BS)
        {
            for (size_t k = 0; k < ps.size(); ++k)
            {
                Buf v (srcs[k].getArrayOfWritePointers(), 2, s, juce::jmin (BS, srcs[k].getNumSamples() - s));
                ps[k]->processBlock (v, mid);
            }
            if (s % (BS * 64) == 0) pump (5);
        }
        pump (300);
        bool allLearned = true, atSpot = true, ordered = true;
        juce::String order;
        for (size_t k = 0; k < ps.size(); ++k)
        {
            allLearned = allLearned && ps[k]->hasLearned();
            atSpot = atSpot && std::abs (ps[k]->getDepth() - ps[k]->getLearnedDepth()) < 0.05f;
            if (k > 0) ordered = ordered && ps[k]->getDepth() > ps[k - 1]->getDepth();
            order << ts[k].name << " " << f1 (ps[k]->getDepth()) << (k + 1 < ps.size() ? ", " : "");
        }
        check (allLearned && ! m->isLearningAll(), "every track learned and the master finished the round");
        check (atSpot, "every dot moved to where its track sits (its AS IS spot)");
        check (ordered, "ranked front to back in the order of their treatment: " + order);
    }
    // 6. ranked together: a quieter track sits further back than its own sound alone says
    {
        std::vector<adp::LearnedTrack> t { { 1, "A", 40.0f, -12.0f }, { 2, "B", 40.0f, -20.0f }, { 3, "C", 40.0f, -16.0f } };
        const auto r = adp::rankTogether (t);
        check (r[0] < r[2] && r[2] < r[1] && std::abs (r[2] - 40.0f) < 0.01f, "same sound, different levels: louder " + f1 (r[0]) + " / median " + f1 (r[2]) + " / quieter " + f1 (r[1]));
    }
    // 7. bunching
    {
        const auto w = adp::bunchWarning ({ { "VOCAL", 40.0f }, { "CHORDS", 42.0f }, { "SYNTH", 44.0f }, { "PAD", 46.0f }, { "BASS TOP", 48.0f }, { "KICK", 10.0f } });
        check (w == "5 TRACKS AT THE SAME DEPTH: VOCAL, CHORDS, SYNTH, PAD, BASS TOP", "bunched: \"" + w + "\"");
        const auto ok = adp::bunchWarning ({ { "A", 10.0f }, { "B", 30.0f }, { "C", 50.0f }, { "D", 70.0f } });
        check (ok.isEmpty(), "spread out: no warning");
    }
    // 8. saved with the song; a song from before LEARN loads as not learned (old AS IS)
    {
        auto a = learnOn (treatedDrums (0.5f, 110));
        a->setDepthPan (a->getLearnedDepth() + 10.0f, 0.2f, -1);
        juce::MemoryBlock mb; a->getStateInformation (mb);
        auto b = makeProc (25.0f);
        b->setStateInformation (mb.getData(), (int) mb.getSize());
        check (b->hasLearned() && std::abs (b->getLearnedDepth() - a->getLearnedDepth()) < 0.01f && std::abs (b->getDepth() - a->getDepth()) < 0.02f
               && adp::heardWords (b->getHeard()) == adp::heardWords (a->getHeard()) && std::abs (b->effectiveDepth() - a->effectiveDepth()) < 0.02f,
               "LEARN comes back with the song (spot " + f1 (b->getLearnedDepth()) + ", " + adp::heardWords (b->getHeard()) + ")");
        auto xml = juce::AudioProcessor::getXmlFromBinary (mb.getData(), (int) mb.getSize());
        for (auto key : { "learned", "learnedDepth", "learnedPan", "heardAir", "heardPresence", "heardCrest", "heardRise", "heardGap", "heardWidth", "heardLevel", "heardDepth" })
            xml->removeAttribute (key);
        xml->setAttribute ("mode", "track");
        juce::MemoryBlock old; juce::AudioProcessor::copyXmlToBinary (*xml, old);
        auto c = makeProc (60.0f);
        c->setStateInformation (old.getData(), (int) old.getSize());
        c->setDepthPan (25.0f, 0.0f, -1);
        c->prepareToPlay (SR, BS);
        auto in = noise (2.0, true, 111), out = in; run (*c, out);
        float md = 0;
        for (int ch = 0; ch < 2; ++ch) for (int i = 0; i < in.getNumSamples(); ++i) md = juce::jmax (md, std::abs (in.getSample (ch, i) - out.getSample (ch, i)));
        check (! c->hasLearned() && md < 1.0e-5f, "a 0.1 song loads not learned: depth 25 is the old AS IS (max diff " + juce::String (md, 8) + ")");
    }
    // 9. real stems (if they're on the desktop)
    {
        const auto dir = juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile ("Desktop/My tracks & bounces");
        std::vector<std::pair<juce::String, float>> got;
        std::vector<float> gotTone;
        for (auto name : { "kick.wav", "bass.wav" })
        {
            auto f = dir.getChildFile (name);
            if (! f.existsAsFile()) { std::printf ("   (no %s, skipped)\n", name); continue; }
            juce::AudioFormatManager fm; fm.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
            if (r == nullptr) continue;
            const int len = (int) juce::jmin ((juce::int64) (r->sampleRate * 40.0), r->lengthInSamples);
            Buf one (2, len);
            r->read (&one, 0, len, 0, true, true);
            Buf b (2, (int) (r->sampleRate * 20.0));   // loop the stem to 20 s
            for (int s0 = 0; s0 < b.getNumSamples(); s0 += len)
                for (int c = 0; c < 2; ++c) b.copyFrom (c, s0, one, c, 0, juce::jmin (len, b.getNumSamples() - s0));
            const double oldSR = SR; SR = r->sampleRate;
            auto p = learnOn (b);
            SR = oldSR;
            const auto& h = p->getHeard();
            std::printf ("   %s: depth %.1f (%s)  air %.1f pres %.1f rise %.1f ms (crest %.1f) gap %.1f width %.1f level %.1f -> %s\n", name, h.depth, adp::sitsZone (h.depth).toRawUTF8(),
                         h.airDb, h.presenceDb, h.riseMs, h.crestDb, h.gapDb, h.widthDb, h.levelDb, adp::heardWords (h).toRawUTF8());
            check (p->hasLearned() && h.depth >= 0.0f && h.depth <= 100.0f && std::isfinite (h.airDb) && std::isfinite (h.gapDb), juce::String (name) + " learns (" + f1 (h.depth) + ")");
            got.push_back ({ name, h.farAttack });
            gotTone.push_back (h.airDb);
        }
        if (got.size() == 2)
        {
            check (got[0].second < got[1].second, "kick reads a sharper attack than the bass (soft-attack score " + f2 (got[0].second) + " vs " + f2 (got[1].second) + ")");
            check (gotTone[0] > gotTone[1], "the bass reads darker than the kick (air " + f1 (gotTone[0]) + " vs " + f1 (gotTone[1]) + " dB)");
        }
    }
}

// ── 10. state ────────────────────────────────────────────────────────────────
static void stateTests()
{
    std::printf ("\n== Saved with the song ==\n");
    auto a = makeProc (63.0f, 0.3f, true);
    a->setTrackName ("Lead vocal", true);
    a->setColour (5);
    juce::MemoryBlock mb; a->getStateInformation (mb);
    auto b = makeProc (25);
    b->setStateInformation (mb.getData(), (int) mb.getSize());
    check (std::abs (b->getDepth() - 63.0f) < 0.01f && std::abs (b->getPan() - 0.3f) < 0.001f && b->getKeepLevel(), "depth, pan, KEEP LEVEL come back");
    check (b->getTrackName() == "LEAD VOCAL" && b->getColour() == 5 && ! b->isMaster(), "name and colour come back");
    b->updateTrackProperties ({ juce::String ("Audio 4"), std::nullopt });
    juce::MessageManager::getInstance()->runDispatchLoopUntil (50);
    check (b->getTrackName() == "LEAD VOCAL", "a name you typed isn't replaced by the host's track name");
    auto c = makeProc (25);
    c->updateTrackProperties ({ juce::String ("Synth Pad"), std::nullopt });
    juce::MessageManager::getInstance()->runDispatchLoopUntil (50);
    check (c->getTrackName() == "SYNTH PAD", "a new AutoDepth takes the host's track name");
    c->setMaster (true);
    juce::MemoryBlock mc; c->getStateInformation (mc);
    auto d = makeProc (25);
    d->setStateInformation (mc.getData(), (int) mc.getSize());
    check (d->isMaster(), "MASTER mode comes back");
}

// ── 11. UI snapshots ─────────────────────────────────────────────────────────
static void snapshot (juce::Component& c, const juce::String& name)
{
    auto dir = outDir.getChildFile ("screens"); dir.createDirectory();
    auto img = c.createComponentSnapshot (c.getLocalBounds(), true, 2.0f);
    auto f = dir.getChildFile (name + ".png"); f.deleteFile();
    juce::FileOutputStream fo (f);
    juce::PNGImageFormat().writeImageToStream (img, fo);
    std::printf ("   wrote %s\n", f.getFullPathName().toRawUTF8());
}
static bool noOverlaps (juce::Component& ed)
{
    bool ok = true;
    for (auto* a : ed.getChildren())
        for (auto* b : ed.getChildren())
            if (a < b && a->isVisible() && b->isVisible() && a->getBounds().intersects (b->getBounds())
                && dynamic_cast<juce::TooltipWindow*> (a) == nullptr && dynamic_cast<juce::TooltipWindow*> (b) == nullptr)
            {
                std::printf ("   overlap: %s / %s\n", a->getName().toRawUTF8(), b->getName().toRawUTF8());
                ok = false;
            }
    return ok;
}

static void feed (APP& p, float amp)
{
    Buf b (2, BS * 8);
    for (int i = 0; i < b.getNumSamples(); ++i) { const float s = amp * std::sin ((float) i * 0.07f); b.setSample (0, i, s); b.setSample (1, i, s); }
    run (p, b);
}

static void uiTests()
{
    std::printf ("\n== UI snapshots ==\n");
    struct T { const char* name; float depth, pan; int colour; float amp; };
    const T ts[] = { { "Kick", 14, 0.0f, 0, 0.5f }, { "Bass", 26, 0.0f, 1, 0.4f }, { "Lead vocal", 10, 0.05f, 5, 0.3f },
                     { "Chords", 62, -0.45f, 3, 0.2f }, { "Pad", 88, 0.3f, 6, 0.15f }, { "Hats", 52, 0.55f, 2, 0.1f } };
    std::vector<std::unique_ptr<APP>> ps;
    for (auto& t : ts)
    {
        auto p = makeProc (t.depth, t.pan);
        p->setTrackName (t.name, true); p->setColour (t.colour); feed (*p, t.amp);
        ps.push_back (std::move (p));
    }
    // TRACK view: the vocal, others as ghosts
    {
        std::unique_ptr<juce::AudioProcessorEditor> ed (ps[2]->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        for (int i = 0; i < 40; ++i) e->getRoom().tick();
        check (noOverlaps (*ed), "TRACK view: no controls overlap");
        snapshot (*ed, "1 track view - vocal up front");
        ps[2]->setDepthPan (85.0f, 0.05f, -1); ps[2]->setKeepLevel (true);
        for (int i = 0; i < 40; ++i) e->getRoom().tick();
        snapshot (*ed, "2 track view - vocal far back, KEEP LEVEL");
        ps[2]->setDepthPan (10.0f, 0.05f, -1); ps[2]->setKeepLevel (false);
    }
    // TRACK view: the pad at the back with WIDE
    {
        ps[4]->setWide (true);
        std::unique_ptr<juce::AudioProcessorEditor> ed (ps[4]->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        for (int i = 0; i < 40; ++i) e->getRoom().tick();
        check (noOverlaps (*ed), "TRACK view with WIDE: no controls overlap");
        snapshot (*ed, "5 track view - pad at the back, WIDE");
    }
    // MASTER view
    {
        auto m = makeProc (25); m->setMaster (true);
        std::unique_ptr<juce::AudioProcessorEditor> ed (m->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        e->getRoom().selectedId = ps[3]->getId();
        e->resized();
        for (int i = 0; i < 40; ++i) e->getRoom().tick();
        check (noOverlaps (*ed), "MASTER view: no controls overlap");
        snapshot (*ed, "3 master view - every track in one room");
        // drag Chords forward through the master view
        auto& room = e->getRoom();
        const auto from = room.toScreen (ps[3]->getPan(), ps[3]->getDepth()).roundToInt();
        const auto to = room.toScreen (-0.45f, 30.0f);
        const auto pt = room.getScreenPosition();
        juce::ignoreUnused (pt);
        auto src = juce::Desktop::getInstance().getMainMouseSource();
        juce::MouseEvent down (src, from.toFloat(), {}, juce::MouseInputSource::defaultPressure, 0, 0, 0, 0, &room, &room,
                               juce::Time::getCurrentTime(), from.toFloat(), juce::Time::getCurrentTime(), 1, false);
        room.mouseDown (down);
        juce::MouseEvent drag (src, to.toFloat(), {}, juce::MouseInputSource::defaultPressure, 0, 0, 0, 0, &room, &room,
                               juce::Time::getCurrentTime(), from.toFloat(), juce::Time::getCurrentTime(), 1, false);
        room.mouseDrag (drag);
        room.mouseUp (drag);
        check (std::abs (ps[3]->getDepth() - 30.0f) < 1.0f, "dragging Chords on the master moved Chords' own AutoDepth to depth " + f1 (ps[3]->getDepth()));
        for (int i = 0; i < 40; ++i) e->getRoom().tick();
        snapshot (*ed, "4 master view - chords dragged forward");
    }
    // FREE (no licence): MASTER is part of the upgrade. Clicking it opens the upgrade panel and stays on TRACK.
    {
        ps[2]->upgraded.store (false);
        std::unique_ptr<juce::AudioProcessorEditor> ed (ps[2]->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        for (int i = 0; i < 10; ++i) e->timerCallback();
        snapshot (*ed, "13 free - track view, MASTER padlocked");
        juce::Button* mk = nullptr;
        for (auto* c : ed->getChildren()) if (c->getName() == "MASTER") mk = dynamic_cast<juce::Button*> (c);
        if (mk != nullptr) mk->triggerClick();
        pump (50);
        check (! ps[2]->isMaster(), "free: MASTER click doesn't switch to MASTER");
        bool panel = false;
        for (auto* c : ed->getChildren()) if (dynamic_cast<hzui::ProPanel*> (c) != nullptr && c->isVisible()) panel = true;
        check (panel, "free: MASTER click opens the upgrade panel");
        snapshot (*ed, "14 free - MASTER opens the upgrade panel");
        ps[2]->upgraded.store (true);
    }
    ps.clear();   // the room is empty again for the LEARN screens
    // LEARN: listening, then learned
    {
        auto p = makeProc (25.0f);
        p->setTrackName ("Chords", true); p->setColour (3);
        std::unique_ptr<juce::AudioProcessorEditor> ed (p->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        p->startLearn();
        auto part = treatedSynth (0.45f, 3.3);
        run (*p, part);
        pump (100);   // the processor's own timer publishes the progress
        for (int i = 0; i < 40; ++i) { e->timerCallback(); }
        check (noOverlaps (*ed), "LEARNING: no controls overlap");
        snapshot (*ed, "6 track view - LEARNING");
        auto rest = treatedSynth (0.45f, 8.0);
        run (*p, rest);
        pump();
        for (int i = 0; i < 40; ++i) e->timerCallback();
        snapshot (*ed, "7 track view - learned, ball on the spot (AS IS)");
        p->setDepthPan (juce::jmin (100.0f, p->getLearnedDepth() + 28.0f), 0.25f, -1);
        p->setWide (true);
        for (int i = 0; i < 40; ++i) e->timerCallback();
        check (noOverlaps (*ed), "learned: no controls overlap");
        snapshot (*ed, "8 track view - learned, pushed back with WIDE (YOU ARE HERE ghost)");
    }
    // MASTER: LEARN ALL, bunched tracks, BEFORE / NOW
    {
        struct T2 { const char* name; float amt; int colour; float pan; };
        const T2 t2[] = { { "Vocal", 0.42f, 5, 0.0f }, { "Chords", 0.45f, 3, -0.4f }, { "Synth", 0.48f, 4, 0.35f }, { "Pad", 0.46f, 6, 0.6f },
                          { "Bass top", 0.44f, 1, -0.15f }, { "Kick", 0.0f, 0, 0.0f } };
        std::vector<std::unique_ptr<APP>> qs;
        std::vector<Buf> srcs;
        for (auto& t : t2)
        {
            qs.push_back (makeProc (25.0f, t.pan));
            qs.back()->setTrackName (t.name, true); qs.back()->setColour (t.colour);
            srcs.push_back (treatedDrums (t.amt, 300 + (unsigned) srcs.size(), 10.0));
        }
        auto m = makeProc (25.0f); m->setMaster (true);
        std::unique_ptr<juce::AudioProcessorEditor> ed (m->createEditor());
        auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
        m->learnAll();
        juce::MidiBuffer mid;
        const int half = (int) (4.0 * SR);
        for (int s0 = 0; s0 < half; s0 += BS)
            for (size_t k = 0; k < qs.size(); ++k)
            {
                Buf v (srcs[k].getArrayOfWritePointers(), 2, s0, BS);
                qs[k]->processBlock (v, mid);
            }
        pump (50);
        for (int i = 0; i < 40; ++i) e->timerCallback();
        check (noOverlaps (*ed), "MASTER LEARN ALL: no controls overlap");
        check (e->getRoom().bunching.isEmpty(), "no bunching warning while still listening");
        snapshot (*ed, "9 master view - LEARN ALL listening");
        for (int s0 = half; s0 + BS <= srcs[0].getNumSamples(); s0 += BS)
            for (size_t k = 0; k < qs.size(); ++k)
            {
                Buf v (srcs[k].getArrayOfWritePointers(), 2, s0, BS);
                qs[k]->processBlock (v, mid);
            }
        pump (300);
        for (int i = 0; i < 40; ++i) e->timerCallback();
        check (e->getRoom().bunching.contains ("TRACKS AT THE SAME DEPTH"), "MASTER after LEARN ALL warns: \"" + e->getRoom().bunching + "\"");
        snapshot (*ed, "10 master view - learned, 5 tracks bunched");
        // spread them out, then compare BEFORE / NOW
        const float spread[] = { 8.0f, 45.0f, 62.0f, 88.0f, 30.0f };
        for (int k = 0; k < 5; ++k) qs[(size_t) k]->setDepthPan (spread[k], qs[(size_t) k]->getPan(), -1);
        for (int i = 0; i < 40; ++i) e->timerCallback();
        check (e->getRoom().bunching.isEmpty(), "spread out: the warning goes away");
        snapshot (*ed, "11 master view - NOW (spread out)");
        e->getRoom().showBefore = true;
        for (int i = 0; i < 40; ++i) e->timerCallback();
        snapshot (*ed, "12 master view - BEFORE (where they sat)");
    }
}

// ── 12. demo ─────────────────────────────────────────────────────────────────
static void demo()
{
    std::printf ("\n== Demo render ==\n");
    const double secs = 12.0, bpm = 122.0;
    const int n = (int) (secs * SR);
    const double beat = 60.0 / bpm;
    Buf bass (2, n), pad (2, n), lead (2, n), hats (2, n);
    for (auto* b : { &bass, &pad, &lead, &hats }) b->clear();
    std::mt19937 rng (4); std::uniform_real_distribution<float> ud (-1.0f, 1.0f);
    auto midiHz = [] (double m) { return 440.0 * std::pow (2.0, (m - 69.0) / 12.0); };
    const int roots[] = { 45, 41, 48, 43 };            // A F C G
    const int chord[4][3] = { { 57, 60, 64 }, { 53, 57, 60 }, { 55, 60, 64 }, { 55, 59, 62 } };
    const int mel[] = { 76, 74, 72, 74, 76, 76, 79, 76, 74, 72, 71, 72, 74, 72, 71, 69 };
    double ph[8] {}; float lp = 0, lpb = 0, f1s = 0, f2s = 0, bp1[2] {}, bp2[2] {};
    for (int i = 0; i < n; ++i)
    {
        const double t = i / SR, bar = t / (4 * beat);
        const int ci = ((int) bar) % 4;
        const double inBeat = std::fmod (t, beat) / beat;
        // bass: offbeat saw, low-passed
        {
            const double f = midiHz (roots[ci]);
            ph[0] += f / SR; ph[0] -= std::floor (ph[0]);
            const float env = inBeat > 0.5 ? (float) std::exp (-(inBeat - 0.5) * 6.0) : 0.0f;
            float s = (float) (2.0 * ph[0] - 1.0) * env;
            lpb += 0.04f * (s - lpb);
            bass.setSample (0, i, 0.5f * lpb); bass.setSample (1, i, 0.5f * lpb);
        }
        // pad: three detuned saws, slow swell, stereo
        {
            float l = 0, r = 0;
            for (int v = 0; v < 3; ++v)
            {
                const double f = midiHz (chord[ci][v]);
                ph[1 + v] += f * 1.003 / SR; ph[1 + v] -= std::floor (ph[1 + v]);
                ph[4 + v % 2] += f * 0.997 / SR; ph[4 + v % 2] -= std::floor (ph[4 + v % 2]);
                l += (float) (2.0 * ph[1 + v] - 1.0); r += (float) (2.0 * ph[4 + v % 2] - 1.0);
            }
            lp += 0.08f * (0.5f * (l + r) - lp);
            const float sw = (float) juce::jmin (1.0, std::fmod (bar, 1.0) * 3.0);
            pad.setSample (0, i, 0.09f * sw * (0.7f * l * 0.33f + 0.3f * lp));
            pad.setSample (1, i, 0.09f * sw * (0.7f * r * 0.33f + 0.3f * lp));
        }
        // lead: a sung-ish line (saw through two formant band-passes, vibrato), half-beat notes
        {
            const int step = (int) (t / (beat * 0.5)) % 16;
            const double f = midiHz (mel[step]) * (1.0 + 0.006 * std::sin (t * 2 * juce::MathConstants<double>::pi * 5.5));
            ph[6] += f / SR; ph[6] -= std::floor (ph[6]);
            const double inNote = std::fmod (t, beat * 0.5) / (beat * 0.5);
            const float env = (float) (juce::jmin (1.0, inNote * 20.0) * (inNote < 0.85 ? 1.0 : (1.0 - inNote) / 0.15));
            const float x = (float) (2.0 * ph[6] - 1.0) * env;
            auto bp = [] (float in, float* z, double fc, double q)
            {
                const double w = juce::MathConstants<double>::twoPi * fc / 48000.0, al = std::sin (w) / (2 * q);
                const double b0 = al, a0 = 1 + al, a1 = -2 * std::cos (w), a2 = 1 - al;
                const float y = (float) (b0 / a0) * in + z[0];
                z[0] = (float) (-a1 / a0) * y + z[1];
                z[1] = (float) (-b0 / a0) * in - (float) (a2 / a0) * y;
                return y;
            };
            const float y = bp (x, bp1, 700.0, 4.0) + 0.7f * bp (x, bp2, 1900.0, 5.0);
            f1s = y; f2s = 0;
            lead.setSample (0, i, 0.35f * f1s); lead.setSample (1, i, 0.35f * f1s);
        }
        // hats: 16th noise ticks
        {
            const double in16 = std::fmod (t, beat / 4) / (beat / 4);
            const float env = (float) std::exp (-in16 * 40.0) * ((((int) (t / (beat / 4))) % 2) ? 1.0f : 0.55f);
            const float nz = ud (rng);
            hats.setSample (0, i, 0.08f * env * nz); hats.setSample (1, i, 0.08f * env * ud (rng));
        }
    }
    juce::ignoreUnused (f2s);
    auto sum = [n] (std::initializer_list<const Buf*> bs)
    {
        Buf out (2, n); out.clear();
        for (auto* b : bs) for (int c = 0; c < 2; ++c) out.addFrom (c, 0, *b, c, 0, n);
        return out;
    };
    auto dry = sum ({ &bass, &pad, &lead, &hats });
    auto place = [] (Buf b, float depth, float pan) { auto p = makeProc (depth, pan, true); run (*p, b); return b; };
    auto pl = place (lead, 6.0f, 0.0f), pb = place (bass, 25.0f, 0.0f), pp = place (pad, 86.0f, 0.0f), ph2 = place (hats, 55.0f, 0.4f);
    auto wet = sum ({ &pb, &pp, &pl, &ph2 });
    // same loudness for a fair A/B, then peaks to -1 dBFS shared
    const double rd = rms (dry.getReadPointer (0), n), rw = rms (wet.getReadPointer (0), n);
    wet.applyGain ((float) (rd / rw));
    const float pk = juce::jmax (dry.getMagnitude (0, n), wet.getMagnitude (0, n));
    dry.applyGain (0.89f / pk); wet.applyGain (0.89f / pk);
    auto dir = outDir.getChildFile ("demo"); dir.createDirectory();
    writeWav (dir.getChildFile ("1 - all AS IS (everything in one place).wav"), dry);
    writeWav (dir.getChildFile ("2 - placed (vocal up front, bass as is, hats middle, pad far back).wav"), wet);
    std::printf ("   wrote the A/B to %s\n", dir.getFullPathName().toRawUTF8());
}


// ── 13. reel: real stems through AutoDepth, master-room frames in sync (for the launch video) ──────────
// AUTODEPTH_REEL=<config.json>: {"start":s,"length":s,"fps":30,"frameScale":1,
//   "tracks":[{"file":..,"name":..,"colour":0-7,"gain":1,"depth":d,"pan":-1..1,"wide":false,"keep":false}],
//   "keys":[[t,mix],...]}   mix 0 = every track AS IS (depth 25, pan 0), 1 = placed. Linear between keys.
// Writes reel/mix.wav (the processed mix, same timeline as the frames), reel/dry.wav (all AS IS) and reel/frames/f00000.png.
static void reel()
{
    const auto cfgPath = juce::SystemStats::getEnvironmentVariable ("AUTODEPTH_REEL", {});
    if (cfgPath.isEmpty()) { std::printf ("\n== reel: set AUTODEPTH_REEL ==\n"); return; }
    auto cfg = juce::JSON::parse (juce::File (cfgPath));
    const double start = cfg["start"], length = cfg["length"];
    const int fps = (int) cfg.getProperty ("fps", 30);
    const float frameScale = (float) (double) cfg.getProperty ("frameScale", 1.0);
    auto* tracks = cfg["tracks"].getArray();
    auto* keys = cfg["keys"].getArray();
    std::printf ("\n== reel: %d tracks, %.2f s ==\n", tracks->size(), length);
    juce::AudioFormatManager fm; fm.registerBasicFormats();
    const int n = (int) std::round (length * SR);
    struct Tr { std::unique_ptr<APP> p; Buf in, out; float depth, pan; };
    std::vector<Tr> ts;
    for (auto& t : *tracks)
    {
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (juce::File (t["file"].toString())));
        if (r == nullptr) { std::printf ("   can't read %s\n", t["file"].toString().toRawUTF8()); ++failures; return; }
        Tr tr;
        tr.in.setSize (2, n); tr.in.clear();
        r->read (&tr.in, 0, n, (juce::int64) std::round (start * r->sampleRate), true, true);
        tr.in.applyGain ((float) (double) t.getProperty ("gain", 1.0));
        tr.out.makeCopyOf (tr.in);
        tr.depth = (float) (double) t["depth"]; tr.pan = (float) (double) t.getProperty ("pan", 0.0);
        tr.p = makeProc (adp::asIsDepth, 0.0f, (bool) t.getProperty ("keep", false));
        tr.p->setTrackName (t["name"].toString(), true);
        tr.p->setColour ((int) t.getProperty ("colour", 0));
        tr.p->setWide ((bool) t.getProperty ("wide", false));
        ts.push_back (std::move (tr));
    }
    auto mixAt = [keys] (double t)
    {
        if (keys == nullptr || keys->isEmpty()) return 1.0;
        double pt = (*keys)[0][0], pm = (*keys)[0][1];
        if (t <= pt) return pm;
        for (auto& k : *keys)
        {
            const double kt = k[0], km = k[1];
            if (t <= kt) { const double a = (t - pt) / juce::jmax (1.0e-9, kt - pt); const double e = a * a * (3 - 2 * a); return pm + (km - pm) * e; }
            pt = kt; pm = km;
        }
        return pm;
    };
    auto m = makeProc (adp::asIsDepth); m->setMaster (true);
    std::unique_ptr<juce::AudioProcessorEditor> ed (m->createEditor());
    auto* e = dynamic_cast<AutoDepthAudioProcessorEditor*> (ed.get());
    e->getRoom().selectedId = ts.front().p->getId();
    e->resized();
    auto dir = outDir.getChildFile ("reel"); dir.createDirectory();
    auto fdir = dir.getChildFile ("frames"); fdir.deleteRecursively(); fdir.createDirectory();
    const bool frames = (bool) cfg.getProperty ("frames", true);
    juce::MidiBuffer mid;
    const int perFrame = (int) std::round (SR / fps);
    int frame = 0;
    for (int s0 = 0; s0 < n; s0 += perFrame, ++frame)
    {
        const double mix = mixAt (s0 / SR);
        for (auto& tr : ts)
            tr.p->setDepthPan ((float) (adp::asIsDepth + (tr.depth - adp::asIsDepth) * mix), (float) (tr.pan * mix), -1);
        const int end = juce::jmin (n, s0 + perFrame);
        for (int b0 = s0; b0 < end; b0 += BS)
        {
            const int len = juce::jmin (BS, end - b0);
            for (auto& tr : ts) { Buf v (tr.out.getArrayOfWritePointers(), 2, b0, len); tr.p->processBlock (v, mid); }
        }
        pump (1);
        e->timerCallback();
        if (frames)
        {
            auto img = ed->createComponentSnapshot (ed->getLocalBounds(), true, frameScale);
            auto f = fdir.getChildFile (juce::String::formatted ("f%05d.png", frame));
            juce::FileOutputStream fo (f);
            juce::PNGImageFormat().writeImageToStream (img, fo);
        }
    }
    Buf dry (2, n), wet (2, n); dry.clear(); wet.clear();
    for (auto& tr : ts) for (int c = 0; c < 2; ++c) { dry.addFrom (c, 0, tr.in, c, 0, n); wet.addFrom (c, 0, tr.out, c, 0, n); }
    writeWav (dir.getChildFile ("dry.wav"), dry);
    writeWav (dir.getChildFile ("mix.wav"), wet);
    for (size_t k = 0; k < ts.size(); ++k)
        writeWav (dir.getChildFile ("track " + juce::String ((int) k) + ".wav"), ts[k].out);
    std::printf ("   wrote %d frames + mix.wav/dry.wav to %s\n", frame, dir.getFullPathName().toRawUTF8());
}

// ── 14. far positions (1.0.1): before (1.0.0 engine) / after, per depth line ────────────────────────
//   AutoDepthTest <outdir> far    measures + writes far/<sound>/<depth> before|after.wav
// Per position: direct-to-reverb (impulse), early / late room, room low-mids, RT60 (Schroeder T20),
// LUFS (BS.1770 integrated) per sound, air (8-16 kHz vs 250-1k) change from the dry sound.
static double lufs (const Buf& b)
{
    // K-weighting at 48 kHz (BS.1770-4 coefficients)
    const double s1b[3] = { 1.53512485958697, -2.69169618940638, 1.19839281085285 }, s1a[2] = { -1.69065929318241, 0.73248077421585 };
    const double s2b[3] = { 1.0, -2.0, 1.0 }, s2a[2] = { -1.99004745483398, 0.99007225036621 };
    const int n = b.getNumSamples();
    std::vector<double> pw ((size_t) n, 0.0);
    for (int c = 0; c < b.getNumChannels(); ++c)
    {
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0, u1 = 0, u2 = 0, v1 = 0, v2 = 0;
        for (int i = 0; i < n; ++i)
        {
            const double x = b.getSample (c, i);
            const double y = s1b[0] * x + s1b[1] * x1 + s1b[2] * x2 - s1a[0] * y1 - s1a[1] * y2;
            x2 = x1; x1 = x; y2 = y1; y1 = y;
            const double v = s2b[0] * y + s2b[1] * u1 + s2b[2] * u2 - s2a[0] * v1 - s2a[1] * v2;
            u2 = u1; u1 = y; v2 = v1; v1 = v;
            pw[(size_t) i] += v * v;
        }
    }
    const int blk = (int) (0.4 * SR), hop = blk / 4;
    std::vector<double> z;
    for (int s = 0; s + blk <= n; s += hop)
    {
        double e = 0; for (int i = s; i < s + blk; ++i) e += pw[(size_t) i];
        z.push_back (e / blk);
    }
    auto L = [] (double e) { return -0.691 + 10.0 * std::log10 (e + 1e-20); };
    double sum = 0; int cnt = 0;
    for (auto e : z) if (L (e) > -70.0) { sum += e; ++cnt; }
    if (cnt == 0) return -100.0;
    const double rel = L (sum / cnt) - 10.0;
    sum = 0; cnt = 0;
    for (auto e : z) if (L (e) > -70.0 && L (e) > rel) { sum += e; ++cnt; }
    return cnt == 0 ? -100.0 : L (sum / cnt);
}

static Buf farDrums (double secs)
{
    const int n = (int) (secs * SR); Buf b (2, n); b.clear();
    std::mt19937 rng (11); std::normal_distribution<float> nd (0.0f, 1.0f);
    const double beat = 60.0 / 124.0;
    double kph = 0; Biquad sbp, hhp[2];
    sbp.peak (SR, 1800.0, 0.7, 6.0); hhp[0].highPass (SR, 7000.0); hhp[1].highPass (SR, 7000.0);
    for (int i = 0; i < n; ++i)
    {
        const double t = i / SR, tb = std::fmod (t, beat), t8 = std::fmod (t, beat * 0.5);
        const int beatNo = (int) (t / beat);
        // kick every beat
        const double kf = 48.0 + 110.0 * std::exp (-tb / 0.03);
        kph += kf / SR; kph -= std::floor (kph);
        float k = (float) (std::sin (kph * juce::MathConstants<double>::twoPi) * std::exp (-tb / 0.22)) * 0.55f;
        k += (float) (tb < 0.002 ? 0.3 * nd (rng) : 0.0);
        // snare / clap on 2 and 4
        float sn = 0;
        if (beatNo % 2 == 1)
        {
            const float body = (float) (std::sin (tb * 190.0 * juce::MathConstants<double>::twoPi) * std::exp (-tb / 0.05)) * 0.25f;
            sn = body + sbp.process (nd (rng) * (float) std::exp (-tb / 0.07) * 0.22f, 0);
        }
        // offbeat open-ish hat + 16th closed ticks
        const float off = (beatNo >= 0 && t8 > 0 && (int) (t / (beat * 0.5)) % 2 == 1) ? (float) std::exp (-t8 / 0.06) : 0.0f;
        const double t16 = std::fmod (t, beat * 0.25);
        const float tick = (float) std::exp (-t16 / 0.012) * 0.45f;
        const float hl = hhp[1].process (hhp[0].process (nd (rng) * (0.22f * off + 0.12f * tick), 0), 0);
        const float hr = hhp[1].process (hhp[0].process (nd (rng) * (0.22f * off + 0.12f * tick), 1), 1);
        b.setSample (0, i, k + sn + 0.9f * hl + 0.1f * hr);
        b.setSample (1, i, k + sn + 0.1f * hl + 0.9f * hr);
    }
    return b;
}
static Buf farVocal (double secs)
{
    // a sung-ish line: saw + breath through three formants, vibrato, phrases with gaps (mono)
    const int n = (int) (secs * SR); Buf b (2, n);
    std::mt19937 rng (5); std::normal_distribution<float> nd (0.0f, 1.0f);
    const int mel[] = { 69, 72, 74, 72, 76, 74, 72, 69, -1, -1, 67, 69, 72, 74, 72, -1 };
    const double step = 60.0 / 124.0;
    Biquad f1, f2, f3, f1b, f2b; double ph = 0; float lastHz = 440;
    for (int i = 0; i < n; ++i)
    {
        const double t = i / SR; const int s = (int) (t / step) % 16; const double in = std::fmod (t, step) / step;
        const int m = mel[s];
        if (i % 32 == 0)
        {
            const int vowel = s % 3;   // a / e / o
            const double F1[3] = { 750, 500, 450 }, F2[3] = { 1200, 1800, 850 };
            f1.peak (SR, F1[vowel], 4.0, 18.0); f1b.peak (SR, F1[vowel], 4.0, 6.0);
            f2.peak (SR, F2[vowel], 5.0, 14.0); f2b.peak (SR, 2900.0, 4.0, 10.0);
            f3.lowPass (SR, 5500.0);
        }
        float x = 0;
        if (m > 0)
        {
            const double hz = 440.0 * std::pow (2.0, (m - 69) / 12.0) * (1.0 + 0.007 * std::sin (t * juce::MathConstants<double>::twoPi * 5.3));
            lastHz = (float) hz;
            ph += hz / SR; ph -= std::floor (ph);
            const float env = (float) (juce::jmin (1.0, in * 12.0) * (in < 0.9 ? 1.0 : (1.0 - in) / 0.1));
            x = env * ((float) (2.0 * ph - 1.0) * 0.6f + 0.05f * nd (rng));
        }
        juce::ignoreUnused (lastHz);
        float y = f3.process (f2b.process (f2.process (f1b.process (f1.process (x, 0), 0), 0), 0), 0) * 0.05f;
        b.setSample (0, i, y); b.setSample (1, i, y);
    }
    return b;
}
static Buf farStab (double secs)
{
    // house stab: short detuned saw chords, low-passed, on the offbeats, slightly wide
    const int n = (int) (secs * SR); Buf b (2, n);
    const double beat = 60.0 / 124.0;
    const int chords[2][4] = { { 57, 60, 64, 67 }, { 53, 57, 60, 64 } };
    double ph[8] {}; Biquad lp[2];
    for (int i = 0; i < n; ++i)
    {
        const double t = i / SR, tb = std::fmod (t + beat * 0.5, beat);
        const int ci = ((int) (t / (4 * beat))) % 2;
        if (i % 32 == 0) { const double fc = 900.0 + 5000.0 * std::exp (-tb / 0.06); lp[0].lowPass (SR, fc, 1.2); lp[1].lowPass (SR, fc, 1.2); }
        const float env = (float) (tb < 0.18 ? juce::jmin (1.0, tb / 0.002) : std::exp (-(tb - 0.18) / 0.015));
        float l = 0, r = 0;
        for (int v = 0; v < 4; ++v)
        {
            const double hz = 440.0 * std::pow (2.0, (chords[ci][v] - 69) / 12.0);
            ph[v] += hz * 1.004 / SR; ph[v] -= std::floor (ph[v]);
            ph[4 + v] += hz * 0.996 / SR; ph[4 + v] -= std::floor (ph[4 + v]);
            l += (float) (2.0 * ph[v] - 1.0); r += (float) (2.0 * ph[4 + v] - 1.0);
        }
        b.setSample (0, i, lp[0].process (0.06f * env * l, 0));
        b.setSample (1, i, lp[1].process (0.06f * env * r, 1));
    }
    return b;
}

template <typename E>
static Buf renderFar (const Buf& in, float depth, bool keep, bool directOnly = false)
{
    E e; e.setTarget (depth, 0.0f, keep, false); e.prepare (SR, BS);
    e.testDirectOnly = directOnly;
    Buf out = in;
    for (int s = 0; s < out.getNumSamples(); s += BS)
        e.process (out.getWritePointer (0, s), out.getWritePointer (1, s), juce::jmin (BS, out.getNumSamples() - s));
    return out;
}
struct FarIR { double drr = 0, early = 0, late = 0, lowMid = 0, rt60 = 0, colour = 0; };
template <typename E>
static FarIR farImpulse (float depth, bool keep)
{
    const int at = (int) (0.5 * SR);
    Buf b (2, at + (int) (2.5 * SR)); b.clear();
    b.setSample (0, at, 0.5f); b.setSample (1, at, 0.5f);
    auto o = renderWide<E> (b, { depth }, false, keep);
    const auto m = mono (o);
    const int d1 = at + (int) (0.0015 * SR), e1 = at + (int) (0.05 * SR), end = (int) m.size();
    double direct = 0, early = 0, late = 0;
    for (int i = at; i < d1; ++i) direct += (double) m[(size_t) i] * m[(size_t) i];
    for (int i = d1; i < e1; ++i) early += (double) m[(size_t) i] * m[(size_t) i];
    for (int i = e1; i < end; ++i) late += (double) m[(size_t) i] * m[(size_t) i];
    FarIR r;
    r.drr = db (direct / (early + late + 1e-30));
    r.early = db (early / direct); r.late = db (late / direct);
    // room in the low mids (150-500 Hz) vs the direct sound in the same band
    std::vector<float> dir ((size_t) end, 0.0f), room ((size_t) end, 0.0f);
    for (int i = at; i < d1; ++i) dir[(size_t) i] = m[(size_t) i];
    for (int i = d1; i < end; ++i) room[(size_t) i] = m[(size_t) i];
    const double dl = bandEnergy (dir.data(), end, 150, 500, 0.0), rl = bandEnergy (room.data(), end, 150, 500, 0.0);
    r.lowMid = db (rl / (dl + 1e-30));
    // RT60 from the Schroeder curve of the room part (T20: -5 to -25 dB, x3)
    std::vector<double> sch ((size_t) end + 1, 0.0);
    for (int i = end - 1; i >= d1; --i) sch[(size_t) i] = sch[(size_t) i + 1] + (double) m[(size_t) i] * m[(size_t) i];
    const double tot = sch[(size_t) d1];
    int i5 = -1, i25 = -1;
    for (int i = d1; i < end && tot > 0; ++i)
    {
        const double lv = db (sch[(size_t) i] / tot);
        if (i5 < 0 && lv <= -5.0) i5 = i;
        if (i25 < 0 && lv <= -25.0) { i25 = i; break; }
    }
    r.rt60 = (i5 > 0 && i25 > 0) ? 3.0 * (i25 - i5) / SR : 0.0;
    // colour: the biggest boost the direct + reflections (first 80 ms) put on the direct sound alone, 200 Hz-5 kHz
    // (1/6-octave smoothed). A big number = the reflections comb into a note (boxy / phasey).
    {
        auto od = renderFar<E> (b, depth, keep, true);
        const auto md = mono (od);
        constexpr int order = 14, N = 1 << order;
        juce::dsp::FFT fft (order);
        std::vector<float> A ((size_t) N * 2, 0.0f), B ((size_t) N * 2, 0.0f);
        const int len = (int) (0.08 * SR);
        for (int i = 0; i < len; ++i) { A[(size_t) i] = m[(size_t) (at + i)]; B[(size_t) i] = md[(size_t) (at + i)]; }
        fft.performFrequencyOnlyForwardTransform (A.data()); fft.performFrequencyOnlyForwardTransform (B.data());
        double worst = -99;
        for (double fc = 200; fc <= 5000; fc *= std::pow (2.0, 1.0 / 24.0))
        {
            const int k0 = (int) (fc * std::pow (2.0, -1.0 / 12.0) * N / SR), k1 = (int) (fc * std::pow (2.0, 1.0 / 12.0) * N / SR);
            double ea = 0, eb = 0;
            for (int k = k0; k <= k1; ++k) { ea += (double) A[(size_t) k] * A[(size_t) k]; eb += (double) B[(size_t) k] * B[(size_t) k]; }
            worst = juce::jmax (worst, db (ea / (eb + 1e-30)));
        }
        r.colour = worst;
    }
    return r;
}

static void farTests()
{
    std::printf ("\n== Far positions: 1.0.0 (before) vs 1.0.1 (after) ==\n");
    const float depths[] = { 0.0f, 25.0f, 37.5f, 50.0f, 62.5f, 75.0f, 87.5f, 100.0f };
    const double secs = 8.0;
    struct Snd { const char* name; Buf dry; };
    std::vector<Snd> sounds;
    sounds.push_back ({ "drums", farDrums (secs) });
    sounds.push_back ({ "vocal", farVocal (secs) });
    sounds.push_back ({ "stab",  farStab (secs) });
    auto dir = outDir.getChildFile ("far"); dir.createDirectory();
    for (auto& s : sounds) { auto sd = dir.getChildFile (s.name); sd.createDirectory(); writeWav (sd.getChildFile ("00 dry (no plugin).wav"), s.dry); }

    auto air = [] (const Buf& b) { const auto m = mono (b); return db (bandEnergy (m.data(), (int) m.size(), 8000, 16000) / bandEnergy (m.data(), (int) m.size(), 250, 1000)); };
    std::vector<double> dryAir, dryL;
    for (auto& s : sounds) { dryAir.push_back (air (s.dry)); dryL.push_back (lufs (s.dry)); }
    std::printf ("   dry LUFS: drums %.1f  vocal %.1f  stab %.1f\n", dryL[0], dryL[1], dryL[2]);

    std::printf ("\n   impulse, BEFORE | AFTER. D/R = direct vs all room; early = reflections (<50 ms) and late = tail, vs direct;\n");
    std::printf ("   lowmid = room vs direct 150-500 Hz; RT60 (s); colour = biggest boost the reflections put on the sound 200 Hz-5 kHz\n");
    std::printf ("   depth |  D/R  early   late lowmid  RT60 colour |  D/R  early   late lowmid  RT60 colour\n");
    std::vector<FarIR> irB, irA;
    for (float d : depths)
    {
        irB.push_back (farImpulse<adp100::Engine> (d, false)); irA.push_back (farImpulse<adp::Engine> (d, false));
        const auto& a = irB.back(); const auto& b = irA.back();
        auto cl = [] (double v) { return juce::jlimit (-99.0, 99.0, v); };
        std::printf ("   %5.1f | %5.1f %6.1f %6.1f %6.1f %5.2f %+6.1f | %5.1f %6.1f %6.1f %6.1f %5.2f %+6.1f\n", d,
                     cl (a.drr), cl (a.early), cl (a.late), cl (a.lowMid), a.rt60, cl (a.colour), cl (b.drr), cl (b.early), cl (b.late), cl (b.lowMid), b.rt60, cl (b.colour));
    }

    std::printf ("\n   per sound (KEEP LEVEL off; KEEP LEVEL on in brackets):  BEFORE | AFTER\n");
    std::printf ("   LUFS = change from dry. D/R = direct vs everything added (loudness-weighted). mud = room vs direct, 150-500 Hz. air = 8-16k change from dry.\n");
    bool frontSame = true;
    std::vector<std::vector<double>> lufsA (sounds.size()), lufsAK (sounds.size()), drA (sounds.size());
    for (size_t si = 0; si < sounds.size(); ++si)
    {
        std::printf ("   %s\n", sounds[si].name);
        auto sd = dir.getChildFile (sounds[si].name);
        for (float d : depths)
        {
            const auto& x = sounds[si].dry;
            auto ob = renderFar<adp100::Engine> (x, d, false), oa = renderFar<adp::Engine> (x, d, false);
            auto obk = renderFar<adp100::Engine> (x, d, true), oak = renderFar<adp::Engine> (x, d, true);
            auto db0 = renderFar<adp100::Engine> (x, d, false, true), da0 = renderFar<adp::Engine> (x, d, false, true);
            auto wetOf = [] (const Buf& o, const Buf& dOnly) { Buf w = o; for (int c = 0; c < 2; ++c) w.addFrom (c, 0, dOnly, c, 0, w.getNumSamples(), -1.0f); return w; };
            auto wb = wetOf (ob, db0), wa = wetOf (oa, da0);
            auto drOf = [] (const Buf& dOnly, const Buf& w) { const double lw = lufs (w); return lw < -90.0 ? 99.0 : lufs (dOnly) - lw; };
            auto mudOf = [] (const Buf& dOnly, const Buf& w) { const auto a = mono (dOnly), b2 = mono (w); return db (bandEnergy (b2.data(), (int) b2.size(), 150, 500) / bandEnergy (a.data(), (int) a.size(), 150, 500)); };
            const double lb = lufs (ob) - dryL[si], la = lufs (oa) - dryL[si], lbk = lufs (obk) - dryL[si], lak = lufs (oak) - dryL[si];
            const double drb = drOf (db0, wb), dra = drOf (da0, wa);
            lufsA[si].push_back (la); lufsAK[si].push_back (lak); drA[si].push_back (dra);
            std::printf ("     %5.1f  LUFS %+5.1f (%+5.1f) | %+5.1f (%+5.1f)   D/R %5.1f | %5.1f   mud %6.1f | %6.1f   air %+6.1f | %+6.1f\n", d, lb, lbk, la, lak,
                         juce::jmin (99.0, drb), juce::jmin (99.0, dra), d > 25.0f ? mudOf (db0, wb) : -99.0, d > 25.0f ? mudOf (da0, wa) : -99.0, air (ob) - dryAir[si], air (oa) - dryAir[si]);
            if (d <= 25.0f)
            {
                float md = 0;
                for (int c = 0; c < 2; ++c) for (int i = 0; i < ob.getNumSamples(); ++i) md = juce::jmax (md, std::abs (ob.getSample (c, i) - oa.getSample (c, i)));
                frontSame &= md < 1.0e-6f;
            }
            const juce::String dn = d == std::floor (d) ? juce::String ((int) d) : juce::String (d, 1);
            writeWav (sd.getChildFile ("depth " + dn.paddedLeft ('0', 3) + " - 1.0.0 before.wav"), ob);
            writeWav (sd.getChildFile ("depth " + dn.paddedLeft ('0', 3) + " - 1.0.1 after.wav"), oa);
        }
    }
    check (frontSame, "front half (depth 0-25) is bit-identical to 1.0.0");
    bool drrFalls = true; for (size_t i = 2; i < irA.size(); ++i) drrFalls &= irA[i].drr < irA[i - 1].drr;
    check (drrFalls, "1.0.1: direct-to-reverb still falls every step behind AS IS");
    check (irA.back().drr > -3.0, "1.0.1: far back keeps the direct sound near dominant (D/R " + f1 (irA.back().drr) + " dB > -3)");
    check (irA[3].drr > 3.0, "1.0.1: depth 50 is clearly direct (D/R " + f1 (irA[3].drr) + " dB > +3)");
    check (irA.back().lowMid < irB.back().lowMid - 3.0, "1.0.1: far back has less room in the low mids on a click (" + f1 (irA.back().lowMid) + " vs " + f1 (irB.back().lowMid) + " dB)");
    check (irA.back().rt60 < 0.6 * irB.back().rt60, "1.0.1: far back room is much shorter (RT60 " + f2 (irA.back().rt60) + " vs " + f2 (irB.back().rt60) + " s)");
    bool lfall = true; for (auto& v : lufsA) for (size_t i = 2; i < v.size(); ++i) lfall &= v[i] < v[i - 1] + 0.05;
    check (lfall, "1.0.1: every sound gets quieter every step back (KEEP LEVEL off)");
    double keepSpread = 0; for (auto& v : lufsAK) for (size_t i = 1; i < v.size(); ++i) keepSpread = juce::jmax (keepSpread, std::abs (v[i]));
    check (keepSpread < 2.0, "1.0.1: KEEP LEVEL holds the loudness within " + f1 (keepSpread) + " LU of dry behind AS IS (< 2)");
    {
        double worst = 0;
        for (auto& snd : sounds)
            for (float d : { 50.0f, 75.0f, 100.0f })
            {
                Buf o = snd.dry;
                adp::Engine e; e.setTarget (d, 0.0f, true, true); e.prepare (SR, BS);
                for (int s2 = 0; s2 < o.getNumSamples(); s2 += BS) e.process (o.getWritePointer (0, s2), o.getWritePointer (1, s2), juce::jmin (BS, o.getNumSamples() - s2));
                const double dl = lufs (o) - lufs (snd.dry);
                std::printf ("   KEEP+WIDE %s depth %.0f: %+.1f LU\n", snd.name, d, dl);
                worst = juce::jmax (worst, std::abs (dl));
            }
        check (worst < 2.0, "1.0.1: KEEP LEVEL + WIDE holds the loudness within " + f1 (worst) + " LU of dry (< 2)");
    }
    bool drOk = true; for (auto& v : drA) drOk &= v.back() > 0.0 && v[3] > 6.0;
    check (drOk, "1.0.1: on every sound the direct stays louder than the room, even at the far back");
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI init;
    outDir = juce::File (argc > 1 ? juce::String (argv[1]) : juce::File::getCurrentWorkingDirectory().getFullPathName());
    outDir.createDirectory();
    const juce::String only = argc > 2 ? juce::String (argv[2]) : juce::String();
    auto want = [&] (const char* g) { return only.isEmpty() || only == g; };
    if (want ("identity")) identityTests();
    if (want ("cues"))     cueTests();
    if (want ("impulse"))  impulseTests();
    if (want ("low"))      lowTests();
    if (want ("clicks"))   clickTests();
    if (want ("mono"))     monoTests();
    if (want ("wide"))     wideTests();
    if (want ("ms"))       msTests();
    if (want ("learn"))    learnTests();
    if (want ("alloc"))    allocTests();
    if (want ("link"))     linkTests();
    if (want ("state"))    stateTests();
    if (want ("ui"))       uiTests();
    if (want ("cpu"))      cpuTests();
    if (want ("demo"))     demo();
    if (only == "reel")    reel();
    if (only == "far")     farTests();
    std::printf ("\n%s: %d failure(s)\n", failures == 0 ? "ALL TESTS PASSED" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
