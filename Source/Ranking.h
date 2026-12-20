#pragma once
// LEARN maths shared by the processor, the editor and the tests (no state, message thread).

#include <juce_core/juce_core.h>
#include "DepthEngine.h"
#include <algorithm>
#include <vector>

namespace adp
{
// After LEARN the room shows where the track really sits: the learned spot L is AS IS (untouched).
// Moving the ball from L to 100 = AS IS to the far back; from L to 0 = AS IS to right up front.
inline float effectiveDepth (float depth, bool learned, float L)
{
    if (! learned) return depth;
    L = juce::jlimit (1.0f, 99.0f, L);
    if (depth >= L) return asIsDepth + (depth - L) / (100.0f - L) * (100.0f - asIsDepth);
    return asIsDepth - (L - depth) / L * asIsDepth;
}
// the room position that gives an effective depth (inverse of the above)
inline float roomDepthFor (float eff, bool learned, float L)
{
    if (! learned) return eff;
    L = juce::jlimit (1.0f, 99.0f, L);
    if (eff >= asIsDepth) return L + (eff - asIsDepth) / (100.0f - asIsDepth) * (100.0f - L);
    return L - (asIsDepth - eff) / asIsDepth * L;
}

// Where a heard depth sits, in words.
inline juce::String sitsZone (float d)
{
    if (d < 12.0f) return "UP FRONT";
    if (d < 28.0f) return "FRONT";
    if (d < 42.0f) return "FRONT-MIDDLE";
    if (d < 58.0f) return "MIDDLE";
    if (d < 74.0f) return "MIDDLE-BACK";
    if (d < 88.0f) return "BACK";
    return "FAR BACK";
}

// MASTER: rank tracks against each other. Each track's own heard depth, pushed back if it is quieter than
// the others (and forward if louder): 1.2 depth per dB away from the median, at most +-12.
struct LearnedTrack { int id = 0; juce::String name; float heard = 25, levelDb = -100; };
inline std::vector<float> rankTogether (const std::vector<LearnedTrack>& t)
{
    std::vector<float> out;
    if (t.empty()) return out;
    std::vector<float> lv;
    for (auto& x : t) lv.push_back (x.levelDb);
    std::sort (lv.begin(), lv.end());
    const float med = lv.size() % 2 ? lv[lv.size() / 2] : 0.5f * (lv[lv.size() / 2 - 1] + lv[lv.size() / 2]);
    for (auto& x : t)
        out.push_back (juce::jlimit (0.0f, 100.0f, x.heard + 1.2f * juce::jlimit (-10.0f, 10.0f, med - x.levelDb)));
    return out;
}

// Tracks bunched at the same depth: 3 or more within a span of 10. Empty if none.
// "5 TRACKS AT THE SAME DEPTH: VOCAL, CHORDS, SYNTH, PAD, BASS TOP"
inline juce::String bunchWarning (std::vector<std::pair<juce::String, float>> t, float span = 10.0f)
{
    std::sort (t.begin(), t.end(), [] (auto& a, auto& b) { return a.second < b.second; });
    size_t bestStart = 0, bestLen = 0;
    for (size_t i = 0; i < t.size(); ++i)
    {
        size_t j = i;
        while (j + 1 < t.size() && t[j + 1].second - t[i].second <= span) ++j;
        if (j - i + 1 > bestLen) { bestLen = j - i + 1; bestStart = i; }
    }
    if (bestLen < 3) return {};
    juce::StringArray names;
    for (size_t k = bestStart; k < bestStart + bestLen; ++k) names.add (t[k].first);
    return juce::String ((int) bestLen) + " TRACKS AT THE SAME DEPTH: " + names.joinIntoString (", ");
}
} // namespace adp
