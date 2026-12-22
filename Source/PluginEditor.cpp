// AutoDepth – UI (99Hertz hardware look)
#define HZ_ACCENT 0xff8fd3ff   // AutoDepth: cool room blue
#include "PluginEditor.h"
#include "UI/Look.h"
#include "Ranking.h"
#include <algorithm>

using namespace hzui;

static constexpr int W = 1040, H = 700, padX = 36;

namespace adp
{
juce::Colour soundColour (int i)
{
    static const juce::uint32 cols[] = { 0xffff6b6b, 0xffffb547, 0xfff4e04d, 0xff7fe07a, 0xff4fd8c4, 0xff8fd3ff, 0xffb48cff, 0xffff7ad9 };
    return juce::Colour (cols[((i % 8) + 8) % 8]);
}
juce::String zoneName (float d)
{
    if (d < 10.0f) return "UP FRONT";
    if (d < 21.0f) return "FRONT";
    if (d < 29.0f) return "AS IS";
    if (d < 55.0f) return "MIDDLE";
    if (d < 82.0f) return "BACK";
    return "FAR BACK";
}
}

static juce::String panText (float p)
{
    const int v = (int) std::round (p * 100.0f);
    return v == 0 ? juce::String ("C") : (v < 0 ? "L" + juce::String (-v) : "R" + juce::String (v));
}
static juce::String signedDb (float v) { return dbText (v, 1); }

// ── Room geometry ─────────────────────────────────────────────────────────────
static constexpr float backScale = 0.38f;   // the back wall is this wide compared with the front

struct RoomGeo
{
    juce::Rectangle<float> r;
    float cx, yF, yB, yTop, halfF, yH, k;
    explicit RoomGeo (juce::Rectangle<float> area) : r (area)
    {
        cx = r.getCentreX();
        yTop = r.getY() + 34.0f;
        yB = r.getY() + r.getHeight() * 0.40f;
        yF = r.getBottom() - 40.0f;
        halfF = r.getWidth() * 0.44f;
        k = 1.0f / backScale - 1.0f;
        yH = (yB - yF * backScale) / (1.0f - backScale);
    }
    float scale (float depth) const { return 1.0f / (1.0f + k * juce::jlimit (0.0f, 1.0f, depth / 100.0f)); }
    juce::Point<float> at (float pan, float depth) const
    {
        const float s = scale (depth);
        return { cx + pan * halfF * 0.9f * s, yH + (yF - yH) * s };
    }
};

float RoomDisplay::scaleAt (float depth) const { return RoomGeo (roomArea()).scale (depth); }
juce::Point<float> RoomDisplay::toScreen (float pan, float depth) const { return RoomGeo (roomArea()).at (pan, depth); }

std::pair<float, float> RoomDisplay::fromScreen (juce::Point<float> pt) const
{
    const RoomGeo g (roomArea());
    const float s = juce::jlimit (backScale, 1.0f, (pt.y - g.yH) / (g.yF - g.yH));
    const float depth = juce::jlimit (0.0f, 100.0f, 100.0f * (1.0f / s - 1.0f) / g.k);
    const float pan = juce::jlimit (-1.0f, 1.0f, (pt.x - g.cx) / (g.halfF * 0.9f * s));
    return { pan, depth };
}

void RoomDisplay::tick()
{
    const auto snap = adp::Registry::get().snapshot();
    for (auto& [id, s] : shown) s.alive = false;
    for (const auto& e : snap)
    {
        if (e.master) continue;
        auto it = shown.find (e.id);
        const bool dragged = (e.id == draggingId) || (draggingOwn && e.id == proc.getId());
        if (it == shown.end())
        {
            Shown s; s.pan = e.pan; s.depth = e.depth; s.level = e.level; s.wide = e.wide ? 1.0f : 0.0f; s.learnedDepth = e.learnedDepth;
            it = shown.emplace (e.id, s).first;
        }
        auto& s = it->second;
        const bool before = showBefore && proc.isMaster() && e.learned;
        const float tp = before ? e.learnedPan : e.pan, td = before ? e.learnedDepth : e.depth;
        if (dragged) { s.pan = tp; s.depth = td; }
        else { s.pan += 0.3f * (tp - s.pan); s.depth += 0.3f * (td - s.depth); }
        s.learning = e.learning; s.learned = e.learned; s.progress += 0.4f * (e.progress - s.progress);
        if (! e.learning) s.progress = e.progress;
        s.learnedDepth += 0.3f * (e.learnedDepth - s.learnedDepth); s.learnedPan = e.learnedPan;
        s.level += 0.35f * (e.level - s.level);
        s.wide += 0.3f * ((e.wide ? 1.0f : 0.0f) - s.wide);
        s.name = e.name; s.colour = e.colour; s.alive = true;
    }
    for (auto it = shown.begin(); it != shown.end();)
        it = it->second.alive ? std::next (it) : shown.erase (it);
    if (proc.isMaster() && ! proc.isLearningAll())   // only tracks we've heard (an unlearned one just sits at its default)
    {
        std::vector<std::pair<juce::String, float>> at;
        for (const auto& e : snap)
            if (! e.master && e.learned) at.push_back ({ e.name, showBefore ? e.learnedDepth : e.depth });
        bunching = adp::bunchWarning (at);
    }
    else bunching = {};
    repaint();
}

void RoomDisplay::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    drawScreen (g, r, 6.0f);
    paintRoom (g, roomArea());

    const bool master = proc.isMaster();
    const int mine = proc.getId();
    std::vector<std::pair<int, const Shown*>> order;
    for (auto& [id, s] : shown) order.push_back ({ id, &s });
    std::sort (order.begin(), order.end(), [] (auto& a, auto& b) { return a.second->depth > b.second->depth; });   // far first
    std::vector<Label> labels;
    for (auto& [id, s] : order)
        labels.push_back (paintSound (g, *s, ! master && id == mine, ! master && id != mine, master && id == selectedId));
    if (! master) paintYouAreHere (g, labels);
    paintLabels (g, labels);   // names on top of every dot, nudged so they never sit on each other

    // readouts along the top of the screen
    auto top = roomArea().removeFromTop (22.0f).reduced (4.0f, 0.0f);
    g.setFont (Fonts::led (12.0f, 0.12f));
    if (master)
    {
        int n = 0;
        for (auto& [id, s] : shown) { juce::ignoreUnused (id, s); ++n; }
        juce::String left = "MASTER" + dot + juce::String (n) + (n == 1 ? " TRACK" : " TRACKS");
        if (proc.isLearningAll())
        {
            const auto st = proc.learnAllStatus();
            left << dot << "LEARNING " << (int) std::round (st.progress * 100.0f) << "%" << dot << st.done << " OF " << st.total << " DONE";
        }
        else left << dot << (showBefore ? "BEFORE" : "NOW");
        glowText (g, left, top, juce::Justification::centredLeft, Pal::accent);
        glowText (g, "AUDIO UNTOUCHED", top, juce::Justification::centredRight, Pal::accent.withAlpha (0.6f));
        if (bunching.isNotEmpty())
        {
            auto warn = top.translated (0.0f, 20.0f);
            const juce::Colour amber (0xffffb547);
            g.setFont (Fonts::led (12.0f, 0.1f));
            glowText (g, bunching, warn, juce::Justification::centred, amber);
        }
    }
    else
    {
        const auto c = adp::cuesFor (proc.effectiveDepth(), proc.getKeepLevel(), proc.getWide() ? 1.0f : 0.0f);
        const juce::String line = "AIR " + signedDb (c.shelfDb + c.airDb) + dot + "PRESENCE " + signedDb (c.presenceDb) + dot
                                + "ATTACK " + juce::String ((int) std::round (c.attack * 100.0f)) + "%" + dot
                                + "ROOM " + juce::String ((int) std::round (c.roomWet / adp::roomWetMax * 100.0f)) + "%" + dot
                                + (c.wide > 0.0f && c.back > 0.0f
                                       ? "MID " + signedDb (c.midDb) + dot + "SIDES " + signedDb (c.sideDb)
                                       : "WIDTH " + juce::String ((int) std::round (c.width * 100.0f)) + "%" + (proc.getWide() ? juce::String (" WIDE") : juce::String())) + dot
                                + "LEVEL " + signedDb (c.levelDb);
        glowText (g, line, top, juce::Justification::centred, Pal::accent.withAlpha (0.85f));
        auto line2 = top.translated (0.0f, 20.0f);
        if (proc.isLearning())
            glowText (g, "LEARNING " + juce::String ((int) std::round (proc.getLearnProgress() * 100.0f)) + "%" + dot + "LISTENING" + dot + "AUDIO UNTOUCHED",
                      line2, juce::Justification::centred, juce::Colour (0xffffb547));
        else if (proc.hasLearned())
        {
            const auto& h = proc.getHeard();
            glowText (g, "SITS: " + adp::sitsZone (h.depth) + dot + adp::heardWords (h), line2, juce::Justification::centred, Pal::silk.withAlpha (0.9f));
        }
    }
}

// TRACK view after LEARN: a ghost where the track already sat (moving the ball back here = untouched)
void RoomDisplay::paintYouAreHere (juce::Graphics& g, std::vector<Label>& labels)
{
    auto it = shown.find (proc.getId());
    if (it == shown.end() || ! it->second.learned) return;
    const auto& s = it->second;
    const auto p = toScreen (s.learnedPan, s.learnedDepth);
    const float R = 24.0f * scaleAt (s.learnedDepth);
    const float far = std::abs (s.depth - s.learnedDepth) + std::abs (s.pan - s.learnedPan) * 40.0f;
    const float a = juce::jlimit (0.35f, 1.0f, far / 6.0f);   // fades in as the ball moves away from it
    juce::Path ring; ring.addEllipse (p.x - R * 0.8f, p.y - R * 0.8f, R * 1.6f, R * 1.6f);
    juce::Path dashed;
    const float dashes[] = { 4.0f, 3.5f };
    juce::PathStrokeType (1.6f).createDashedStroke (dashed, ring, dashes, 2);
    g.setColour (Pal::silk.withAlpha (0.75f * a));
    g.fillPath (dashed);
    g.setColour (Pal::silk.withAlpha (0.10f * a));
    g.fillEllipse (p.x - R * 0.8f, p.y - R * 0.8f, R * 1.6f, R * 1.6f);
    Label l;   // placed with the names so it never sits on them
    l.text = "YOU ARE HERE"; l.at = p; l.r = R * 0.8f; l.fs = 11.0f;
    l.colour = Pal::silk.withAlpha (0.8f * a); l.priority = 1;
    labels.push_back (l);
}

void RoomDisplay::paintRoom (juce::Graphics& g, juce::Rectangle<float> area)
{
    const RoomGeo geo (area);
    const float bl = geo.cx - geo.halfF * backScale, br = geo.cx + geo.halfF * backScale;
    const float fl = geo.cx - geo.halfF, fr = geo.cx + geo.halfF;
    const float wallTop = geo.yTop;
    const juce::Colour line = Pal::accent.withAlpha (0.22f);

    // floor
    juce::Path floor;
    floor.startNewSubPath (bl, geo.yB); floor.lineTo (br, geo.yB); floor.lineTo (fr, geo.yF); floor.lineTo (fl, geo.yF); floor.closeSubPath();
    g.setGradientFill (juce::ColourGradient (Pal::accent.withAlpha (0.02f), 0, geo.yB, Pal::accent.withAlpha (0.10f), 0, geo.yF, false));
    g.fillPath (floor);
    // back wall + side walls (outline only)
    juce::Path walls;
    walls.addRectangle (bl, wallTop, br - bl, geo.yB - wallTop);
    walls.startNewSubPath (bl, geo.yB); walls.lineTo (fl, geo.yF);
    walls.startNewSubPath (br, geo.yB); walls.lineTo (fr, geo.yF);
    walls.startNewSubPath (bl, wallTop); walls.lineTo (area.getX() + 6.0f, area.getY() + 4.0f);
    walls.startNewSubPath (br, wallTop); walls.lineTo (area.getRight() - 6.0f, area.getY() + 4.0f);
    walls.startNewSubPath (fl, geo.yF); walls.lineTo (area.getX() + 6.0f, geo.yF + 18.0f);
    walls.startNewSubPath (fr, geo.yF); walls.lineTo (area.getRight() - 6.0f, geo.yF + 18.0f);
    g.setColour (Pal::accent.withAlpha (0.035f));
    g.fillRect (juce::Rectangle<float> (bl, wallTop, br - bl, geo.yB - wallTop));
    g.setColour (line);
    g.strokePath (walls, juce::PathStrokeType (1.2f));
    // floor grid: depth lines + lines towards the back
    for (float d : { 0.0f, 50.0f, 75.0f, 100.0f })
    {
        const auto a = geo.at (-1.0f / 0.9f, d), b = geo.at (1.0f / 0.9f, d);
        g.setColour (Pal::accent.withAlpha (d == 0.0f ? 0.3f : 0.13f));
        g.drawLine (a.x, a.y, b.x, b.y, 1.0f);
    }
    for (float p : { -0.5f, 0.0f, 0.5f })
    {
        const auto a = geo.at (p / 0.9f, 0.0f), b = geo.at (p / 0.9f, 100.0f);
        g.setColour (Pal::accent.withAlpha (p == 0.0f ? 0.16f : 0.09f));
        g.drawLine (a.x, a.y, b.x, b.y, 1.0f);
    }
    // AS IS: where the sound sits untouched
    {
        const float asIs = (! proc.isMaster() && proc.hasLearned()) ? proc.getLearnedDepth() : adp::asIsDepth;
        const auto a = geo.at (-1.0f / 0.9f, asIs), b = geo.at (1.0f / 0.9f, asIs);
        juce::Path p; p.startNewSubPath (a); p.lineTo (b);
        juce::Path dashed;
        const float dashes[] = { 6.0f, 5.0f };
        juce::PathStrokeType (1.2f).createDashedStroke (dashed, p, dashes, 2);
        g.setColour (Pal::accent.withAlpha (0.45f));
        g.fillPath (dashed);
        g.setFont (Fonts::led (10.5f, 0.12f));
        glowText (g, "AS IS", { b.x - 60.0f, a.y - 15.0f, 58.0f, 13.0f }, juce::Justification::centredRight, Pal::accent.withAlpha (0.55f));
    }
    g.setFont (Fonts::led (10.5f, 0.16f));
    glowText (g, "BACK", { bl, wallTop + 6.0f, br - bl, 14.0f }, juce::Justification::centred, Pal::accent.withAlpha (0.5f));
    glowText (g, "FRONT", { fl + 6.0f, geo.yF - 16.0f, 80.0f, 13.0f }, juce::Justification::centredLeft, Pal::accent.withAlpha (0.5f));
    glowText (g, "L", { fl - 30.0f, geo.yF - 7.0f, 20.0f, 14.0f }, juce::Justification::centred, Pal::accent.withAlpha (0.45f));
    glowText (g, "R", { fr + 10.0f, geo.yF - 7.0f, 20.0f, 14.0f }, juce::Justification::centred, Pal::accent.withAlpha (0.45f));

    // you, the listener
    const float lx = geo.cx, ly = geo.yF + 22.0f;
    g.setColour (Pal::silkLo.withAlpha (0.8f));
    g.fillEllipse (lx - 7.0f, ly - 16.0f, 14.0f, 14.0f);
    juce::Path shoulders;
    shoulders.addCentredArc (lx, ly + 10.0f, 17.0f, 11.0f, 0, -juce::MathConstants<float>::halfPi, juce::MathConstants<float>::halfPi, true);
    g.fillPath (shoulders);
    g.setFont (Fonts::led (10.0f, 0.16f));
    g.setColour (Pal::silkLo);
    g.drawText ("YOU", juce::Rectangle<float> (lx + 22.0f, ly - 8.0f, 40.0f, 14.0f), juce::Justification::centredLeft);
}

RoomDisplay::Label RoomDisplay::paintSound (juce::Graphics& g, const Shown& s, bool mine, bool dim, bool selected)
{
    const auto c0 = adp::soundColour (s.colour);
    const auto p = toScreen (s.pan, s.depth);
    const float sc = scaleAt (s.depth);
    const float back = juce::jlimit (0.0f, 1.0f, (s.depth - adp::asIsDepth) / (100.0f - adp::asIsDepth));
    const float alpha = dim ? 0.38f : 1.0f;
    const float R = (mine || ! dim ? 24.0f : 18.0f) * sc * (1.0f + 0.4f * s.level);
    const auto c = c0.withMultipliedAlpha (alpha);

    // shadow on the floor
    g.setColour (juce::Colours::black.withAlpha (0.45f * alpha));
    g.fillEllipse (p.x - R * 1.1f, p.y + R * 0.75f, R * 2.2f, R * 0.55f);
    // the room it's in: haze that grows with distance
    if (back > 0.01f)
    {
        const float hr = R * (1.6f + 2.4f * back);
        juce::ColourGradient haze (c0.withAlpha (0.16f * back * alpha), p.x, p.y, c0.withAlpha (0.0f), p.x + hr, p.y, true);
        g.setGradientFill (haze);
        g.fillEllipse (p.x - hr, p.y - hr, hr * 2, hr * 2);
    }
    // WIDE: the sound spreads across the room, drawn as a wide flat halo
    if (s.wide > 0.01f)
    {
        const float wx = R * (2.2f + 3.2f * s.wide), wy = R * 0.75f;
        juce::ColourGradient band (c0.withAlpha (0.42f * s.wide * alpha), p.x, p.y, c0.withAlpha (0.0f), p.x + wx, p.y, true);
        g.setGradientFill (band);
        g.fillEllipse (p.x - wx, p.y - wy, wx * 2, wy * 2);
        g.setColour (c0.withAlpha (0.55f * s.wide * alpha));
        g.drawEllipse (p.x - wx * 0.8f, p.y - wy * 0.8f, wx * 1.6f, wy * 1.6f, 1.2f);
    }
    // glow + core (sharper when close)
    const float glowR = R * (2.0f - 0.6f * back);
    juce::ColourGradient glow (c.withAlpha ((0.55f - 0.25f * back) * alpha), p.x, p.y, c.withAlpha (0.0f), p.x + glowR, p.y, true);
    g.setGradientFill (glow);
    g.fillEllipse (p.x - glowR, p.y - glowR, glowR * 2, glowR * 2);
    juce::ColourGradient core (c0.brighter (0.8f).withAlpha (alpha), p.x - R * 0.25f, p.y - R * 0.3f, c, p.x + R, p.y + R, true);
    g.setGradientFill (core);
    g.fillEllipse (p.x - R * 0.62f, p.y - R * 0.62f, R * 1.24f, R * 1.24f);
    if (selected || mine)
    {
        g.setColour (Pal::silk.withAlpha (0.85f));
        g.drawEllipse (p.x - R * 0.85f, p.y - R * 0.85f, R * 1.7f, R * 1.7f, 1.5f);
    }
    // LEARN: a ring fills up while it listens
    if (s.learning)
    {
        const float rr = R * 1.15f + 6.0f;
        g.setColour (juce::Colour (0xffffb547).withAlpha (0.22f));
        g.drawEllipse (p.x - rr, p.y - rr, rr * 2, rr * 2, 3.5f);
        juce::Path arc;
        arc.addCentredArc (p.x, p.y, rr, rr, 0.0f, 0.0f, juce::MathConstants<float>::twoPi * juce::jlimit (0.0f, 1.0f, s.progress), true);
        g.setColour (juce::Colour (0xffffb547));
        g.strokePath (arc, juce::PathStrokeType (3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    // name: placed later by paintLabels
    Label l;
    l.text = s.name; l.at = p; l.r = R;
    l.fs = juce::jmax (10.5f, 15.0f * sc + (mine ? 2.0f : 0.0f));
    l.colour = (dim ? Pal::silkLo : Pal::silk).withAlpha (dim ? 0.75f : 1.0f);
    l.priority = (mine || selected) ? 2 : (dim ? 0 : 1);
    return l;
}

void RoomDisplay::paintLabels (juce::Graphics& g, std::vector<Label>& labels)
{
    // most important first (my sound / the selected one), then nearest the front
    std::stable_sort (labels.begin(), labels.end(), [] (const Label& a, const Label& b)
                      { return a.priority != b.priority ? a.priority > b.priority : a.at.y > b.at.y; });
    std::vector<juce::Rectangle<float>> taken;
    for (auto& l : labels)   // the dots themselves are taken too
        taken.push_back (juce::Rectangle<float> (l.r * 1.3f, l.r * 1.3f).withCentre (l.at));
    const auto bounds = roomArea();
    for (auto& l : labels)
    {
        const auto f = Fonts::silkBold (l.fs, 0.12f);
        const float w = juce::GlyphArrangement::getStringWidth (f, l.text) + 8.0f, h = l.fs + 4.0f;
        const float gap = l.r * 0.9f + 2.0f;
        const auto ownDot = juce::Rectangle<float> (l.r * 1.3f, l.r * 1.3f).withCentre (l.at);
        const juce::Rectangle<float> tries[] = {
            { l.at.x - w * 0.5f, l.at.y + gap, w, h },                   // below
            { l.at.x - w * 0.5f, l.at.y - gap - h, w, h },               // above
            { l.at.x + gap + 2.0f, l.at.y - h * 0.5f, w, h },            // right
            { l.at.x - gap - 2.0f - w, l.at.y - h * 0.5f, w, h },        // left
            { l.at.x - w * 0.5f, l.at.y + gap + h, w, h },               // further below
            { l.at.x - w * 0.5f, l.at.y - gap - 2.0f * h, w, h } };      // further above
        auto pick = tries[0];
        for (auto& t : tries)
        {
            if (! bounds.contains (t)) continue;
            bool clear = true;
            for (auto& o : taken)
                if (o != ownDot && o.intersects (t)) { clear = false; break; }
            if (clear) { pick = t; break; }
        }
        taken.push_back (pick);
        g.setFont (f);
        g.setColour (juce::Colours::black.withAlpha (0.55f));
        g.drawText (l.text, pick.translated (0.0f, 1.0f), juce::Justification::centred);
        g.setColour (l.colour);
        g.drawText (l.text, pick, juce::Justification::centred);
    }
}

void RoomDisplay::mouseDown (const juce::MouseEvent& e)
{
    const auto pt = e.position;
    if (! proc.isMaster())
    {
        draggingOwn = true;
        auto [pan, depth] = fromScreen (pt);
        proc.setDepthPan (depth, pan, 0);
        tick();
        return;
    }
    // MASTER: grab the nearest sound (BEFORE shows where they were: look only)
    if (showBefore) return;
    if (masterLocked && masterLocked()) { if (onLockedClick) onLockedClick(); return; }
    int best = -1; float bestD = 46.0f;
    for (auto& [id, s] : shown)
    {
        const float d = toScreen (s.pan, s.depth).getDistanceFrom (pt);
        if (d < bestD) { bestD = d; best = id; }
    }
    if (best >= 0)
    {
        draggingId = best;
        selectedId = best;
        auto [pan, depth] = fromScreen (pt);
        adp::Registry::get().move (best, depth, pan, 0);
        if (onSelectionChanged) onSelectionChanged();
        tick();
    }
}

void RoomDisplay::mouseDrag (const juce::MouseEvent& e)
{
    auto [pan, depth] = fromScreen (e.position);
    if (draggingOwn) proc.setDepthPan (depth, pan, 1);
    else if (draggingId >= 0 && ! adp::Registry::get().move (draggingId, depth, pan, 1)) draggingId = -1;   // it was deleted
    tick();
}

void RoomDisplay::mouseUp (const juce::MouseEvent& e)
{
    auto [pan, depth] = fromScreen (e.position);
    if (draggingOwn) proc.setDepthPan (depth, pan, 2);
    else if (draggingId >= 0) adp::Registry::get().move (draggingId, depth, pan, 2);
    draggingOwn = false;
    draggingId = -1;
}

// ── Swatches ─────────────────────────────────────────────────────────────────
void SwatchButton::paintButton (juce::Graphics& g, bool over, bool)
{
    auto r = getLocalBounds().toFloat().reduced (3.0f);
    if (current)
    {
        g.setColour (colour.withAlpha (0.3f));
        g.fillEllipse (r.expanded (2.5f));
    }
    g.setColour (colour.withMultipliedBrightness (over || current ? 1.0f : 0.75f));
    g.fillEllipse (r.reduced (current ? 1.0f : 3.0f));
    if (current)
    {
        g.setColour (Pal::silk);
        g.drawEllipse (r.reduced (1.0f), 1.4f);
    }
}

// ── Editor ───────────────────────────────────────────────────────────────────
static LicenceHost hostFor (AutoDepthAudioProcessor& p)
{
    LicenceHost h;
    h.licence = &p.licence;
    h.info = [&p] { return p.licenceInfo; };
    h.setInfo = [&p] (const hz::LicenceInfo& i) { p.setLicenceInfo (i); };
    h.title = "AUTODEPTH";
    h.features = { "MASTER: every track in one room, on your master bus",
                   "Move any track from there: its own AutoDepth follows",
                   "LEARN ALL + BEFORE/NOW: see what was bunched up",
                   "Every future upgrade feature" };
    h.buyUrl = adp::buyUrl;
    return h;
}

AutoDepthAudioProcessorEditor::AutoDepthAudioProcessorEditor (AutoDepthAudioProcessor& p)
    : AudioProcessorEditor (&p), proc (p), room (p), proPanel (hostFor (p))
{
    laf = std::make_unique<HardwareLookAndFeel>();
    setLookAndFeel (laf.get());
    addAndMakeVisible (room);
    for (auto* b : { &trackKey, &masterKey, &closerKey, &furtherKey, &keepKey, &wideKey, &renameKey, &centreKey, &learnKey, &beforeKey, &nowKey })
        addAndMakeVisible (b);
    for (auto* b : { &trackKey, &masterKey, &closerKey, &furtherKey, &keepKey, &wideKey, &renameKey, &centreKey, &learnKey, &beforeKey, &nowKey })
        b->setName (b->getButtonText());
    for (int i = 0; i < (int) swatches.size(); ++i)
    {
        auto& s = swatches[(size_t) i];
        s.colour = adp::soundColour (i);
        s.onClick = [this, i] { proc.setColour (i); refreshKeys(); };
        addAndMakeVisible (s);
    }
    trackKey.onClick   = [this] { proc.setMaster (false); refreshKeys(); };
    masterKey.onClick  = [this]
    {
        if (masterLocked()) { refreshKeys(); openPro ("THE MASTER ROOM IS PART OF THE UPGRADE"); return; }
        proc.setMaster (true); refreshKeys();
    };
    closerKey.onClick  = [this] { step (-6.0f); };
    furtherKey.onClick = [this] { step (6.0f); };
    centreKey.onClick  = [this]
    {
        if (proc.isMaster())
        {
            if (masterLocked()) { openPro ("MOVING TRACKS FROM THE MASTER IS PART OF THE UPGRADE"); return; }
            for (auto& e : adp::Registry::get().snapshot())
                if (e.id == room.selectedId) adp::Registry::get().move (e.id, e.depth, 0.0f, -1);
        }
        else proc.setDepthPan (proc.getDepth(), 0.0f, -1);
    };
    keepKey.onClick    = [this] { proc.setKeepLevel (! proc.getKeepLevel()); refreshKeys(); };
    wideKey.onClick    = [this] { proc.setWide (! proc.getWide()); refreshKeys(); };
    renameKey.onClick  = [this] { startRename(); };
    learnKey.onClick   = [this]
    {
        if (proc.isMaster() && masterLocked()) { refreshKeys(); openPro ("LEARN ALL IS PART OF THE UPGRADE"); return; }
        if (proc.isMaster()) { if (proc.isLearningAll()) proc.stopLearnAll(); else { room.showBefore = false; proc.learnAll(); } }
        else if (proc.isLearning()) proc.stopLearn();
        else proc.startLearn();
        refreshKeys();
    };
    beforeKey.onClick  = [this] { room.showBefore = true; refreshKeys(); };
    nowKey.onClick     = [this] { room.showBefore = false; refreshKeys(); };
    room.onSelectionChanged = [this] { refreshKeys(); };
    room.masterLocked = [this] { return masterLocked(); };
    room.onLockedClick = [this] { openPro ("MOVING TRACKS FROM THE MASTER IS PART OF THE UPGRADE"); };

    licenceButton.getProperties().set ("pill", true);
    licenceButton.onClick = [this] { openPro ({}); };
    licenceButton.setTooltip ("Free: every track's own room (drag, LEARN, WIDE, KEEP LEVEL). The upgrade adds the MASTER room that shows and moves every track.");
    addAndMakeVisible (licenceButton);
    proPanel.onLicenceChanged = [this] { refreshKeys(); };
    addChildComponent (proPanel);

    trackKey.setTooltip ("This track: drag its sound forward, back, left or right.");
    masterKey.setTooltip ("Put this one on your master: see every AutoDepth in one room and move them from here.");
    keepKey.setTooltip ("Moving back keeps the same loudness instead of getting quieter.");
    wideKey.setTooltip ("Moving back keeps the sound wide: it sits at the back but spreads across the room (mids dip, sides lift).");
    learnKey.setTooltip ("Play the track: AutoDepth listens and shows where it already sits. The audio isn't changed.");
    beforeKey.setTooltip ("Where every track sat when you pressed LEARN ALL.");
    nowKey.setTooltip ("Where every track sits now.");

    styleBox (nameBox, "TRACK NAME");
    nameBox.setFont (Fonts::silkBold (24.0f, 0.1f));
    nameBox.setJustification (juce::Justification::centredLeft);
    nameBox.onReturnKey = [this] { finishRename (true); };
    nameBox.onEscapeKey = [this] { finishRename (false); };
    nameBox.onFocusLost = [this] { finishRename (true); };
    addChildComponent (nameBox);

    setSize (W, H);
    refreshKeys();
    startTimerHz (30);
}

AutoDepthAudioProcessorEditor::~AutoDepthAudioProcessorEditor()
{
    stopTimer();
    setLookAndFeel (nullptr);
}

void AutoDepthAudioProcessorEditor::step (float delta)
{
    if (proc.isMaster())
    {
        if (masterLocked()) { openPro ("MOVING TRACKS FROM THE MASTER IS PART OF THE UPGRADE"); return; }
        for (auto& e : adp::Registry::get().snapshot())
            if (e.id == room.selectedId) adp::Registry::get().move (e.id, juce::jlimit (0.0f, 100.0f, e.depth + delta), e.pan, -1);
        return;
    }
    proc.setDepthPan (juce::jlimit (0.0f, 100.0f, proc.getDepth() + delta), proc.getPan(), -1);
}

void AutoDepthAudioProcessorEditor::refreshKeys()
{
    const bool m = proc.isMaster();
    trackKey.setToggleState (! m, juce::dontSendNotification);
    masterKey.setToggleState (m, juce::dontSendNotification);
    masterKey.getProperties().set ("locked", masterLocked() && ! m);
    learnKey.getProperties().set ("locked", m && masterLocked());
    updateLicenceButton();
    keepKey.setToggleState (proc.getKeepLevel(), juce::dontSendNotification);
    keepKey.setVisible (! m);
    wideKey.setToggleState (proc.getWide(), juce::dontSendNotification);
    wideKey.setVisible (! m);
    renameKey.setVisible (! m);
    beforeKey.setVisible (m); nowKey.setVisible (m);
    beforeKey.setToggleState (room.showBefore, juce::dontSendNotification);
    nowKey.setToggleState (! room.showBefore, juce::dontSendNotification);
    const bool busy = m ? proc.isLearningAll() : proc.isLearning();
    learnKey.setButtonText (busy ? "STOP" : (m ? "LEARN ALL" : (proc.hasLearned() ? "LEARN AGAIN" : "LEARN")));
    learnKey.setToggleState (busy, juce::dontSendNotification);    for (int i = 0; i < (int) swatches.size(); ++i)
    {
        swatches[(size_t) i].current = i == proc.getColour();
        swatches[(size_t) i].setVisible (! m);
        swatches[(size_t) i].repaint();
    }
    const bool canStep = ! m || (room.selectedId >= 0 && ! room.showBefore);
    closerKey.setEnabled (canStep); furtherKey.setEnabled (canStep); centreKey.setEnabled (canStep);
    if (m && nameBox.isVisible()) finishRename (false);
    repaint();
}

void AutoDepthAudioProcessorEditor::startRename()
{
    nameBox.setBounds (nameArea.reduced (6, 8));
    nameBox.setText (proc.getTrackName(), false);
    nameBox.setVisible (true);
    nameBox.grabKeyboardFocus();
    nameBox.selectAll();
}

void AutoDepthAudioProcessorEditor::finishRename (bool keep)
{
    if (! nameBox.isVisible()) return;
    nameBox.setVisible (false);
    if (keep) proc.setTrackName (nameBox.getText(), true);
    repaint();
}

void AutoDepthAudioProcessorEditor::updateLicenceButton()
{
    const auto& li = proc.licenceInfo;
    const auto t = li.buttonText();
    const bool warnCol = li.kind == hz::LicenceInfo::trialExpired || li.kind == hz::LicenceInfo::needsActivation;
    if (licenceButton.getButtonText() != t || (bool) licenceButton.getProperties()["warn"] != warnCol || licenceButton.getWidth() == 0)
    {
        licenceButton.setButtonText (t);
        licenceButton.getProperties().set ("warn", warnCol);
        const int w = (int) std::ceil (textWidth (Fonts::led (11.5f, 0.1f), t)) + 24;
        licenceButton.setBounds (padX, 88, w, 20);
        licenceButton.repaint();
    }
}

void AutoDepthAudioProcessorEditor::timerCallback()
{
    if (const int v = proc.licenceVersion.load(); v != seenLicenceVersion)
    {
        seenLicenceVersion = v;
        proPanel.licenceChanged();
        refreshKeys();
    }
    room.tick();
    repaint (ledArea);
    repaint (nameArea);
    if (keepKey.getToggleState() != proc.getKeepLevel() || wideKey.getToggleState() != proc.getWide()) refreshKeys();
    if (trackKey.getToggleState() == proc.isMaster()) refreshKeys();
    const bool busy = proc.isMaster() ? proc.isLearningAll() : proc.isLearning();
    if (learnKey.getToggleState() != busy || (! proc.isMaster() && ! busy && proc.hasLearned() && learnKey.getButtonText() != "LEARN AGAIN")) refreshKeys();
}

void AutoDepthAudioProcessorEditor::resized()
{
    room.setBounds (padX, 114, W - 2 * padX, 432);
    proPanel.setBounds (getLocalBounds());
    licenceButton.setSize (0, 0);
    updateLicenceButton();
    nameArea = { 300, 32, 330, 56 };
    renameKey.setBounds (nameArea.getRight() + 10, 34, 104, 52);
    trackKey.setBounds (W - padX - 236, 34, 114, 52);
    masterKey.setBounds (W - padX - 114, 34, 114, 52);

    const int y = 562, h = 64;
    ledArea = { padX, y, 294, h };
    learnKey.setBounds (342, y, 112, h);
    closerKey.setBounds (462, y, 104, h);
    furtherKey.setBounds (574, y, 104, h);
    centreKey.setBounds (686, y, 96, h);
    wideKey.setBounds (790, y, 96, h);
    keepKey.setBounds (894, y, W - padX - 894, h);
    beforeKey.setBounds (790, y, 96, h);
    nowKey.setBounds (894, y, W - padX - 894, h);
    swatchArea = { padX + 78, 642, 8 * 34, 30 };
    for (int i = 0; i < (int) swatches.size(); ++i)
        swatches[(size_t) i].setBounds (swatchArea.getX() + i * 34, swatchArea.getY(), 30, 30);

    background = juce::Image (juce::Image::ARGB, W, H, true);
    juce::Graphics g (background);
    paintPanel (g, W, H, padX, "DEPTH");
}

void AutoDepthAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.drawImageAt (background, 0, 0);
    const bool m = proc.isMaster();

    // name screen
    if (! nameBox.isVisible())
    {
        if (m) paintLed (g, nameArea.toFloat(), "MASTER", "ALL TRACKS", "", "", false, 10.0f);
        else   paintLed (g, nameArea.toFloat(), "TRACK", proc.getTrackName(), "", "", false, 10.0f);
        if (! m)
        {
            g.setColour (adp::soundColour (proc.getColour()));
            g.fillEllipse ((float) nameArea.getRight() - 30.0f, (float) nameArea.getCentreY() - 7.0f, 14.0f, 14.0f);
        }
    }
    else drawScreen (g, nameArea.toFloat());

    // depth readout
    if (m)
    {
        juce::String sel = "NONE", selZone = "";
        for (auto& e : adp::Registry::get().snapshot())
            if (e.id == room.selectedId) { sel = e.name; selZone = adp::zoneName (e.depth) + dot + panText (e.pan); }
        paintLed (g, ledArea.toFloat(), "SELECTED", sel, "WHERE", selZone, false, 130.0f);
    }
    else
    {
        const float d = proc.getDepth();
        if (proc.isLearning())
            paintLed (g, ledArea.toFloat(), "LEARNING", juce::String ((int) std::round (proc.getLearnProgress() * 100.0f)) + "%",
                      "AUDIO", "UNTOUCHED", false, 120.0f);
        else
            paintLed (g, ledArea.toFloat(), "DEPTH", proc.zoneFor (d) + dot + juce::String ((int) std::round (d)),
                      "PAN", panText (proc.getPan()), false, 76.0f);
        g.setFont (Fonts::silkSemi (13.0f, 0.2f));
        g.setColour (Pal::silkMid);
        g.drawText ("COLOUR", padX, swatchArea.getY(), 76, swatchArea.getHeight(), juce::Justification::centredLeft);
    }
    g.setFont (Fonts::led (11.0f, 0.1f));
    g.setColour (Pal::silkLo);
    g.drawText ("v" JucePlugin_VersionString, W - padX - 120, 650, 120, 16, juce::Justification::centredRight);
}
