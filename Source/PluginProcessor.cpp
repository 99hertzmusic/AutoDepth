#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>

AutoDepthAudioProcessor::AutoDepthAudioProcessor()
    : AudioProcessor (BusesProperties()
          .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
          .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "AutoDepthState", createParameterLayout())
{
    pDepth = apvts.getRawParameterValue ("depth");
    pPan   = apvts.getRawParameterValue ("pan");
    pKeep  = apvts.getRawParameterValue ("keep");
    pWide  = apvts.getRawParameterValue ("wide");
    static std::atomic<int> made { 0 };
    colour = (made++ * 3) % numColours;   // new instances get different colours
    entry = adp::Registry::get().signIn (this, colour);
    adp::Registry::get().setName (entry->id, name);
    startTimerHz (15);
   #if ! AUTODEPTH_TEST
    setLicenceInfo (licence.check());
    licenceWatcher = std::make_unique<hz::LicenceWatcher> (licence, licenceInfo, [this] (const hz::LicenceInfo& i) { setLicenceInfo (i); });
   #else
    upgraded.store (true);   // the offline tests and demo renders run the full plugin
   #endif
}

AutoDepthAudioProcessor::~AutoDepthAudioProcessor()
{
    alive->store (false);
    stopTimer();
    licenceWatcher.reset();
    adp::Registry::get().signOut (entry->id);
}

juce::AudioProcessorValueTreeState::ParameterLayout AutoDepthAudioProcessor::createParameterLayout()
{
    using namespace juce;
    AudioProcessorValueTreeState::ParameterLayout l;
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { "depth", 1 }, "Depth",
        NormalisableRange<float> (0.0f, 100.0f, 0.0f), adp::asIsDepth,   // continuous: LEARN can put the ball exactly on the spot
        AudioParameterFloatAttributes().withStringFromValueFunction ([] (float v, int) { return String (v, 1); })));
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { "pan", 1 }, "Pan",
        NormalisableRange<float> (-100.0f, 100.0f, 0.01f), 0.0f,
        AudioParameterFloatAttributes().withStringFromValueFunction ([] (float v, int)
        {
            const int p = (int) std::round (v);
            return p == 0 ? String ("C") : (p < 0 ? "L" + String (-p) : "R" + String (p));
        })));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { "keep", 1 }, "Keep Level", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { "wide", 1 }, "Wide", false));
    return l;
}

bool AutoDepthAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto in = layouts.getMainInputChannelSet(), out = layouts.getMainOutputChannelSet();
    if (out != juce::AudioChannelSet::stereo() && out != juce::AudioChannelSet::mono()) return false;
    if (in != juce::AudioChannelSet::stereo() && in != juce::AudioChannelSet::mono()) return false;
    return ! (in == juce::AudioChannelSet::stereo() && out == juce::AudioChannelSet::mono());
}

void AutoDepthAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    engine.setTarget (adp::effectiveDepth (pDepth->load(), learnedAudio.load(), learnedDepthAudio.load()),
                      pPan->load() / 100.0f, pKeep->load() > 0.5f, pWide->load() > 0.5f);
    engine.prepare (sampleRate, samplesPerBlock);
    learner.prepare (sampleRate);
    dryCopy.setSize (2, juce::jmax (32, samplesPerBlock), false, true, false);
}

void AutoDepthAudioProcessor::reset() { engine.reset(); }

void AutoDepthAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    const int n = buffer.getNumSamples();
    const int inCh = getTotalNumInputChannels(), outCh = getTotalNumOutputChannels();
    if (inCh == 1 && outCh == 2) buffer.copyFrom (1, 0, buffer, 0, 0, n);   // mono in, stereo out

    const float depth = pDepth->load(), pan = pPan->load() / 100.0f;
    entry->depth.store (depth);
    entry->pan.store (pan);
    entry->wide.store (pWide->load() > 0.5f);

    // LEARN listens to the track before anything is done to it (read only)
    learner.feed (buffer.getReadPointer (0), outCh > 1 ? buffer.getReadPointer (1) : nullptr, n);

    if (! masterAudio.load())
    {
        const bool isLearned = learnedAudio.load();
        float eff = adp::effectiveDepth (depth, isLearned, learnedDepthAudio.load());
        if (isLearned && std::abs (eff - adp::asIsDepth) < 0.05f) eff = adp::asIsDepth;   // the learned spot is exactly AS IS
        const float panNow = isLearned && std::abs (pan) < 1.0e-5f ? 0.0f : pan;      // (the pan parameter can read -2e-8 at centre)
        engine.setTarget (eff, panNow, pKeep->load() > 0.5f, pWide->load() > 0.5f);
        const bool keepDry = isLearned && n <= dryCopy.getNumSamples();
        if (keepDry)
            for (int c = 0; c < juce::jmin (2, outCh); ++c) dryCopy.copyFrom (c, 0, buffer, c, 0, n);
        engine.process (buffer.getWritePointer (0), outCh > 1 ? buffer.getWritePointer (1) : nullptr, n);
        if (keepDry && engine.settledAsIs())   // at the learned spot: exactly the input
            for (int c = 0; c < juce::jmin (2, outCh); ++c) buffer.copyFrom (c, 0, dryCopy, c, 0, n);
    }

    // live level for the room (dot size)
    float sum = 0;
    for (int c = 0; c < juce::jmin (2, outCh); ++c)
    {
        const float* d = buffer.getReadPointer (c);
        for (int i = 0; i < n; ++i) sum += d[i] * d[i];
    }
    const float rms = std::sqrt (sum / (float) juce::jmax (1, n * juce::jmin (2, outCh)));
    const float lv = juce::jlimit (0.0f, 1.0f, (juce::Decibels::gainToDecibels (rms, -60.0f) + 60.0f) / 54.0f);
    levelSmooth = lv > levelSmooth ? lv : levelSmooth * 0.92f + lv * 0.08f;
    entry->level.store (levelSmooth);
}

void AutoDepthAudioProcessor::timerCallback()
{
    // keep the room in step when the host isn't calling processBlock (stopped)
    entry->depth.store (pDepth->load());
    entry->pan.store (pPan->load() / 100.0f);
    entry->wide.store (pWide->load() > 0.5f);
    entry->level.store (entry->level.load() * 0.9f);

    if (learnPending && learner.isDone())
    {
        learnPending = false;
        const float effBefore = effectiveDepth();
        heard = learner.result();
        learned = true;
        learnedDepth = juce::jlimit (1.0f, 99.0f, heard.depth);
        learnedPan = getPan();
        learnedDepthAudio.store (learnedDepth);
        learnedAudio.store (true);
        // the sound doesn't change: the ball moves to where it sits (plus any move you had already made)
        setDepthPan (adp::roomDepthFor (effBefore, true, learnedDepth), getPan(), -1);
        entry->learnedRound.store (learnRoundNow);
    }
    publishLearn();
    if (master && ! learnAllIds.empty())
    {
        const auto st = learnAllStatus();
        if (st.total > 0 && st.done == st.total) finishLearnAll();
    }
}

void AutoDepthAudioProcessor::publishLearn()
{
    entry->learning.store (learner.isLearning());
    entry->learnProgress.store (learner.getProgress());
    entry->learned.store (learned);
    entry->heardDepth.store (heard.depth);
    entry->learnedDepth.store (learnedDepth);
    entry->learnedPan.store (learnedPan);
    entry->levelDb.store (heard.levelDb);
}

void AutoDepthAudioProcessor::startLearn (int round)
{
    if (master) return;
    learnRoundNow = round;
    entry->learnRound.store (round);
    learnPending = true;
    learner.start();
    publishLearn();
}

void AutoDepthAudioProcessor::stopLearn()
{
    learner.cancel();
    learnPending = false;
    publishLearn();
}

void AutoDepthAudioProcessor::applyLearned (float depth)
{
    if (! learned) return;
    const float effBefore = effectiveDepth();
    learnedDepth = juce::jlimit (1.0f, 99.0f, depth);
    learnedDepthAudio.store (learnedDepth);
    setDepthPan (adp::roomDepthFor (effBefore, true, learnedDepth), getPan(), -1);
    publishLearn();
}

juce::String AutoDepthAudioProcessor::zoneFor (float d) const
{
    if (! learned) return adp::zoneName (d);
    if (std::abs (d - learnedDepth) < 3.0f) return "AS IS";
    return adp::sitsZone (d);
}

void AutoDepthAudioProcessor::learnAll()
{
    if (! master) return;
    learnAllRound = (int) (juce::Time::getMillisecondCounter() & 0x3fffffff) | 1;
    learnAllIds = adp::Registry::get().learnAll (learnAllRound);
}

AutoDepthAudioProcessor::AllStatus AutoDepthAudioProcessor::learnAllStatus() const
{
    AllStatus st;
    if (learnAllIds.empty()) return st;
    for (auto& e : adp::Registry::get().snapshot())
        if (std::find (learnAllIds.begin(), learnAllIds.end(), e.id) != learnAllIds.end())
        {
            ++st.total;
            const bool done = e.learnedRound == learnAllRound;
            if (done) ++st.done;
            st.progress += done ? 1.0f : e.progress;
        }
    if (st.total > 0) st.progress /= (float) st.total;
    return st;
}

void AutoDepthAudioProcessor::stopLearnAll()
{
    if (learnAllIds.empty()) return;
    finishLearnAll();
}

void AutoDepthAudioProcessor::finishLearnAll()
{
    auto& reg = adp::Registry::get();
    std::vector<adp::LearnedTrack> done;
    for (auto& e : reg.snapshot())
        if (std::find (learnAllIds.begin(), learnAllIds.end(), e.id) != learnAllIds.end() && e.learnedRound == learnAllRound)
            done.push_back ({ e.id, e.name, e.heardDepth, e.levelDb });
    reg.stopLearning (learnAllIds);   // the ones still listening (silent tracks) stop
    const auto rel = adp::rankTogether (done);
    for (size_t i = 0; i < done.size(); ++i) reg.applyLearned (done[i].id, rel[i]);
    learnAllIds.clear();
}

void AutoDepthAudioProcessor::setDepthPan (float depth, float pan, int stage)
{
    auto* d = apvts.getParameter ("depth");
    auto* p = apvts.getParameter ("pan");
    if (stage == 0 || stage == -1) { d->beginChangeGesture(); p->beginChangeGesture(); }
    d->setValueNotifyingHost (d->convertTo0to1 (juce::jlimit (0.0f, 100.0f, depth)));
    p->setValueNotifyingHost (p->convertTo0to1 (juce::jlimit (-100.0f, 100.0f, pan * 100.0f)));
    if (stage == 2 || stage == -1) { d->endChangeGesture(); p->endChangeGesture(); }
    entry->depth.store (pDepth->load());
    entry->pan.store (pPan->load() / 100.0f);
}

void AutoDepthAudioProcessor::setKeepLevel (bool on)
{
    auto* k = apvts.getParameter ("keep");
    k->beginChangeGesture();
    k->setValueNotifyingHost (on ? 1.0f : 0.0f);
    k->endChangeGesture();
}

void AutoDepthAudioProcessor::setWide (bool on)
{
    auto* w = apvts.getParameter ("wide");
    w->beginChangeGesture();
    w->setValueNotifyingHost (on ? 1.0f : 0.0f);
    w->endChangeGesture();
    entry->wide.store (on);
}

void AutoDepthAudioProcessor::setMaster (bool m)
{
    master = m;
    masterAudio.store (m);
    entry->master.store (m);
    if (! m) engine.reset();
}

void AutoDepthAudioProcessor::setTrackName (const juce::String& n, bool fromUser)
{
    const auto t = n.trim().toUpperCase().substring (0, 24);
    if (t.isEmpty()) return;
    if (! fromUser && nameFromUser) return;   // a name you typed beats the host's
    name = t;
    if (fromUser) nameFromUser = true;
    adp::Registry::get().setName (entry->id, name);
}

void AutoDepthAudioProcessor::setColour (int c)
{
    colour = ((c % numColours) + numColours) % numColours;
    adp::Registry::get().setColour (entry->id, colour);
}

void AutoDepthAudioProcessor::updateTrackProperties (const TrackProperties& p)
{
    if (p.name.has_value() && p.name->isNotEmpty())
    {
        auto flag = alive;
        auto* self = this;
        const auto n = *p.name;
        juce::MessageManager::callAsync ([flag, self, n]
        {
            if (flag->load()) self->setTrackName (n, false);
        });
    }
}

void AutoDepthAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    state.setProperty ("mode", master ? "master" : "track", nullptr);
    state.setProperty ("name", name, nullptr);
    state.setProperty ("nameUser", nameFromUser, nullptr);
    state.setProperty ("colour", colour, nullptr);
    if (learned)
    {
        state.setProperty ("learned", true, nullptr);
        state.setProperty ("learnedDepth", learnedDepth, nullptr);
        state.setProperty ("learnedPan", learnedPan, nullptr);
        state.setProperty ("heardAir", heard.airDb, nullptr);
        state.setProperty ("heardPresence", heard.presenceDb, nullptr);
        state.setProperty ("heardCrest", heard.crestDb, nullptr);
        state.setProperty ("heardRise", heard.riseMs, nullptr);
        state.setProperty ("heardGap", heard.gapDb, nullptr);
        state.setProperty ("heardWidth", heard.widthDb, nullptr);
        state.setProperty ("heardLevel", heard.levelDb, nullptr);
        state.setProperty ("heardDepth", heard.depth, nullptr);
    }
    if (auto xml = state.createXml()) copyXmlToBinary (*xml, destData);
}

void AutoDepthAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary (data, sizeInBytes))
        if (xml->hasTagName (apvts.state.getType()))
        {
            auto t = juce::ValueTree::fromXml (*xml);
            apvts.replaceState (t);
            setMaster (t.getProperty ("mode", "track").toString() == "master");
            nameFromUser = false;
            const auto n = t.getProperty ("name", "TRACK").toString();
            name = n;
            nameFromUser = (bool) t.getProperty ("nameUser", false);
            adp::Registry::get().setName (entry->id, name);
            setColour ((int) t.getProperty ("colour", colour));
            learned = (bool) t.getProperty ("learned", false);   // songs from before LEARN: not learned (old AS IS)
            heard = {};
            learnedDepth = adp::asIsDepth; learnedPan = 0;
            if (learned)
            {
                learnedDepth = (float) t.getProperty ("learnedDepth", adp::asIsDepth);
                learnedPan = (float) t.getProperty ("learnedPan", 0.0f);
                heard.airDb = (float) t.getProperty ("heardAir", 0.0f);
                heard.presenceDb = (float) t.getProperty ("heardPresence", 0.0f);
                heard.crestDb = (float) t.getProperty ("heardCrest", 0.0f);
                heard.riseMs = (float) t.getProperty ("heardRise", -1.0f);
                heard.gapDb = (float) t.getProperty ("heardGap", 0.0f);
                heard.widthDb = (float) t.getProperty ("heardWidth", -100.0f);
                heard.levelDb = (float) t.getProperty ("heardLevel", -100.0f);
                adp::scoreHeard (heard);
                heard.depth = (float) t.getProperty ("heardDepth", heard.depth);
            }
            learnedDepthAudio.store (learnedDepth);
            learnedAudio.store (learned);
            publishLearn();
            entry->depth.store (pDepth->load());
            entry->pan.store (pPan->load() / 100.0f);
        }
}

juce::AudioProcessorEditor* AutoDepthAudioProcessor::createEditor() { return new AutoDepthAudioProcessorEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new AutoDepthAudioProcessor(); }
