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
}

AutoDepthAudioProcessor::~AutoDepthAudioProcessor()
{
    alive->store (false);
    stopTimer();
    adp::Registry::get().signOut (entry->id);
}

juce::AudioProcessorValueTreeState::ParameterLayout AutoDepthAudioProcessor::createParameterLayout()
{
    using namespace juce;
    AudioProcessorValueTreeState::ParameterLayout l;
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { "depth", 1 }, "Depth",
        NormalisableRange<float> (0.0f, 100.0f, 0.01f), adp::asIsDepth,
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
    engine.setTarget (pDepth->load(), pPan->load() / 100.0f, pKeep->load() > 0.5f, pWide->load() > 0.5f);
    engine.prepare (sampleRate, samplesPerBlock);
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

    if (! masterAudio.load())
    {
        engine.setTarget (depth, pan, pKeep->load() > 0.5f, pWide->load() > 0.5f);
        engine.process (buffer.getWritePointer (0), outCh > 1 ? buffer.getWritePointer (1) : nullptr, n);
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
            entry->depth.store (pDepth->load());
            entry->pan.store (pPan->load() / 100.0f);
        }
}

juce::AudioProcessorEditor* AutoDepthAudioProcessor::createEditor() { return new AutoDepthAudioProcessorEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new AutoDepthAudioProcessor(); }
