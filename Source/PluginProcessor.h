#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
#include "DepthEngine.h"
#include "Registry.h"

// AutoDepth: put a track in front of or behind the others.
//  TRACK (default): drag the sound in the room. DEPTH moves every distance cue at once (see DepthEngine.h).
//  MASTER (on the master bus): passes audio through untouched and shows every AutoDepth in one room;
//  drag a dot to move that track's own AutoDepth.
class AutoDepthAudioProcessor : public juce::AudioProcessor, public adp::Movable, private juce::Timer
{
public:
    AutoDepthAudioProcessor();
    ~AutoDepthAudioProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    void reset() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "AutoDepth"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 1.5; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;
    void updateTrackProperties (const TrackProperties& properties) override;

    juce::AudioProcessorValueTreeState apvts;

    // message thread
    float getDepth() const { return pDepth->load(); }
    float getPan() const   { return pPan->load() / 100.0f; }
    bool  getKeepLevel() const { return pKeep->load() > 0.5f; }
    void  setDepthPan (float depth, float pan, int gestureStage);   // 0 start, 1 move, 2 end (or -1: one complete change)
    void  setKeepLevel (bool on);
    bool  getWide() const { return pWide->load() > 0.5f; }
    void  setWide (bool on);
    bool  isMaster() const { return master; }
    void  setMaster (bool m);
    juce::String getTrackName() const { return name; }
    void  setTrackName (const juce::String& n, bool fromUser);
    int   getColour() const { return colour; }
    void  setColour (int c);
    int   getId() const { return entry->id; }
    float getLevel() const { return entry->level.load(); }

    void moveFromMaster (float depth, float pan, int gestureStage) override { setDepthPan (depth, pan, gestureStage); }

    static constexpr int numColours = 8;

private:
    void timerCallback() override;
    juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    std::atomic<float>* pDepth = nullptr;
    std::atomic<float>* pPan = nullptr;
    std::atomic<float>* pKeep = nullptr;
    std::atomic<float>* pWide = nullptr;
    adp::Engine engine;
    std::shared_ptr<adp::Entry> entry;
    std::atomic<bool> masterAudio { false };
    bool master = false, nameFromUser = false;
    juce::String name { "TRACK" };
    int colour = 0;
    float levelSmooth = 0;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AutoDepthAudioProcessor)
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>> (true); // message thread only
};
