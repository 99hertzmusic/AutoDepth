#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
#include "DepthEngine.h"
#include "Registry.h"
#include "Learner.h"
#include "Ranking.h"
#include "Licence/Licence.h"

namespace adp
{
inline constexpr const char* licenceProduct = "autodepth";
inline constexpr const char* buyUrl = "https://99hertz.com/autodepth?utm_source=plugin&utm_medium=autodepth&utm_campaign=upgrade";
}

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

    // LEARN (message thread): listen to the track (audio untouched) and show where it already sits.
    void  startLearn (int round = 0) override;
    void  stopLearn() override;
    void  applyLearned (float depth) override;      // MASTER ranked it: this is the new AS IS spot
    bool  isLearning() const       { return learner.isLearning(); }
    float getLearnProgress() const { return learner.getProgress(); }
    bool  hasLearned() const       { return learned; }
    float getLearnedDepth() const  { return learnedDepth; }      // the room spot that is AS IS
    float getLearnedPan() const    { return learnedPan; }
    const adp::Heard& getHeard() const { return heard; }
    float effectiveDepth() const
    {
        const float e = adp::effectiveDepth (getDepth(), learned, learnedDepth);
        return learned && std::abs (e - adp::asIsDepth) < 0.05f ? adp::asIsDepth : e;
    }
    juce::String zoneFor (float roomDepth) const;   // "AS IS" at the learned spot, else where it sits

    // MASTER: LEARN ALL
    void  learnAll();
    void  stopLearnAll();                            // finish with the tracks that are done
    bool  isLearningAll() const { return ! learnAllIds.empty(); }
    struct AllStatus { int total = 0, done = 0; float progress = 0; };
    AllStatus learnAllStatus() const;
    void  finishLearnAll();

    static constexpr int numColours = 8;

    // ── Licence ── free: TRACK (every track's own room). Upgrade (or 7-day trial): MASTER, the room that moves every track.
    hz::Licence licence { adp::licenceProduct };
    hz::LicenceInfo licenceInfo;                 // message thread
    std::atomic<bool> upgraded { false };
    std::atomic<int> licenceVersion { 0 };
    void setLicenceInfo (const hz::LicenceInfo& i) { licenceInfo = i; upgraded.store (i.unlocked()); ++licenceVersion; }
    std::unique_ptr<hz::LicenceWatcher> licenceWatcher;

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
    adp::Learner learner;
    bool learned = false, learnPending = false;
    float learnedDepth = adp::asIsDepth, learnedPan = 0;
    adp::Heard heard;
    std::atomic<bool> learnedAudio { false };   // audio thread: bit-exact at the learned spot
    std::atomic<float> learnedDepthAudio { adp::asIsDepth };
    juce::AudioBuffer<float> dryCopy;            // sized in prepareToPlay
    int learnRoundNow = 0;
    std::vector<int> learnAllIds;
    int learnAllRound = 0;
    void publishLearn();
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AutoDepthAudioProcessor)
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>> (true); // message thread only
};
