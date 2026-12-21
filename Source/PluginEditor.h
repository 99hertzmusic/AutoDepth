#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <map>
#include "PluginProcessor.h"
#include "UI/Widgets.h"

namespace hzui { class HardwareLookAndFeel; }

// The room: a stage in perspective, you (the listener) at the front. Every AutoDepth is a glowing sound in it.
// TRACK: this track is bright and draggable, the others are dim ghosts. MASTER: every track is draggable.
class RoomDisplay : public juce::Component
{
public:
    explicit RoomDisplay (AutoDepthAudioProcessor& p) : proc (p) {}
    void paint (juce::Graphics&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;
    void tick();                                   // 30 Hz: ease the shown positions, read the registry

    // geometry (public for tests)
    juce::Point<float> toScreen (float pan, float depth) const;
    std::pair<float, float> fromScreen (juce::Point<float> pt) const;   // -> pan -1..1, depth 0..100
    float scaleAt (float depth) const;
    int selectedId = -1;                           // MASTER: the dot last touched
    bool showBefore = false;                       // MASTER: BEFORE (where they sat when learned) or NOW
    juce::String bunching;                         // MASTER: "5 TRACKS AT THE SAME DEPTH: ..." (empty if spread out)
    std::function<void()> onSelectionChanged;
    std::function<bool()> masterLocked;            // MASTER moves are part of the upgrade
    std::function<void()> onLockedClick;

private:
    struct Shown { float pan = 0, depth = 25, level = 0, wide = 0, progress = 0, learnedDepth = 25, learnedPan = 0, midDb = 0, sideDb = 0;
                   juce::String name; int colour = 0; bool alive = true, learning = false, learned = false; };
    void paintRoom (juce::Graphics&, juce::Rectangle<float>);
    struct Label { juce::String text; juce::Point<float> at; float r = 0, fs = 12; juce::Colour colour; int priority = 0; };
    Label paintSound (juce::Graphics&, const Shown&, bool mine, bool dim, bool selected);
    void paintLabels (juce::Graphics&, std::vector<Label>&);
    void paintYouAreHere (juce::Graphics&, std::vector<Label>&);
    juce::Rectangle<float> roomArea() const { return getLocalBounds().toFloat().reduced (18.0f, 16.0f); }
    AutoDepthAudioProcessor& proc;
    std::map<int, Shown> shown;
    int draggingId = -1;
    bool draggingOwn = false;
};

class SwatchButton : public juce::Button
{
public:
    SwatchButton() : juce::Button ("colour") {}
    juce::Colour colour;
    bool current = false;
    void paintButton (juce::Graphics&, bool over, bool down) override;
};

class AutoDepthAudioProcessorEditor : public juce::AudioProcessorEditor, public juce::Timer
{
public:
    explicit AutoDepthAudioProcessorEditor (AutoDepthAudioProcessor&);
    ~AutoDepthAudioProcessorEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;
    void timerCallback() override;
    RoomDisplay& getRoom() { return room; }
    void openPro (const juce::String& reason) { proPanel.show (reason); }

private:
    void step (float delta);
    void refreshKeys();
    void startRename();
    void finishRename (bool keep);
    void updateLicenceButton();
    bool masterLocked() const { return ! proc.upgraded.load(); }
    AutoDepthAudioProcessor& proc;
    std::unique_ptr<hzui::HardwareLookAndFeel> laf;
    juce::TooltipWindow tooltips { this, 600 };
    RoomDisplay room;
    juce::TextButton trackKey { "TRACK" }, masterKey { "MASTER" }, closerKey { "CLOSER" }, furtherKey { "FURTHER" },
                     keepKey { "KEEP LEVEL" }, wideKey { "WIDE" }, renameKey { "RENAME" }, centreKey { "CENTRE" },
                     learnKey { "LEARN" }, beforeKey { "BEFORE" }, nowKey { "NOW" };
    std::array<SwatchButton, AutoDepthAudioProcessor::numColours> swatches;
    juce::TextEditor nameBox;
    juce::TextButton licenceButton;
    hzui::ProPanel proPanel;
    int seenLicenceVersion = -1;
    juce::Image background;
    juce::Rectangle<int> ledArea, nameArea, swatchArea;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AutoDepthAudioProcessorEditor)
};

namespace adp
{
juce::Colour soundColour (int index);
juce::String zoneName (float depth);
}
