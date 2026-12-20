#pragma once
// Every AutoDepth in the same host process signs in here, so a MASTER AutoDepth can show them all in one room
// and move them. Lives as long as the plugin binary is loaded (one per process).
//   Audio thread: only writes atomics in its own Entry (level, depth, pan). Never takes the lock.
//   Message thread: sign in/out, names, colours, snapshots, moves - all under one CriticalSection.
// Limit: instances in different processes can't see each other (a host that runs some plugins in a separate
// process, e.g. Logic's per-plugin "Run in dedicated process" or Rosetta, or bridged plugins).

#include <juce_core/juce_core.h>
#include <juce_events/juce_events.h>
#include <atomic>
#include <memory>
#include <vector>
#include <functional>
#include <algorithm>

namespace adp
{
struct Entry
{
    int id = 0;
    std::atomic<float> depth { 25.0f }, pan { 0.0f }, level { 0.0f };
    std::atomic<bool> master { false }, wide { false };
    // LEARN (written on the message thread by the owner)
    std::atomic<bool> learning { false }, learned { false };
    std::atomic<float> learnProgress { 0.0f }, heardDepth { 25.0f }, learnedDepth { 25.0f }, learnedPan { 0.0f }, levelDb { -100.0f };
    std::atomic<int> learnRound { 0 }, learnedRound { 0 };
    juce::String name;       // registry lock
    int colour = 0;          // registry lock
};

// What a processor offers the registry (message thread, called with the registry lock held).
struct Movable
{
    virtual ~Movable() = default;
    virtual void moveFromMaster (float depth, float pan, int gestureStage) = 0;   // 0 start, 1 move, 2 end
    virtual void startLearn (int /*round*/) {}                                     // LEARN ALL from a MASTER
    virtual void stopLearn() {}
    virtual void applyLearned (float /*depth*/) {}                                 // MASTER: this is where you sit, ranked with the others
};

class Registry
{
public:
    static Registry& get()
    {
        static Registry r;
        return r;
    }

    std::shared_ptr<Entry> signIn (Movable* owner, int colour)
    {
        const juce::ScopedLock sl (lock);
        auto e = std::make_shared<Entry>();
        e->id = nextId++;
        e->colour = colour;
        items.push_back ({ e, owner });
        ++version;
        return e;
    }

    void signOut (int id)
    {
        const juce::ScopedLock sl (lock);
        items.erase (std::remove_if (items.begin(), items.end(), [id] (const Item& it) { return it.entry->id == id; }), items.end());
        ++version;
    }

    void setName (int id, const juce::String& n)
    {
        const juce::ScopedLock sl (lock);
        for (auto& it : items) if (it.entry->id == id && it.entry->name != n) { it.entry->name = n; ++version; }
    }
    void setColour (int id, int c)
    {
        const juce::ScopedLock sl (lock);
        for (auto& it : items) if (it.entry->id == id && it.entry->colour != c) { it.entry->colour = c; ++version; }
    }

    struct Info
    {
        int id; float depth, pan, level; juce::String name; int colour; bool master; bool wide = false;
        bool learning = false, learned = false; float progress = 0, heardDepth = 25, learnedDepth = 25, learnedPan = 0, levelDb = -100;
        int learnRound = 0, learnedRound = 0;
    };
    std::vector<Info> snapshot() const
    {
        const juce::ScopedLock sl (lock);
        std::vector<Info> v;
        v.reserve (items.size());
        for (auto& it : items)
        {
            const auto& e = *it.entry;
            Info i { e.id, e.depth.load(), e.pan.load(), e.level.load(), e.name, e.colour, e.master.load(), e.wide.load() };
            i.learning = e.learning.load(); i.learned = e.learned.load(); i.progress = e.learnProgress.load();
            i.heardDepth = e.heardDepth.load(); i.learnedDepth = e.learnedDepth.load(); i.learnedPan = e.learnedPan.load();
            i.levelDb = e.levelDb.load(); i.learnRound = e.learnRound.load(); i.learnedRound = e.learnedRound.load();
            v.push_back (i);
        }
        return v;
    }

    // Move another instance (from a MASTER). False if it has gone (deleted mid-drag): nothing happens.
    bool move (int id, float depth, float pan, int gestureStage)
    {
        const juce::ScopedLock sl (lock);
        for (auto& it : items)
            if (it.entry->id == id && ! it.entry->master.load() && it.owner != nullptr)
            {
                it.owner->moveFromMaster (depth, pan, gestureStage);
                return true;
            }
        return false;
    }

    // LEARN ALL: every track AutoDepth starts listening. Returns the ids taking part.
    std::vector<int> learnAll (int round)
    {
        const juce::ScopedLock sl (lock);
        std::vector<int> ids;
        for (auto& it : items)
            if (! it.entry->master.load() && it.owner != nullptr) { it.owner->startLearn (round); ids.push_back (it.entry->id); }
        return ids;
    }
    void stopLearning (const std::vector<int>& ids)
    {
        const juce::ScopedLock sl (lock);
        for (auto& it : items)
            if (it.owner != nullptr && std::find (ids.begin(), ids.end(), it.entry->id) != ids.end()) it.owner->stopLearn();
    }
    bool applyLearned (int id, float depth)
    {
        const juce::ScopedLock sl (lock);
        for (auto& it : items)
            if (it.entry->id == id && ! it.entry->master.load() && it.owner != nullptr) { it.owner->applyLearned (depth); return true; }
        return false;
    }

    int count() const { const juce::ScopedLock sl (lock); return (int) items.size(); }
    int getVersion() const { return version.load(); }

private:
    Registry() = default;
    struct Item { std::shared_ptr<Entry> entry; Movable* owner; };
    juce::CriticalSection lock;
    std::vector<Item> items;
    int nextId = 1;
    std::atomic<int> version { 0 };
};
} // namespace adp
