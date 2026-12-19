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

namespace adp
{
struct Entry
{
    int id = 0;
    std::atomic<float> depth { 25.0f }, pan { 0.0f }, level { 0.0f };
    std::atomic<bool> master { false }, wide { false };
    juce::String name;       // registry lock
    int colour = 0;          // registry lock
};

// What a processor offers the registry (message thread, called with the registry lock held).
struct Movable
{
    virtual ~Movable() = default;
    virtual void moveFromMaster (float depth, float pan, int gestureStage) = 0;   // 0 start, 1 move, 2 end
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

    struct Info { int id; float depth, pan, level; juce::String name; int colour; bool master; bool wide = false; };
    std::vector<Info> snapshot() const
    {
        const juce::ScopedLock sl (lock);
        std::vector<Info> v;
        v.reserve (items.size());
        for (auto& it : items)
            v.push_back ({ it.entry->id, it.entry->depth.load(), it.entry->pan.load(), it.entry->level.load(),
                           it.entry->name, it.entry->colour, it.entry->master.load(), it.entry->wide.load() });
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
