// A reserved slot has the same integer index as a SLiM mutation. The
// GPU sees just its two effects and position. Store the original source
// on the host even when its offspring migrate to another subpopulation.
#pragma once
class MutationType;
struct WFPool {
    enum State : uint8_t { Empty, Fresh, Live, Tracked };
    struct Event {
        MutationType *type;
        int64_t key;
        int position, tick, origin;
        float effect;
    };
    std::vector<Event> entries;
    // Registry removal and tree sweeps touch millions of slot states
    // in swap/pop order. Keep these dense and separate from the DFE data.
    std::vector<State> slots;
    void resize(size_t n) {
        entries.resize(n);
        slots.resize(n);
    }
    std::vector<int> live, unused;
    struct Row { int id, node, previous; };
    std::vector<Row> pending;
    // A rare stack with more than one inherited allele has a separate
    // count followed by its keys, in the same order as pending rows.
    static constexpr int stacked=-2;
    std::vector<int64_t> inherited;
    std::function<void(bool)> write;
    void publish(bool liveOnly=false) {
        if (!pending.empty()) {
            write(liveOnly);
            pending.clear();
            inherited.clear();
        }
    }
    std::function<void()> restore;
    bool active() const { return bool(restore); }
    bool reserved(int id) const { return active() && slots[id]!=Empty; }
    void recycle(int id) {
        slots[id] = Empty;
        unused.push_back(id);
    }
    void finish() {
        if (!active()) return;
        publish();
        restore();
        write = nullptr;
        restore = nullptr;
        entries.clear();
        slots.clear();
        unused.clear();
        live.clear();
    }
};
inline WFPool &wfPool() { static WFPool pool; return pool; }
