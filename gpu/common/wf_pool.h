// A reserved slot has the same integer index as a SLiM mutation. The
// GPU sees just its two effects and position. The single-source loop
// already knows the chromosome, subpopulation and dominance coefficients.
#pragma once
class MutationType;
struct WFPool {
    enum State { Fresh, Live, Tracked };
    struct Event {
        MutationType *type;
        int64_t key;
        int position, tick;
        float effect;
        State state;
    };
    std::vector<Event> entries;
    std::vector<int> live, unused;
    struct Row { int id, node, previous; };
    std::vector<Row> pending;
    std::function<void(bool)> write;
    void publish(bool liveOnly=false) {
        if (!pending.empty()) {
            write(liveOnly);
            pending.clear();
        }
    }
    std::function<void()> restore;
    bool active() const { return bool(restore); }
    bool reserved(int id) const { return active() && entries[id].type; }
    void recycle(int id) {
        entries[id].type = nullptr;
        unused.push_back(id);
    }
    void finish() {
        if (!active()) return;
        publish();
        restore();
        write = nullptr;
        restore = nullptr;
        entries.clear();
        unused.clear();
        live.clear();
    }
};
inline WFPool &wfPool() { static WFPool pool; return pool; }
