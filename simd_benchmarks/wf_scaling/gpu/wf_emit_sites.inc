// The device orders by position, with discarded mutations at the end.
// Within one original site, reproduce cmp_mutation using the input nodes
// (all mutation parents are null, hence all descendant counts are zero).
TreeClock emitClock("site_emit");
auto precedes = [&](int a, int b) {
    if (mutations.time[a] != mutations.time[b]) return mutations.time[a] > mutations.time[b];
    int x = mutations.node[a], y = mutations.node[b];
    // In chronological WF order, node ID alone breaks the tie.
    if (nodeTimes && nodeTimes[x] != nodeTimes[y]) return nodeTimes[x] > nodeTimes[y];
    return x != y ? x < y : a < b;
};
static std::vector<char> states;
static std::vector<double> times;
states.clear();
times.clear();
int kept = 0;
while (kept < int(siteOrder.size()) && mapped[siteOrder[kept]].node >= 0) {
    int first = kept++;
    auto site = mutations.site[siteOrder[first]];
    while (kept < int(siteOrder.size()) && mapped[siteOrder[kept]].node >= 0 &&
           mutations.site[siteOrder[kept]] == site) ++kept;
    if (kept > first+1)
        std::sort(siteOrder.begin()+first,siteOrder.begin()+kept,precedes);
}
// Only variable-length states and times need scratch space. The mapped
// array owns the surviving positions and node IDs. Empty metadata and
// ancestral-state offsets remain valid when truncating the tables.
states.reserve(mutations.derived_state_length);
times.reserve(kept);
int unique = 0, last = -1;
for (int i=0; i<kept; ++i) {
    int k = siteOrder[i];
    auto row = mapped[k];
    if (last != row.position) sites.position[unique++] = last = row.position;
    mutations.site[i] = unique-1;
    mutations.node[i] = row.node;
    times.push_back(mutations.time[k]);
    auto start = mutations.derived_state_offset[k], stop = mutations.derived_state_offset[k+1];
    if (stop > start) states.insert(states.end(),mutations.derived_state+start,mutations.derived_state+stop);
}
tsk_size_t offset = 0;
static std::vector<tsk_size_t> stateOffsets;
stateOffsets.resize(kept+1);
for (int i=0; i<kept; ++i) {
    int k = siteOrder[i];
    offset += mutations.derived_state_offset[k+1]-mutations.derived_state_offset[k];
    stateOffsets[i+1] = offset;
}
std::copy(stateOffsets.begin(),stateOffsets.end(),mutations.derived_state_offset);
std::copy(times.begin(),times.end(),mutations.time);
if (!states.empty()) std::memcpy(mutations.derived_state,states.data(),states.size());
err = tsk_site_table_truncate(&sites,unique);
if (err < 0) handle_error("site truncate",err);
err = tsk_mutation_table_truncate(&mutations,kept);
if (err < 0) handle_error("mutation truncate",err);
