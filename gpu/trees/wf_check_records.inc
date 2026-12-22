// CPU reference for one resident window. Use SLiM's original tskit flags,
// then apply its stable node filtering and map every surviving reference.
if (recorded.active()) recorded.restore();
int rc = tsk_table_collection_copy(&tables,&reference,0);
if (rc<0) handle_error("copy resident WF reference",rc);
std::swap(reference,tables);
// Include even lost mutations in the independent tskit calculation.
if (!wfPool().pending.empty()) wfPool().write(false);
win.write(true);
std::swap(reference,tables);
rc = tsk_table_collection_sort(&reference,nullptr,0);
if (rc<0) handle_error("sort resident WF reference",rc);
rc = tsk_table_collection_deduplicate_sites(&reference,0);
if (rc<0) handle_error("deduplicate resident WF sites",rc);
int n = int(reference.nodes.num_rows);
std::vector<tsk_id_t> samples(wfHaplosomes()), index(n);
for (int i=0;i<wfHaplosomes();++i) samples[i] = n-wfHaplosomes()+i;
bool coalescentOnly = retain_coalescent_only_;
#include "gpu/trees/check_samples.inc"
