// Match tracked SLiM mutation IDs against the complete surviving derived
// states, including inherited stacks. A duplicate tracker requires SLiM's
// original de-duplication pass. No mutation objects move to the device.
namespace wf_records {
using Key = unsigned long long;
struct Tracking {
    GPUArray<Key> table, ids, derived;
    GPUArray<int> index, keep;
};
__device__ int slot(Key id,int mask) {
    return int((id^(id>>32))*0x9e3779b9ULL)&mask;
}
__global__ void indexTracked(const Key *ids,int n,Key *table,int mask,int *index,int *keep) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Key key = ids[i];
    for (int j=slot(key,mask);;j=(j+1)&mask) {
        Key old = atomicCAS(table+j,~0ULL,key);
        if (old==~0ULL) { index[j] = i; return; }
        if (old==key) { atomicExch(keep+n,1); return; }
    }
}
__global__ void markTracked(const Key *derived,int count,const Key *table,int mask,const int *index,int *keep) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Key key = derived[i];
    for (int j=slot(key,mask);table[j]!=~0ULL;j=(j+1)&mask) {
        if (table[j]==key) {
            atomicExch(keep+index[j],1);
            return;
        }
    }
}
}
bool wfMarkTracked(int size,const int64_t *ids,int count,const char *derived,int *keep) {
    using namespace wf_records;
    static Tracking t;
    int slots = 1;
    while (slots<2*size) slots *= 2;
    t.table.reserve(slots);
    t.index.reserve(slots);
    t.keep.reserve(size+1);
    t.ids.upload(reinterpret_cast<const Key *>(ids),size);
    t.derived.upload(reinterpret_cast<const Key *>(derived),count);
    check(cudaMemsetAsync(t.table.data,0xff,slots*sizeof(Key)));
    check(cudaMemsetAsync(t.keep.data,0,(size+1)*sizeof(int)));
    indexTracked<<<(size+255)/256,256>>>(t.ids.data,size,t.table.data,slots-1,t.index.data,t.keep.data);
    if (count) markTracked<<<(count+255)/256,256>>>(t.derived.data,count,t.table.data,slots-1,t.index.data,t.keep.data);
    check(cudaGetLastError());
    check(cudaMemcpy(keep,t.keep.data,(size+1)*sizeof(int),cudaMemcpyDeviceToHost));
    return !keep[size];
}
