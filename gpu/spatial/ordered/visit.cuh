// Both SLiM's evaluate() snapshot (xyz triples) and the resident
// population (double2) use the same implicit tree of upper medians.
#pragma once
namespace ordered {
__device__ inline double2 point(const double2 *xy, int i) { return xy[i]; }
__device__ inline double2 point(const double *xyz, int i) { return {xyz[3*i],xyz[3*i+1]}; }

// Each thread walks exactly the same near branch, then far branch,
// as BuildSV_Distances_2. An end point equal to the split goes right.
template<class Position, class Visitor>
__device__ void visit(const Position *xy,const int *order,int start,int count,
                      double squared,int i,Visitor &visitor) {
    if (!count) return;
    auto p=point(xy,i);
    int2 stack[31];
    int k=0,lo=0,hi=count,axis=0;
    while (true) {
        int mid=lo+(hi-lo)/2;
        int j=start+order[mid];
        auto q=point(xy,j);
        double x=__dsub_rn(q.x,p.x), y=__dsub_rn(q.y,p.y);
        double x2=__dmul_rn(x,x), y2=__dmul_rn(y,y);
        double dist=__dadd_rn(x2,y2);
        if (j!=i && dist<=squared && visitor(j,dist)) return;
        bool left=(axis ? y : x)>0.;
        int a=left ? mid+1 : lo,b=left ? hi : mid;
        bool far=a<b && !((axis ? y2 : x2)>squared);
        lo=left ? lo : mid+1;
        hi=left ? mid : hi;
        axis^=1;
        if (lo<hi) {
            if (far) stack[k++]=make_int2(a,(b<<1)|axis);
        } else if (far) {lo=a; hi=b;}
        else if (k) {
            int2 range=stack[--k];
            lo=range.x; hi=range.y>>1; axis=range.y&1;
        } else break;
    }
}
}
