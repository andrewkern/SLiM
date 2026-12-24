// One constant Poisson fecundity, one constant-rate recombination map.
// The schedule is speculative until both streams have been accounted for.
#pragma once
namespace ordered {
void displaced(int n);
const unsigned char *readEligible(int n);
}
namespace spatial {
struct Proposal { double x,y; int end; double level; };
struct MovementPlan {
    ParentSeed seed;
    Surface surface;
    double sd,velocity,maximum;
    int children,females;
    Partition older;
    int trialOffset;
    static int budget(int children,int adults,double perChild) {
        return int(std::min(1000001.,children*(perChild*1.2+1.)+adults*5.+512.));
    }
    int size() const { return children+older.size(); }
};
int sampleNearby(const MovementPlan &p,int budget,const unsigned char *map,int &childDraws);
const Proposal *nearbyProposals(ParentSeed seed,int n,double sigma,double maximum);
struct Displacement { double x; int end; };
int deviations(ParentSeed seed,int needed,double sigma,Bounds box,const Displacement **values);
struct BroodSeed {
    static constexpr int limit=96;
    ParentSeed seed;
    uint64_t bits,shuffle,scale;
    int n,females,length,receiving;
    bool segments;
    int movers;
    double perChild,radius2;
    double fecundity,zeroBirths,crossovers,cdf[limit];
    bool perFamily() const { return receiving<16384 && fecundity>=1.; }
};
struct BroodResult {
    Birth *children;
    int births,cuts,draws,shuffles,refill,remaining,trialOffset;
};
void receiveBirths(int count);
void prefetchBroods(const BroodSeed &seed,bool reuse);
BroodResult prepareBroods(const BroodSeed &seed,const int *original,bool reuse);
}
