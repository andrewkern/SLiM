// Transfer format for an interval with overlapping generations.
#pragma once
#include "gpu/common/batch.h"
#include "gpu/spatial/spatial_mates.h"
#include "gpu/common/tree_transfer.h"
#include <vector>
namespace spatial {
int integralSide();
struct Point { double x, y; };
struct Member {
    // A negative original denotes a birth since the last upload.
    static constexpr int Newborn = -1, Son = -2;
    double phenotype, fitness;
    int birth, original;
    float meanParentAge;
    int node;
};
struct Family {
    int64_t id, mother, father, grandparents[4];
    int offspring;
};
struct History {
    int nodes, edges, length, deme;
    WFGeneration generation;
    bool mutations,complete;
};
struct Birth {
    double dx, dy; // periodic normal deviates, or absolute coordinates for bounded births
    int first, second; // parental haplosome indices, including the strand
    bool male;
};
// Low bits of WFCandidate::type reflect both possible uses of the
// same draw. The upper bits are a one-based mutation-type index.
enum Candidate { Change = 1, Slow = 2, Accepted = 4, Retried = 8, TypeShift = 4 };
struct CandidatePage {
    static constexpr int capacity = 80;
    int count;
    WFCandidate events[capacity];
};
struct Shift {
    // A complemented index marks a displacement replayed by GSL.
    int at, extra;
    double gaussian;
};
struct ScheduleDraws {
    ParentSeed seed;
    uint64_t bits;
    int remaining, changes;
    double sigma, sonSigma;
};
// Host bindings for a pair of bounded, Gaussian interactions. Only
// numeric fields are copied to the device. The native builder is called
// on a snapshot when an axis contains equal coordinates.
struct Partition {
    int females,males;
    int size() const { return females+males; }
};
struct Ages {
    Partition mature,older; // age >= threshold, age > threshold
};
// The original upper limits matter at floating-point boundaries. Do
// not reconstruct them by adding the rounded extent to the origin.
struct Bounds {
    double x0,y0,x1,y1,width,height;
#ifdef __CUDACC__
    __host__ __device__
#endif
    bool contains(double x,double y) const {
        return x>=x0 && x<=x1 && y>=y0 && y<=y1;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static double reflect(double x,double lo,double hi) {
        while (x<lo || x>hi) x=x<lo ? lo+(lo-x) : hi-(x-hi);
        return x;
    }
};
struct Weighted {
    struct Kernel { double radius, squared; float twiceVariance; };
    Kernel mating, competition;
    Bounds bounds;
    double rho, movement;
    int maturation;
    Partition reproducing;
    bool deferParents;
    const double *integral;
    int side;
    InteractionType *exerters, *neighbors;
    void (*build)(InteractionType *,const Point *,int,int *);
};
struct Surface {
    int cols,rows;
    bool interpolate;
    Bounds bounds;
    double increment,low,high,fluctuation;
    double correction,juvenile,adult;
    int maturation;
    int count() const { return cols*rows; }
};
void uploadSurface(const double *values,int length);
void uploadLevels(const double *values,int count,const unsigned char *categories,int length);
void downloadSurface(double *values,int length);
struct Demography {
    int tick, adults, births;
    double capacity, area;
    SpatialGridInfo grid;
    ParentSeed seed;
    History history;
    ScheduleDraws draws;
    bool deviceOrder, allowSubstitutions;
    bool weighted,prepared,observe;
    int locus;
    Surface surface;
};
struct Summary {
    int survivors, draws, wrapped, fixed;
    int candidateFemales, females, ambiguous, copies;
    unsigned long long totalAge,totalOffspring;
    int habitat,oldestBirth;
    Ages ages;
    WFTotals arena;
};
struct Arrival {
    Point point;
    Member member;
    WFRun copies[2];
};
struct Result {
    Summary summary;
    const uint32_t *removed, *fixed;
    const WFStack *stacks;
};

Arrival *arrivalBuffer(int n);
void upload(int n, int used, int longest, const int *raw, const int *selected,
            int slots, const Entry *entries);
bool compactRuns(int size,int &used);
void importTrees(const History &h, const WFRecordedNode *nodes, const WFEdge *edges, int n, const Family *families);
void readStack(int offset, int count, int *ids);
void readFamilies(int n, Family *families);
void readDeceased(int n,int *offspring);
const unsigned char *alleleDosage(int n);
// Live rows and node columns share a staging allocation. For an output
// the host supplies owned edge columns and indexes for transfer to tskit.
struct LiveRow {
    Point point;
    double phenotype;
    int64_t id, mother, father;
    int original, birth, node, motherRow, fatherRow;
};
struct TableColumns {
    uint32_t *flags;
    double *time, *left, *right;
    int *population, *parent, *child, *insertion, *removal;
    char *metadata;
    uint64_t *offset;
    LiveRow *live;
};
TableColumns readTables(const History &h,int live,bool sorted,bool raw,TableColumns target,
                        slim_gpu::TreeTransfer *transfer);
bool reduceTrees(History &h, int n, int mutations, WFMutation *sites, int *order);
const GPUNeighbors *mates(int n, const SpatialGridInfo &grid);
GPUNeighbors *tieSnapshot(int n, Point *points);
Birth *birthBuffer(int size);
Point *adultPoints(int n);
enum class DensityRead { Bounds, Current, Previous };
const double *juvenileDensities(int n,int females,Ages ages,DensityRead read);
const unsigned char *mateAvailability(const Weighted &w,int n,int females,bool moved);
double *targetBuffer(int n);
struct ShuffleResult { int draws, births, ties; };
void queueShuffle(int n,uint64_t seed,const int *original,bool reuse,const GPUNeighbors *initial,
                  const SpatialGridInfo &grid,int pages,ParentSeed start,const WFSingle &model);
ShuffleResult finishShuffle(const CandidatePage *&events);
void readOrder(int n,int *destination);
const CandidatePage *lookahead(int pages,ParentSeed seed,const WFSingle &model);
Result evolve(const Demography &step, int slots, const int *registry, int registered,
              const WFEdit *edits, int changes, const int *cuts, int breaks,
              const WFNew *added, int mutations, const Shift *shifts);
enum class Column { Positions, Age, Fitness, Individuals, Haplosomes,
                    Mutations, MutationIDs, Counts, Effects, AgeLocations };
struct Census { int newborns, oldest; };
struct Allele {
    int64_t id;
    int slot, type, position, deme, tick;
    float effect, dominance, hemizygous;
};
Census census(int size,int tick);
bool indexAlleles(int size,int slots,int count,const Allele *rows);
struct ReadColumn {
    Column what;
    int length, digits;
    bool newline;
    size_t position; // offset among the non-column bytes of the statement
    int start, bytes;
};
// Two age groups in subpopulation order with literal labels and a
// shared delimiter. Longer or computed strings stay in Eidos.
struct PositionRows {
    struct Text { int length; char bytes[24]; };
    Partition older;
    Text adult,young,separator;
};
const char *formatColumns(ReadColumn *columns,int count,int tick,int deme,int females,PositionRows rows={});
const Arrival *download(int n,std::vector<int> *raw=nullptr);
}
