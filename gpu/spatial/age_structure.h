// A categorical, non-interpolating raster can also service rejection
// draws on the host. The category values undergo exactly the same two
// additions as every raster cell on the device, in the same order.
#pragma once
#include <unordered_map>
#include "gpu/spatial/ordered/broods.h"
namespace spatial {
struct Levels {
    std::vector<unsigned char> cells;
    std::vector<double> values;
    double perChild=64.;
    bool load(const SpatialMap &m) {
        std::unordered_map<double,int> index;
        index.reserve(256);
        values.clear();
        perChild=64.;
        cells.resize(m.values_size_);
        for (int i=0;i<m.values_size_;++i) {
            double x=m.values_[i];
            // A category cannot preserve the sign of both zeroes.
            if (!std::isfinite(x) || std::signbit(x)) return false;
            // Most adjacent pixels share a category. Avoid allocating
            // a hash node for every pixel of a large raster.
            if (i && x==m.values_[i-1]) { cells[i]=cells[i-1]; continue; }
            auto it=index.find(x);
            if (it==index.end()) {
                if (values.size()==256) return false;
                it=index.emplace(x,int(values.size())).first;
                values.push_back(x);
            }
            cells[i]=static_cast<unsigned char>(it->second);
        }
        auto order=values;
        std::sort(values.begin(),values.end());
        unsigned char rank[256];
        for (size_t i=0;i<order.size();++i)
            rank[i]=static_cast<unsigned char>(std::lower_bound(values.begin(),values.end(),order[i])-values.begin());
        for (auto &cell:cells) cell=rank[cell];
        return true;
    }
    bool schedule(const MovementPlan &p,int tick) {
        int budget=MovementPlan::budget(p.children,p.older.size(),perChild);
        int childDraws=0;
        int used=sampleNearby(p,budget,cells.data(),childDraws);
        if (used<0 && std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_RETRY_MOVEMENT %d\n",tick);
        if (used<=0) return false;
        EIDOS_64BIT_RNG(0).advance(used);
        perChild=std::min(256.,double(childDraws)/p.children);
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_DISPERSAL %d %d %d %d %.5g\n",p.children,childDraws,
                         p.older.size(),used-childDraws,p.maximum);
        return true;
    }
    void advance(const Surface &s) {
        for (auto &v:values) v=(v+s.increment)+s.correction;
    }
    double value(const Surface &s,double x,double y) const {
        auto pixel=[](double pos) {
            int base=int(pos);
            return base+int(pos-base>=.5);
        };
        int i=pixel((x-s.bounds.x0)/s.bounds.width*(s.cols-1));
        int j=pixel((y-s.bounds.y0)/s.bounds.height*(s.rows-1));
        return values[cells[i+j*s.cols]];
    }
    // sampleNearbyPoint() draws from a radially truncated kernel, then
    // retries the entire in-bounds draw on rejection by the map. Adult
    // reprising movement uses neither truncation nor map acceptance.
    void disperse(const MovementPlan &plan,Point *points,int n,bool founders,Birth *children,bool parallel) {
        const auto &s=plan.surface;
        const auto &older=plan.older;
        int count=plan.children,females=plan.females;
        double sd=plan.sd,maximum=plan.maximum;
        auto *gsl=EIDOS_GSL_RNG(0);
        auto &rng=EIDOS_64BIT_RNG(0);
        int sampled=count+(founders ? n : 0);
        int budget=int(std::min(double(1<<21),sampled*(perChild*1.2+1.)+older.size()*5.+512.));
        int used=0;
        auto *draws=parallel && !founders && sampled+older.size()>128 ? nearbyProposals(plan.seed,budget,sd,maximum) : nullptr;
        auto before=rng;
        auto position=[&](Point p,bool sample) {
            double sigma=sample ? sd : plan.velocity;
            Point q;
            int attempts=0;
            if (draws) {
                while (attempts<999999 && used<budget && draws[used].end) {
                    const auto &trial=draws[used];
                    used=std::abs(trial.end);
                    if (sample && trial.end<0) continue;
                    q={p.x+sigma*trial.x,p.y+sigma*trial.y};
                    if (!s.bounds.contains(q.x,q.y)) continue;
                    if (!sample) return q;
                    ++attempts;
                    ++used;
                    if (trial.level<=value(s,q.x,q.y)) return q;
                }
                // Continue at precisely the first unused proposal.
                rng.advance(used);
                draws=nullptr;
            }
            do {
                if (sample && ++attempts>=1000000)
                    EIDOS_TERMINATION << "ERROR (SpatialMap::ExecuteMethod_sampleNearbyPoint): sampleNearbyPoint() failed to generate a successful nearby point by rejection sampling after 1 million attempts; terminating to avoid infinite loop." << EidosTerminate();
                do {
                    double dx,dy;
                    do {
                        dx=gsl_ran_gaussian_ziggurat(gsl,sigma);
                        dy=gsl_ran_gaussian_ziggurat(gsl,sigma);
                    } while (sample && std::sqrt(dx*dx+dy*dy)>3.*sd);
                    q={p.x+dx,p.y+dy};
                } while (!s.bounds.contains(q.x,q.y));
            } while (sample && maximum*Eidos_rng_uniform_doubleCO(rng)>value(s,q.x,q.y));
            return q;
        };
        for (int sex=0;sex<2;++sex) {
            if (founders) for (int i=sex ? females : 0;i<(sex ? n : females);++i)
                points[i]=position(points[i],true);
            for (int i=0;i<count;++i) {
                auto &b=children[i];
                if (int(b.male)!=sex) continue;
                auto q=position({b.dx,b.dy},true);
                b.dx=q.x;
                b.dy=q.y;
            }
        }
        auto between=rng;
        if (draws) between.advance(used);
        if (sampled) perChild=std::min(256.,double(between-before)/sampled);
        for (int i=0;i<older.females;++i) points[i]=position(points[i],false);
        for (int i=females;i<females+older.males;++i) points[i]=position(points[i],false);
        if (draws) rng.advance(used);
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_DISPERSAL %d %d %d %d %.5g\n",count+(founders ? n : 0),int(between-before),
                         older.size(),int(rng-between),maximum);
    }
};
}
