#pragma once
#include "gpu/spatial/spatial_loop.h"
namespace ordered {
spatial::Point *adultPoints(double2 *xy,int n);
const unsigned char *available(const spatial::Weighted &w,double2 *xy,int n,int females,bool moved,bool predicted);
double *targets(int n);
double *deviceTargets(int n);
const unsigned char *eligible();
const unsigned char *readEligible(int n);
void forecastEligible(const double2 *xy,int n,int females,int receivers,int males,double squared);
void forgetParents();
bool deferredParents();
void retireParents(int oldest);
void recoverParents(spatial::Arrival *data,int n);
void finishSelection(double2 *xy);
void preselect(double2 *xy,spatial::Birth *births,int n);
bool choose(double2 *xy,const spatial::Member *members,spatial::Birth *births,int n,int tick,bool prepared);
const double *bounds(double2 *xy,int n,int *ambiguous,double *&high);
const double *density(double2 *xy,int n,const HaploIndex *order);
const double *juvenileDensity(double2 *xy,int n,const HaploIndex *order,const int *females);
const double *logDensity(double2 *xy,int n,int females,spatial::Ages ages,spatial::DensityRead read);
}
