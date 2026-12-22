#pragma once
struct GPUNeighbors {
    int count, nearest;
    enum { None = -1, Tie = -2 };
};
class InteractionType;
class Subpopulation;
struct SpatialGridInfo {
    double radius, squared, width, height;
    bool density;
};
const GPUNeighbors *spatialMates(const InteractionType *, const Subpopulation *, int, SpatialGridInfo &);
