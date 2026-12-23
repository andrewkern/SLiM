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
    // For female-to-male searches the first male is at this index.
    // Density always includes both sexes.
    int females;
};
const GPUNeighbors *spatialMates(const InteractionType *, const Subpopulation *, int, SpatialGridInfo &);
