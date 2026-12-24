#pragma once
namespace ordered {
void integrate(double *table,int side,const double *cells,const double *columns);
struct Hit { int id; float distance; };
struct Row { int offset, count; };
struct Batch { Row *rows; Hit *hits; };
Batch launch(const double *xyz, int n, const int *order, int m, double squared);
}
