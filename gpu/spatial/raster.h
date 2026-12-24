#pragma once
#include <cstdint>
namespace spatial {
bool channelMatrix(const unsigned char *bytes,int64_t width,int64_t height,int stride,int channel,double *out);
bool mapMatrix(const double *matrix,int64_t width,int64_t height,double *out);
}
