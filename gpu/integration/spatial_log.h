#pragma once
#include "log_file.h"
namespace spatial {
bool generateColumn(const LogFileGeneratorInfo &info,EidosValue_SP &value,LogFile &file,
                    const std::string &key,int precision,bool first);
}
