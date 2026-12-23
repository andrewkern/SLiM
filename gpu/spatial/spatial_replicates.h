// Optional nonWF replicate runner. Each job gets a new Community, output
// directory, RNG state and constants. Scratch capacity is reusable.
// Ordinary slim_gpu invocations still go through the original main().
#pragma once
#include "gpu/common/batch.h"
#include "individual.h"
#include "mutation.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace spatial {
static int replicateBatch(const char *manifest,int argc,char **argv,
                          const std::vector<std::string> &constants) {
    using Clock = std::chrono::steady_clock;
    std::ifstream jobs(manifest);
    if (!jobs) { std::cerr << "Cannot open replicate list\n"; return EXIT_FAILURE; }
    slim_gpu::initializeRuntime();
    std::ostringstream source;
    source << std::cin.rdbuf();
    const std::string script = source.str();
    auto *common = gEidosConstantsSymbolTable;
    std::string line;
    int number = 0;
    while (std::getline(jobs,line)) {
        auto start = Clock::now();
        auto split = line.find('\t');
        if (split==std::string::npos || !split || split+1==line.size() || line[split+1]!='/' ||
            line.find_first_not_of("0123456789")!=split) {
            std::cerr << "Expected a seed, tab and absolute output directory\n";
            return EXIT_FAILURE;
        }
        errno = 0;
        unsigned long seed = std::strtoul(line.c_str(),nullptr,10);
        if (errno || seed>LONG_MAX) { std::cerr << "Invalid replicate seed\n"; return EXIT_FAILURE; }
        const char *directory = line.c_str()+split+1;
        if (mkdir(directory,0700)!=0 || chdir(directory)!=0) {
            std::perror("Creating a new replicate directory");
            return EXIT_FAILURE;
        }
        // Route both the C trace writers and Eidos' iostreams.
        auto redirect = [](const char *file,int fd) {
            int saved = dup(fd);
            int dest = open(file,O_WRONLY|O_CREAT|O_EXCL,0600);
            if (saved<0 || dest<0 || dup2(dest,fd)<0 || close(dest)<0) {
                std::perror("Opening replicate output");
                std::exit(EXIT_FAILURE);
            }
            return saved;
        };
        int saveOut = redirect("stdout",STDOUT_FILENO);
        int saveLog = redirect("stderr",STDERR_FILENO);
        {
            TreeClock lifetime("spatial_lifetime");
            ++replicateEpoch();
            simplifyStats() = {};
            EidosSymbolTable intrinsic(EidosSymbolTableType::kEidosIntrinsicConstantsTable,nullptr);
            gEidosConstantsSymbolTable = &intrinsic;
            SLiM_ResetPedigreeIDCounter();
            gSLiM_next_mutation_id = 0;
            tallyArena().reset();
            inheritance().invalidate();
            std::istringstream input(script);
            Community community;
            community.InitializeFromFile(input);
            community.InitializeRNGFromSeed(&seed);
            Eidos_DefineConstantsFromCommandLine(constants);
            community.cli_params_.emplace_back(argv[0]);
            community.cli_params_.emplace_back("-s");
            community.cli_params_.emplace_back(std::to_string(seed));
            for (int i=1;i<argc;++i) community.cli_params_.emplace_back(argv[i]);
            community.FinishInitialization();
            bool more;
            {
                TreeClock first("spatial_first");
                more = community.RunOneTick();
            }
            if (community.ModelType()!=SLiMModelType::kModelTypeNonWF) {
                std::cerr << "The spatial replicate runner requires nonWF simulations.\n";
                std::exit(EXIT_FAILURE);
            }
            {
                TreeClock ticks("spatial_ticks");
                while (more) more = community.RunOneTick();
            }
            Eidos_FlushFiles();
        }
        gEidosConstantsSymbolTable = common;
        InteractionType::DeleteSparseVectorFreeList();
        ClearErrorContext();
        std::cout.flush();
        std::cerr.flush();
        bool good = std::cout.good() && std::cerr.good() && !std::fflush(stdout) && !std::fflush(stderr);
        if (dup2(saveOut,STDOUT_FILENO)<0 || dup2(saveLog,STDERR_FILENO)<0 ||
            close(saveOut)<0 || close(saveLog)<0 || !good) {
            std::cerr << "Error writing replicate files\n";
            return EXIT_FAILURE;
        }
        std::fprintf(stderr,"SPATIAL_REPLICATE %d %lu %.9f\n",++number,seed,
                     std::chrono::duration<double>(Clock::now()-start).count());
    }
    return jobs.eof() && number ? EXIT_SUCCESS : EXIT_FAILURE;
}
}
