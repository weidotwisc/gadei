/*
 * NLCParams.h
 *
 *  Created on: Mar 15, 2016
 *      Author: weiz
 */

#ifndef GADEIPARAMS_H_
#define GADEIPARAMS_H_
#include <stdlib.h>
#include <iostream>
#include <map>
#include <vector>
#include "commons.h"
//#define ASGD 0
//#define MAVG 1

namespace gadei {
typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int   uint32;
typedef unsigned long long  uint64;

typedef signed short int16;
typedef signed int   int32;
typedef long long int64;

enum OptLevel{
	LEVEL0, // vanilla version
	LEVEL1, //  in place update
	LEVEL2 // continuous training, i.e., pre-allocate gradients and weights buffer on GPU
};

enum PSAddLevel{
	PS_ADD_LEVEL0, // unrolled loop, omp
	PS_ADD_LEVEL1, // SSE , via omp
	PS_ADD_LEVEL2,  // SSE , via thd
	PS_ADD_LEVEL3   // SSE, via thd, cache-aware, i.e. use stride to get all threads work in the same cache block
};

enum role{
	LAUNCHER,
    PS_ROLE, // 2016-06-22 the reason to rename PS as PS_ROLE is because PS.h is defined somewhere else in ps/PS.h
             // and it will cause confusion to compiler
    WORKER,
    TESTER
};
extern role g_role;


class GadeiParams {
public:
	// below is the numbers that can be initialized from CalInfo lua script
	static std::string jobID;

	static int numWorker;
	static size_t numEpochs;
	static size_t miniBatchSize;
	static size_t totalUpdateTimes;
	static size_t modelSize; // model size in bytes
	static size_t modelElemNum; // model number of elements
	static bool onGPU;
	static bool testOnGPU; // added on 2016-05-19
	static int   testFreq; // test frequency,0 means no testing, X means test per X epoch
	static OptLevel optLevel; // optimization level, added on April 11, 2016
	static bool fastcheck; // if it is on, use ps_test.lua and worker_test.lua
	static bool lockfree; // if it is on, parameters lock is elided
	static int psOmpThdNum;
	static int testOmpThdNum;
	static PSAddLevel psAddLevel; // added on 2016-05-09
	static int psUpdateRule; // added on 2016-10-02, support ASGD, model averaging, adagrad, elastic sgd, wildfire and etc
	// below is the number that can be inferred
	static size_t updateTimesPerEpoch;
	static std::map<int, int> deviceIDMap;// learner_id:device_id
	static bool deviceIDMapSpecified;
	static void infer();
	static void initFromFile(std::string confFile);
	static void parseKVLine(std::string line);
	static std::vector<std::string> split(const std::string &s, char delim); // split string to a set of strings , split by delim
	static void buildDeviceIDMap(std::string val);
	static std::string getSHMRootDir();
	static std::string getSHMFieldDir(std::string fieldName);
	static void setCI(int ci); // added on 2016-11-28, set communication interval
	static int ci; // added on 2016-11-28, communication interval
	static void setMiniBatchSize(int mu);
private:
	static std::string shmRootDir;

};

} /* namespace shmnlc */

#endif /* NLCPARAMS_H_ */
