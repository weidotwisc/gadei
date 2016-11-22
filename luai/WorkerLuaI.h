/*
 * WorkerLuaI.h
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#ifndef WORKERLUAI_H_
#define WORKERLUAI_H_
extern "C"{
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include "luaT.h"
#include "TH/TH.h"

}
#ifdef HAS_CUTORCH
#include "THC/THCStorage.h"
#endif
#include <iostream>
#include "cuda/CudaUtils.h"
#include "utils/GadeiParams.h"
namespace gadei {

class WorkerLuaI {
public:
	WorkerLuaI(int tid, int deviceID, std::string _workerLuaFile);

	float* calGradeints();
	float* getWeights();

	void init();
	virtual ~WorkerLuaI();
private:
	int tid;
	int deviceID;
	std::string workerLuaFile;
	lua_State *L;
	THFloatStorage *getFloatStorage(std::string funcName);
#ifdef HAS_CUTORCH
	THCudaStorage *getCudaStorage(std::string funcName);
#endif
	THFloatStorage *gradFloatStorage;
	float *gradStorPtr;
	THFloatStorage *weightFloatStorage;
	float *weightStorPtr;
	THFloatStorage *initGradFloatStorage();
	THFloatStorage *initWeightFloatStorage();

	float* calFloatGradients(); // 2016-03-22 the reset function in optim-*.lua might reset the gradients ptr, but it
	                            // resets only once
	float* getFloatWeights(); // 2016-03-22 this function might be avoided

	float* calCudaGradients();
	float* getCudaWeights();

};

} /* namespace shmnlc */

#endif /* WORKERLUAI_H_ */
