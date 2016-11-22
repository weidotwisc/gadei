/*
 * PSLuaI.h
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#ifndef PSLUAI_H_
#define PSLUAI_H_
#include "utils/GadeiParams.h"
extern "C"{
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include "luaT.h"
#include "TH/TH.h"
}
#include <iostream>
#include<stdlib.h>
namespace gadei {

class PSLuaI {
public:
	PSLuaI(std::string _psLuaFile);
	virtual ~PSLuaI();
	void init();
	size_t getNumEpochs();
	size_t getMbSize();

	size_t getTotalUpdateTimes();
	size_t getModelSize(); // model size in bytes
	size_t getModelElemNum(); // model number of elements
	size_t getPlatform();

	float* getFloatWeightsPtr();// 2016-03-22 this function might be avoided
	float* getFloatGradPtr(); // 2016-03-22 this function might be avoided
	void applyGrad();
	void testTest(); // for the time being, we use PS to test
	void testValid(); // for the time beging, we use PS to valid

private:
	std::string psLuaFile;
	lua_State *L;
	size_t getter(std::string funcName);
	THFloatStorage *getFloatStorage(std::string funcName);

	THFloatStorage *initGradFloatStorage();
	THFloatStorage *initWeightFloatStorage();
	THFloatStorage *gradFloatStorage;
	float *gradStorPtr;
	THFloatStorage *weightFloatStorage;
	float *weightStorPtr;
	long updateTimes;
};

} /* namespace shmnlc */

#endif /* PSLUAI_H_ */
