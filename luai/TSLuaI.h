/*
 * TSLuaI.h
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#ifndef TSLUAI_H_
#define TSLUAI_H_
#include "utils/GadeiParams.h"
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
#include<stdlib.h>
namespace gadei {

class TSLuaI {
public:
	TSLuaI(std::string _psLuaFile);
	virtual ~TSLuaI();
	void init();


	float* getWeightsPtr();//

	void testTest(); // for the time being, we use PS to test
	void testValid(); // for the time beging, we use PS to valid

private:
	std::string tsLuaFile;
	lua_State *L;

	THFloatStorage *getFloatStorage(std::string funcName);
#ifdef HAS_CUTORCH
	THCudaStorage  *getCudaStorage(std::string funcName);
#endif

};

} /* namespace shmnlc */

#endif /* PSLUAI_H_ */
