/*
 * WorkerLuaI.cpp
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#include "WorkerLuaI.h"

namespace gadei {

WorkerLuaI::WorkerLuaI(int tid, int deviceID, std::string _workerLuaFile):tid(tid),deviceID(deviceID), workerLuaFile(_workerLuaFile) {
	//workerLuaFile = "worker.lua";
	L = luaL_newstate();
	luaL_openlibs( L );
	//luaL_loadstring(L, "require 'sys' \n");
	if (luaL_loadfile(L, workerLuaFile.c_str()) || lua_pcall(L, 0, 0, 0)){
	        printf("error: %s \n", lua_tostring(L, -1));
	}
}

void WorkerLuaI::init(){
	// set device if needed
  	// step 1 set up GPU device if needed
	if(GadeiParams::onGPU){
	  //CudaUtils::setDevice(tid);
	}

	std::string funcName = "initWorker";
	lua_getglobal(L, funcName.c_str());
	
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	lua_pushnumber(L, tid);
	lua_pushnumber(L, deviceID); // added on 2016-05-25, support also specify device ID
	if (lua_pcall(L, 2, 0, 0) != 0) // modified on 2016-05-25, push deviceID on stack as well
	{
		std::cerr<<"error running function "<<funcName <<lua_tostring(L, -1)<<std::endl;
	}else{

	  //lua_pop(L, 1); // when call with 0 returns, no need to pop
	}
	std::cout<<"wli "<<tid<<" finishes initilization ."<<std::endl;

}

float* WorkerLuaI::calFloatGradients(){
	THFloatStorage *stor = this->getFloatStorage("calFloatGradientsStorage");
	//printf("cal grad stor ptr: %08x\n", stor);
	return stor->data;
}

float* WorkerLuaI::getFloatWeights(){
	THFloatStorage *stor = this->getFloatStorage("getFloatWeightsStorage");
	return stor->data;
}
#ifdef HAS_CUTORCH
float* WorkerLuaI::calCudaGradients(){
	THCudaStorage *stor = this->getCudaStorage("calCudaGradientsStorage");
	//printf("cal cuda grad stor ptr: %08x\n", stor);
	return stor->data;
}

float* WorkerLuaI::getCudaWeights(){
	THCudaStorage *stor = this->getCudaStorage("getCudaWeightsStorage");
	return stor->data;
}
THCudaStorage* WorkerLuaI::getCudaStorage(std::string funcName){
	THCudaStorage *res = NULL;
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 1, 0) != 0)
	{
		std::cerr<<"error running function "<<funcName <<lua_tostring(L, -1)<<std::endl;
	}else{
	    res = (THCudaStorage *)luaT_toudata(L, -1, "torch.CudaStorage");
	    lua_pop(L, 1);
	}
	return res;

}
#endif

THFloatStorage* WorkerLuaI::getFloatStorage(std::string funcName){
	THFloatStorage *res = NULL;
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 1, 0) != 0)
	{
	    std::cerr<<"error running function "<<funcName << " "<<lua_tostring(L, -1)<<std::endl;
	}else{
	    res = (THFloatStorage *)luaT_toudata(L, -1, "torch.FloatStorage");
	    lua_pop(L, 1);
	}
	return res;

}



THFloatStorage* WorkerLuaI::initGradFloatStorage(){ // TODO
	return getFloatStorage("initGradFloatStorage");
}

THFloatStorage* WorkerLuaI::initWeightFloatStorage(){ // TODO
	return getFloatStorage("initWeightFloatStorage");
}

float *WorkerLuaI::calGradeints(){
	if(GadeiParams::onGPU){
#ifdef HAS_CUTORCH
		return this->calCudaGradients();
#endif
	}else{
		return this->calFloatGradients();
	}
	return NULL;
}

float *WorkerLuaI::getWeights(){
	if(GadeiParams::onGPU){
#ifdef HAS_CUTORCH
		return this->getCudaWeights();
#endif
	}else{
		return this->getFloatWeights();
	}
	return NULL;
}

WorkerLuaI::~WorkerLuaI() {
	lua_close(L);
}

} /* namespace shmnlc */
