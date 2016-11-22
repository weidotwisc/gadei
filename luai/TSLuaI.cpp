/*
 * TSLuaI.cpp
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#include "TSLuaI.h"

namespace gadei {

TSLuaI::TSLuaI(std::string _tsLuaFile):tsLuaFile(_tsLuaFile) {
	//psLuaFile = "ps.lua";
	L = luaL_newstate();
	luaL_openlibs( L );
	//luaL_loadstring(L, "require 'sys' \n");
	if (luaL_loadfile(L, tsLuaFile.c_str()) || lua_pcall(L, 0, 0, 0)){
	        printf("error: %s \n", lua_tostring(L, -1));
	}

}

void TSLuaI::init(){
	std::string funcName = "init";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
		std::cerr<<"error running function "<<funcName <<lua_tostring(L, -1)<<std::endl;
	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}

}

void TSLuaI::testTest(){
	std::string funcName = "testTest";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
		std::cerr<<"error running function "<<funcName <<lua_tostring(L, -1)<<std::endl;
	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}
}

void TSLuaI::testValid(){
	std::string funcName = "testValid";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
		std::cerr<<"error running function "<<funcName <<lua_tostring(L, -1)<<std::endl;
	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}
}




float* TSLuaI::getWeightsPtr(){

	if(GadeiParams::testOnGPU){
#ifdef HAS_CUTORCH
		THCudaStorage * stor = this->getCudaStorage("getWeightsStorage");
		return stor->data;
#endif
	}else{
		THFloatStorage * stor = this->getFloatStorage("getWeightsStorage");
		return stor->data;
	}
	return NULL;

}


THFloatStorage* TSLuaI::getFloatStorage(std::string funcName){
	THFloatStorage *res = NULL;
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
	    res = (THFloatStorage *) luaT_toudata(L, -1, "torch.FloatStorage");
	    lua_pop(L, 1);
	}
	return res;

}

#ifdef HAS_CUTORCH
THCudaStorage* TSLuaI::getCudaStorage(std::string funcName){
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
	    res = (THCudaStorage *) luaT_toudata(L, -1, "torch.CudaStorage");
	    lua_pop(L, 1);
	}
	return res;

}
#endif


TSLuaI::~TSLuaI() {
	lua_close(L);
}

} /* namespace shmnlc */
