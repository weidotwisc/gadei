/*
 * PSLuaI.cpp
 *
 *  Created on: Mar 18, 2016
 *      Author: weiz
 */

#include "PSLuaI.h"
#include "utils/Logger.h"
namespace gadei {

PSLuaI::PSLuaI(std::string _psLuaFile):psLuaFile(_psLuaFile) {
	//psLuaFile = "ps.lua";
	L = luaL_newstate();
	luaL_openlibs( L );
	//luaL_loadstring(L, "require 'sys' \n");
	if (luaL_loadfile(L, psLuaFile.c_str()) || lua_pcall(L, 0, 0, 0)){
	  Logger::log(FATAL, "error: %s \n", lua_tostring(L, -1));
	}

}

void PSLuaI::init(){
	std::string funcName = "init";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
	  Logger::log(FATAL, "error running function %s w/ %s", funcName.c_str(), lua_tostring(L, -1));
	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}

}

void PSLuaI::testTest(){
	std::string funcName = "testTest";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
		std::cerr<<funcName<<" failed "<<std::endl;
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
	  Logger::log(FATAL, "error running function %s w/ %s", funcName.c_str(), lua_tostring(L, -1));

	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}
}

void PSLuaI::testValid(){
	std::string funcName = "testValid";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1))
	{
	  Logger::log(FATAL, "%s failed ", funcName.c_str());
		lua_pop(L,1);
	}
	if (lua_pcall(L, 0, 0, 0) != 0)
	{
	  	  Logger::log(FATAL, "error running function %s w/ %s", funcName.c_str(), lua_tostring(L, -1));

	}else{

	    //  lua_pop(L, 1); // // when call with 0 returns, no need to pop
	}
}

size_t PSLuaI::getter(std::string funcName){
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1)){
	  Logger::log(FATAL, "%s is not a legit function in %s", funcName.c_str(), psLuaFile.c_str());
		lua_pop(L,1);
	}else{
		if (lua_pcall(L, 0, 1, 0) != 0){
			std::cerr<<"error running function "<<funcName<<" due to "<<lua_tostring(L, -1);
		}else{
			size_t res = -1;
			while(lua_gettop(L)){
				switch(lua_type(L, lua_gettop(L))){
				case LUA_TNUMBER:
						res = lua_tonumber(L, lua_gettop(L));
						break;
				case LUA_TSTRING:
				  Logger::log(FATAL, "%s returns %s", funcName.c_str(), lua_tostring(L, lua_gettop(L)));
					break;
				default:
				  Logger::log(FATAL,"%s returns unknown params of type ", funcName.c_str(), lua_type(L, lua_gettop(L)));
					break;
				}
				lua_pop(L,1);
			}
			return res;
		}
	}
	return -1;
}

size_t PSLuaI::getNumEpochs(){
	return getter("getNumEpochs");
}
/**
 * @retunrn minibatch size, e.g., 4
 */
size_t PSLuaI::getMbSize(){
	return getter("getMBSize");
}

size_t PSLuaI::getTotalUpdateTimes(){
	return getter("getTotalUpdateTimes");
}
size_t PSLuaI::getModelSize(){
	return getter("getModelSize");
}
size_t PSLuaI::getModelElemNum(){
	return getter("getModelElemNum");
}
size_t PSLuaI::getPlatform(){
  return getter("getPlatform");
}
float* PSLuaI::getFloatWeightsPtr(){
	THFloatStorage*  stor = this->getFloatStorage("getFloatWeightsStorage");
	return stor->data;
}
float* PSLuaI::getFloatGradPtr(){
	THFloatStorage*  stor = this->getFloatStorage("getFloatGradStorage");
	//printf("[C++] [PSLuaI] stor->size %d\n", stor->size);
	return stor->data;
}

THFloatStorage* PSLuaI::getFloatStorage(std::string funcName){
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

THFloatStorage* PSLuaI::initGradFloatStorage(){ // TODO
	return getFloatStorage("initGradFloatStorage");
}

THFloatStorage* PSLuaI::initWeightFloatStorage(){ // TODO
	return getFloatStorage("initWeightFloatStorage");
}

void PSLuaI::applyGrad(){
	std::string funcName = "applyGrad";
	lua_getglobal(L, funcName.c_str());
	if(!lua_isfunction(L,-1)){
		std::cerr<<funcName<<"is not a legit function in "<<psLuaFile<<std::endl;
		lua_pop(L,1);
	}else{
		if (lua_pcall(L, 0, 0, 0) != 0){
			std::cerr<<"error running function "<<funcName<<" due to "<<lua_tostring(L, -1);
		}else{
			size_t res = -1;
			while(lua_gettop(L)){
				switch(lua_type(L, lua_gettop(L))){
				case LUA_TNUMBER:
						res = lua_tonumber(L, lua_gettop(L));
						break;
				case LUA_TSTRING:
					std::cerr<<funcName<<" returns "<<lua_tostring(L, lua_gettop(L));
					break;
				default:
					std::cerr<<funcName<<" returns unknown params of type "<<lua_type(L, lua_gettop(L))<<std::endl;
					break;
				}
				lua_pop(L,1);
			}

		}
	}

}

PSLuaI::~PSLuaI() {
	lua_close(L);
}

} /* namespace shmnlc */
