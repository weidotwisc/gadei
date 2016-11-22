#include "TSLuaIC.h"
#include "luai/TSLuaI.h"
#include "utils/GadeiParams.h"
#ifdef __cplusplus
extern "C"{
#endif
gadei::TSLuaI *tsli = 0;
void initTSLuaIC(){
	tsli = new gadei::TSLuaI("tester_ipc.lua");
	tsli->init();
}
float* getWeightsPtr(){
	return tsli->getWeightsPtr();
}
void testValid(){
	tsli->testValid();
}
// one of the non-essential functions
int getEpochsToTest(){
	if(gadei::GadeiParams::testFreq > 0){
		 return  gadei::GadeiParams::numEpochs / gadei::GadeiParams::testFreq;
	}
	return 0;
}


#ifdef __cplusplus
}
#endif
