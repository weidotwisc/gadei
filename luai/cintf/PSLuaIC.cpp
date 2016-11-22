#include "PSLuaIC.h"
#include "luai/PSLuaI.h"
#include "utils/GadeiParams.h"
#ifdef __cplusplus
extern "C"{
#endif
gadei::PSLuaI *psli = 0;
void initPSLuaIC(){
	if (gadei::GadeiParams::fastcheck) {
		psli = new gadei::PSLuaI("ps_test.lua");
	} else {
		psli = new gadei::PSLuaI("ps_ipc.lua");
	}
	psli->init();

}
float* getFloatWeightsPtr(){
	return psli->getFloatWeightsPtr();
}


#ifdef __cplusplus
}
#endif
