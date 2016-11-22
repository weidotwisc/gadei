#include "WorkerLuaIC.h"
#include "luai/WorkerLuaI.h"
#include "utils/GadeiParams.h"
#ifdef __cplusplus
extern "C"{
#endif
gadei::WorkerLuaI *wli = 0;
void initWorkerLuaIC(int workerID){

	// step 1 init wli
	int deviceID = workerID;
	if(gadei::GadeiParams::deviceIDMapSpecified){
		deviceID = gadei::GadeiParams::deviceIDMap[workerID];
	}
	if(gadei::GadeiParams::fastcheck){
		wli = new gadei::WorkerLuaI(workerID, deviceID, "worker_test.lua");
	}else{
		wli = new gadei::WorkerLuaI(workerID, deviceID, "worker_ipc.lua");
	}
	wli->init(); // at this point already setDevice on cuda

}

float* calGradeints(){
	return wli->calGradeints();
}
float* getWorkerWeights(){
	return wli->getWeights();
}

#ifdef __cplusplus
}
#endif
