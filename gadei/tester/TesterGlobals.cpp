/*
 * TesterGlobals.cpp
 *
 *  Created on: Jun 15, 2016
 *      Author: weiz
 */

#include "TesterGlobals.h"
#include "utils/MemUtils.h"
#include "utils/CPUSyncUtils.h"
#include "utils/GadeiParams.h"
#include <assert.h>
namespace gadei{
testerstate *g_testerstate = NULL;
float *_g_testerstate_test_buf = NULL;
float **g_testerstate_test_buf = NULL;
int *g_testerstate_test_cnt = NULL;
/**
 * called by the launcher process to create the mapping and the backup files
 */
void createTesterGlobals(){
	assert(g_role == LAUNCHER);
	// step 1 create g_testerstate
	std::string name = GadeiParams::getSHMFieldDir("g_testerstate");
	size_t len = sizeof(testerstate);
	MemUtils::createNamedMmap(name, len);
	g_testerstate = (testerstate*) MemUtils::registerMmap(name, len);
	g_testerstate->test_buf_sz = 2; // for now, make the test buffer size to be 2
	g_testerstate->test_buf_cnt = 0;
	g_testerstate->test_use_ptr = 0;
	g_testerstate->test_fill_ptr = 0;
	CPUSyncUtils::initpthreadlock(&(g_testerstate->testLock));
	CPUSyncUtils::initpthreadcv(&(g_testerstate->testEmptyCV));
	CPUSyncUtils::initpthreadcv(&(g_testerstate->testFillCV));

	// step 2 create back up data storage
	name = GadeiParams::getSHMFieldDir("_g_tester_buf");
	len = sizeof(float) * (g_testerstate->test_buf_sz) * GadeiParams::modelElemNum;
	MemUtils::createNamedMmap(name, len);
	name = GadeiParams::getSHMFieldDir("g_testerstate_test_cnt");
	len = sizeof(int) * (g_testerstate->test_buf_sz);
	MemUtils::createNamedMmap(name, len);


}

/**
 * called by the PS and Tester process
 */
void registerTesterGlobals(){
	assert(g_role == PS_ROLE || g_role == TESTER);
	// step 1 register g_testerstate
	std::string name = GadeiParams::getSHMFieldDir("g_testerstate");
	size_t len = sizeof(testerstate);
	g_testerstate = (testerstate*) MemUtils::registerMmap(name, len);
	// step 2 register _g_testerstate_test_buf
	name = GadeiParams::getSHMFieldDir("_g_tester_buf");
	len = sizeof(float) * (g_testerstate->test_buf_sz) * GadeiParams::modelElemNum;
	_g_testerstate_test_buf = (float*) MemUtils::registerMmap(name, len);
	// step 3 init g_testerstate_test_buf
	g_testerstate_test_buf = (float**) malloc(sizeof(float*) * g_testerstate->test_buf_sz);
	for(size_t i = 0; i < g_testerstate->test_buf_sz; ++i){
		g_testerstate_test_buf[i] = &(_g_testerstate_test_buf[i*GadeiParams::modelElemNum]);
	}
	name = GadeiParams::getSHMFieldDir("g_testerstate_test_cnt");
	len = sizeof(int) * (g_testerstate->test_buf_sz);
	g_testerstate_test_cnt = (int*) MemUtils::registerMmap(name, len);
	for(size_t i = 0 ;  i < g_testerstate->test_buf_sz; ++i){
		g_testerstate_test_cnt[i] = 0;
	}

}


void releaseTesterGlobals(){
	// TODO mmap doesnt really need munmap , because it will be unmapped when process is terminated
	if(g_role == PS_ROLE || g_role == TESTER){
		free(g_testerstate_test_buf);
	}
}

}


