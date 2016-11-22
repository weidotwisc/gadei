/*
 * TesterGlobals.h
 *
 *  Created on: Jun 15, 2016
 *      Author: weiz
 */

#ifndef TESTERGLOBALS_H_
#define TESTERGLOBALS_H_
#include <pthread.h>
namespace gadei{
struct testerstate{

	pthread_mutex_t testLock; // test mutex
	pthread_cond_t testEmptyCV; // test empty CV
	pthread_cond_t testFillCV; // test fill CV
	size_t test_buf_sz; // test buffer size
	size_t test_buf_cnt; // how many weights are in the buffer
	int test_fill_ptr; // tail
	int test_use_ptr;  // head

	/* end of added on */
};
extern testerstate *g_testerstate;
extern float *_g_testerstate_test_buf;
extern float **g_testerstate_test_buf;
extern int *g_testerstate_test_cnt; // g_testestate_test_cnt[i] = epoch of (g_testerstate_test_buf[i])

void createTesterGlobals();
void registerTesterGlobals();
void releaseTesterGlobals();
}



#endif /* TESTERGLOBALS_H_ */
