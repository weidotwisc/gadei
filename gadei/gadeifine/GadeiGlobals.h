/*
 * GadeiGlobals.h
 *
 *  Created on: Jun 13, 2016
 *      Author: weiz
 */

#ifndef GADEIGLOBALS_H_
#define GADEIGLOBALS_H_


#include <pthread.h>
#include "../../utils/macposix.h"
/**
 * Design principle:
 * (1) all groups of sync variables and scalar values are mmaped a "group" file. a group of control panel data should map
 *  to a group file
 * (2) every pointer (e.g., a float buffer) is mmaped to a file.
 */
namespace gadei {
/*** per worker q state ***/
struct pcqstate{ // this is the pc queue PER worker
	size_t sz; // size of the queue
	size_t cnt; // # of elements in the queue at this point
	int use_ptr;  // head ptr
	int fill_ptr; // tail ptr

	pthread_mutex_t gradPCLock; // gradient producer-consumer lock
	pthread_cond_t gradPCEmptyCV; // gradient producer-consumer conditional variable


};
extern float ***g_q_buffer; // finer queue buffer, 1-st dimension idx is learner id, 2-nd dimension is the
extern pcqstate *g_qStates;
/*** end of per worker q state ***/


/*** gadei state ***/
struct gadeistate{
	//size_t g_mb_processed; // global number of batch sizes processed
	bool g_finished; // global have all the tasks finished
	int whichEpoch; // at whichEpoch
	int numWorker;
	size_t perQSize; // each pc's q size
	size_t totalSlots; // total slots in the _buffer, numWorker*perQSize
	long g_param_version_num; // global version number


	pthread_mutex_t paramLock; // lock used when generating sharing parameters, could be omitted when running hogwild
	pthread_rwlock_t paramRWLock; // param rw lock
	pthread_barrier_t barrier; // barrier used at the very beginning




};
extern float *_g_buffer;

extern float *g_param_ptr; // global param ptr
extern gadeistate *g_state;
/***  end of gaidei state ***/

void createGadeiGlobals();
void createpcqGlobals();
void registerGadeiGlobals();
void registerpcqGlobals();
void printGadeiGlobals();
void printpcqGlobals();
void releaseGadeiGlobals();
void releasepcqGlobals();
} /* namespace shmnlc */



#endif /* GADEIGLOBALS_H_ */
