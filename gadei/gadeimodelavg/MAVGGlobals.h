/*
 * GadeiGlobals.h
 *
 *  Created on: Jun 13, 2016
 *      Author: weiz
 */

#ifndef GADEI_MAVG_GLOBALS_H_
#define GADEI_MAVG_GLOBALS_H_


#include <pthread.h>
#include "utils/macposix.h"
/**
 * Design principle:
 * (1) all groups of sync variables and scalar values are mmaped a "group" file. a group of control panel data should map
 *  to a group file
 * (2) every pointer (e.g., a float buffer) is mmaped to a file.
 */
namespace gadei_mavg {

extern float **g_q_buffer; //  1-st dimension idx is learner id, 2-nd dimension is the weights each learner pushes into the queue
extern float *_g_q_buffer; // backup weights buffer, sz of #learners \times sz of gradients
extern float *g_param_ptr; // global param ptr
/*** end of per worker q state ***/


/*** gadei state ***/
struct gadeistate{
	bool g_finished; // global have all the tasks finished
	int whichEpoch; // at whichEpoch
	int numWorker;
	int totalSlots;
	long g_param_version_num; // global version number
	pthread_barrier_t barrier; // barrier used for initialization and hardsync modeling
};

extern gadeistate *g_state;
/***  end of gaidei state ***/


void createGadeiGlobals();
void registerGadeiGlobals();
void releaseGadeiGlobals();
void printGadeiGlobals();



} /* namespace gadei */



#endif /* GADEI_MAVG_GLOBALS_H_ */
