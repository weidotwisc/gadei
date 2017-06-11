/*
 * CPUSyncUtils.h
 *
 *  Created on: Jun 10, 2016
 *      Author: weiz
 */

#ifndef CPUSYNCUTILS_H_
#define CPUSYNCUTILS_H_
#include <pthread.h>
#include "macposix.h"
namespace gadei {

class CPUSyncUtils {
public:
	static void initpthreadlock(pthread_mutex_t *mutex);
	static void initpthreadcv(pthread_cond_t *cv);
	static void initpthreadrwlock(pthread_rwlock_t *rwlock);
	static void initpthreadbarrier(pthread_barrier_t *barrier, int numParticipants);
};

} /* namespace gadei */

#endif /* CPUSYNCUTILS_H_ */
