/*
 * CPUSyncUtils.cpp
 *
 *  Created on: Jun 10, 2016
 *      Author: weiz
 */

#include "CPUSyncUtils.h"
#include "utils/Logger.h"
namespace gadei {

void CPUSyncUtils::initpthreadlock(pthread_mutex_t *mutex){
	pthread_mutexattr_t mta;
	if (pthread_mutexattr_init(&(mta)) != 0){
		Logger::log(FATAL, "Unable to initialize the mta attributes!");
	}
	if (pthread_mutexattr_setpshared(&(mta), PTHREAD_PROCESS_SHARED) != 0){
		Logger::log(FATAL, "Unable to initialize the mta attributes to shared!");
	}

	if(pthread_mutex_init(mutex, &(mta)) != 0){
		Logger::log(FATAL,"Unable to initialize the mutex!");
	}
	if(pthread_mutexattr_destroy(&(mta)) != 0){
		Logger::log(FATAL,"Unable to destroy the mta!");
	}

}
void CPUSyncUtils::initpthreadcv(pthread_cond_t *cv){
	pthread_condattr_t cda;
	if (pthread_condattr_init(&(cda)) != 0){
		Logger::log(FATAL,"Unable to initialize the cda attributes");
	}
	if (pthread_condattr_setpshared(&(cda), PTHREAD_PROCESS_SHARED) != 0){
		Logger::log(FATAL, "Unable to initialize the cda  attributes to shared");
	}
	if(pthread_cond_init(cv, &(cda)) != 0){
		Logger::log(FATAL, "Unable to initialize the cv");
	}
	if(pthread_condattr_destroy(&(cda)) != 0){
		Logger::log(FATAL, "Unable to destroy the cda");
	}

}
void CPUSyncUtils::initpthreadrwlock(pthread_rwlock_t *rwlock){
	pthread_rwlockattr_t rwla;
	if (pthread_rwlockattr_init(&(rwla)) != 0){
		Logger::log(FATAL, "Unable to initialize the paramRWLa attributes");
	}
	if (pthread_rwlockattr_setpshared(&(rwla), PTHREAD_PROCESS_SHARED) != 0){
		Logger::log(FATAL, "Unable to initialize the rwla attributes to shared");
	}

	if (pthread_rwlockattr_setkind_np(&(rwla), PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP) !=0){
		Logger::log(FATAL, "Unable to set writer preference for the rwlock");
	}

	if(pthread_rwlock_init(rwlock, &(rwla)) != 0){
		Logger::log(FATAL,"Unable to initialize the paramRWLock");
	}
	if(pthread_rwlockattr_destroy(&(rwla)) != 0){
		Logger::log(FATAL, "Unable to destroy rwla");
	}

}
void CPUSyncUtils::initpthreadbarrier(pthread_barrier_t *barrier, int numParticipants){
	pthread_barrierattr_t barrier_attr;
	if (pthread_barrierattr_init(&(barrier_attr)) != 0) {
		Logger::log(FATAL,"Unable to initialize the synchronization barrier attributes");
	}
	if (pthread_barrierattr_setpshared(&(barrier_attr), PTHREAD_PROCESS_SHARED) != 0){
		Logger::log(FATAL, "Unable to set the synchronization barrier to shared");
	}
	if (pthread_barrier_init(barrier, &(barrier_attr), numParticipants) != 0) { // worker + PS all sync here
		Logger::log(FATAL, "Unable to initialize the synchronization barrier");
	}
	if (pthread_barrierattr_destroy(&(barrier_attr)) != 0) {
		Logger::log(FATAL, "Unable to initialize the synchronization barrier attributes");
	}

}

} /* namespace gadei */
