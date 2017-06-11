#ifdef __APPLE__

#ifndef PTHREAD_BARRIER_H_
#define PTHREAD_BARRIER_H_

#include <pthread.h>
#include <errno.h>

typedef int pthread_barrierattr_t;
typedef struct
{
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int count;
    int tripCount;
} pthread_barrier_t;


int pthread_barrier_init(pthread_barrier_t *barrier, const pthread_barrierattr_t *attr, unsigned int count)
{
    if(count == 0)
    {
        errno = EINVAL;
        return -1;
    }
    if(pthread_mutex_init(&barrier->mutex, 0) < 0)
    {
        return -1;
    }
    if(pthread_cond_init(&barrier->cond, 0) < 0)
    {
        pthread_mutex_destroy(&barrier->mutex);
        return -1;
    }
    barrier->tripCount = count;
    barrier->count = 0;

    return 0;
}

int pthread_barrier_destroy(pthread_barrier_t *barrier)
{
    pthread_cond_destroy(&barrier->cond);
    pthread_mutex_destroy(&barrier->mutex);
    return 0;
}

int pthread_barrier_wait(pthread_barrier_t *barrier)
{
    pthread_mutex_lock(&barrier->mutex);
    ++(barrier->count);
    if(barrier->count >= barrier->tripCount)
    {
        barrier->count = 0;
        pthread_cond_broadcast(&barrier->cond);
        pthread_mutex_unlock(&barrier->mutex);
        return 1;
    }
    else
    {
        pthread_cond_wait(&barrier->cond, &(barrier->mutex));
        pthread_mutex_unlock(&barrier->mutex);
        return 0;
    }
}

int pthread_barrierattr_init(pthread_barrierattr_t *attr){
	return 0;
}
int pthread_barrierattr_destroy(pthread_barrierattr_t *attr){
	return 0;
}
int pthread_barrierattr_setpshared(pthread_barrierattr_t *attr,
       int pshared){
	return 0;
}
#define PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP 0
int pthread_rwlockattr_setkind_np(pthread_rwlockattr_t *attr,
                                          int pref){
	return 0;
}

#endif // PTHREAD_BARRIER_H_
/////// Wei's own makeshift of posix_fallocate
#ifndef __POSIX_ALLOCATE__
#define __POSIX_ALLOCATE__
#include <sys/_types/_off_t.h>
int posix_fallocate(int fd, off_t offset, off_t len){
	return 0;
}
#endif
#endif // __APPLE__
