/*
 * MemUtils.h
 *
 *  Created on: Mar 24, 2016
 *      Author: weiz
 */

#ifndef MEMUTILS_H_
#define MEMUTILS_H_
#include "cuda/CudaUtils.h"
#include "GadeiParams.h"
#include "macposix.h"
namespace gadei {
enum memcpyDir{
	TORCH_TO_SCHEDULER,
	SCHEDULER_TO_TORCH
};
class MemUtils {
public:

	/*** beginning of mmap related ***/
	static void createMmapRootdir(std::string dir);
	static void createNamedMmap(std::string name, size_t len);
	static void* registerMmap(std::string name, size_t len);
	/*** end of mmap related ***/

	static void memcpyNLC(void *dest, const void *src, size_t n, memcpyDir direction);
	static void memcpyNLC(void *dest, const void *src, size_t n, bool onGPU, memcpyDir direction);
	static void memcpyNLC(void *dest, bool dstOnGPU, const void *src, bool srcOnGPU, size_t n);
	static void memcpyNLCCudaStreamEnabled(void *dest, const void *src, size_t n, memcpyDir direction);
	/**
	 * Initialize both send gradients and recieve param streams
	 */
	static void initCudaStreams();
};

} /* namespace shmnlc */

#endif /* MEMUTILS_H_ */
