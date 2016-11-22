/*
 * MemUtils.cpp
 *
 *  Created on: Mar 24, 2016
 *      Author: weiz
 */

#include "MemUtils.h"
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/mman.h>
#include "utils/Logger.h"
#include <fcntl.h>

namespace gadei {

void MemUtils::createMmapRootdir(std::string dir){
	// if(rmdir(dir.c_str()) != 0){
	// 	Logger::log(FATAL, "cannot remove dir %s.", dir.c_str());
	// }
	if(mkdir(dir.c_str(), 0777) != 0){
		Logger::log(FATAL, "cannot create dir %s.", dir.c_str());
	}

}

void MemUtils::createNamedMmap(std::string name, size_t len){
	int fd = open(name.c_str(), O_RDWR | O_CREAT , 0644);
	if(-1 == fd ){
		Logger::log(FATAL, "cannot open named mmap %s ", name.c_str());
	}
	int err_code;
	if ((err_code = posix_fallocate(fd, 0, len )) != 0){
	  Logger::log(FATAL, "cannot allocate named mmap %s of size %d, error code  %d", name.c_str(), len, err_code);
	}
	if(close(fd) != 0 ){
		Logger::log(FATAL, "cannot close named mmap %s, ", name.c_str());
	}

}

void* MemUtils::registerMmap(std::string name, size_t len){
	int fd = open(name.c_str(), O_RDWR | O_CREAT , 0644);
	if(-1 == fd ){
		Logger::log(FATAL, "cannot open named mmap %s ", name.c_str());
	}
	void *res = mmap(NULL, len,
	     			PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
	if(MAP_FAILED == res){
		Logger::log(FATAL, "cannot mmap %s ", name.c_str());
	}
	if(close(fd) != 0 ){ // on linux, it is okay to close the file after the mmap is done.
		Logger::log(FATAL, "cannot close register mmap %s, ", name.c_str());
	}
	return res;
}

void MemUtils::memcpyNLC(void *dest, const void *src, size_t n, memcpyDir direction){
	if(GadeiParams::onGPU){
		if(direction == TORCH_TO_SCHEDULER){// device_to_host
			CudaUtils::memcpyDevice2Host(dest, src, n);
		}else if(direction == SCHEDULER_TO_TORCH){
			CudaUtils::memcpyHost2Device(dest, src, n);
		}else{
		    // TODO, weird branch
		}
	}else{
		// everything runs on CPU,
	    memcpy(dest, src, n);
	}
}

void MemUtils::memcpyNLC(void *dest, const void *src, size_t n, bool onGPU, memcpyDir direction){
	if(onGPU){
		if(direction == TORCH_TO_SCHEDULER){// device_to_host
			CudaUtils::memcpyDevice2Host(dest, src, n);
		}else if(direction == SCHEDULER_TO_TORCH){
			CudaUtils::memcpyHost2Device(dest, src, n);
		}else{
		    // TODO, weird branch
		}
	}else{
		// everything runs on CPU,
	    memcpy(dest, src, n);
	}
}

void MemUtils::memcpyNLC(void *dest, bool dstOnGPU, const void *src, bool srcOnGPU, size_t n){
	if(dstOnGPU && srcOnGPU){ // both on GPUs
		CudaUtils::cudaMemcpyDevice2Device(dest, src, n);
	}else if(!(dstOnGPU || srcOnGPU)){ // neither on GPU
		 memcpy(dest, src, n);
	}else if(dstOnGPU){// CPU (src) --> GPU (dst), host2device
		CudaUtils::memcpyHost2Device(dest, src, n);
	}else{ // GPU (src) --> CPU (dst)
		CudaUtils::memcpyDevice2Host(dest, src, n);
	}
}

void MemUtils::initCudaStreams(){
	if(GadeiParams::onGPU){
		CudaUtils::mycudaStreamCreateRecvStream();
		CudaUtils::mycudaStreamCreateSendStream();
	}else{
		std::cerr<<"running on CPU , cannot init cuda streams"<<std::endl;
	}
}

void MemUtils::memcpyNLCCudaStreamEnabled(void *dest, const void *src, size_t n, memcpyDir direction){
	if(GadeiParams::onGPU){
		if(direction == TORCH_TO_SCHEDULER){// device_to_host, send gradients
			CudaUtils::memcpyDevice2HostViaStream(dest, src, n);
		}else if(direction == SCHEDULER_TO_TORCH){ // host_to_device, recieve gradients
			CudaUtils::memcpyHost2DeviceViaStream(dest, src, n);
		}else{
		    // TODO, weird branch
		}
	}else{
		//std::cerr<<"running on CPU , cannot memcpy cuda streams"<<std::endl;
		// everything runs on CPU,
	    memcpy(dest, src, n);
	}
}

} /* namespace shmnlc */
