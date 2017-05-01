/*
 * GadeiParams.cpp
 *
 *  Created on: Mar 15, 2016
 *      Author: weiz
 */

#include "GadeiParams.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdlib.h>
#include "utils/Logger.h"

namespace gadei {
std::string GadeiParams::jobID = "ANON";
std::string GadeiParams::shmRootDir = "/dev/shm/ANON";
int GadeiParams::numWorker = 4;

size_t GadeiParams::numEpochs = 0 ;
size_t GadeiParams::miniBatchSize = 0;

size_t GadeiParams::totalUpdateTimes = 0;
size_t GadeiParams::modelSize = 0; // model size in bytes
size_t GadeiParams::modelElemNum = 0; // model number of elements
bool GadeiParams::onGPU = false;
bool GadeiParams::testOnGPU = false;
int GadeiParams::testFreq = 0;
OptLevel GadeiParams::optLevel = LEVEL2; // changed to default LEVEL2, i.e. ASPLOS submission version
int GadeiParams::psUpdateRule = ASGD; // by default the update rule is ASGD
size_t GadeiParams::updateTimesPerEpoch = 0;
bool GadeiParams::fastcheck = false;
int GadeiParams::psOmpThdNum = 4;
int GadeiParams::testOmpThdNum = 1;
PSAddLevel GadeiParams::psAddLevel = PS_ADD_LEVEL0;
bool GadeiParams::lockfree = false;
std::map<int, int> GadeiParams::deviceIDMap;
bool GadeiParams::deviceIDMapSpecified = false;
role g_role = LAUNCHER;
int GadeiParams::ci = 1; //by default, the CI is 1
void GadeiParams::infer(){
	GadeiParams::updateTimesPerEpoch = GadeiParams::totalUpdateTimes / GadeiParams::numEpochs;
	GadeiParams::shmRootDir = "/tmp/shm/" + GadeiParams::jobID;
}

void GadeiParams::initFromFile(std::string confFile){
	std::string line;
	int i=0;
	std::fstream fhandle;
	fhandle.open(confFile.c_str(), std::ios::in);
	if (fhandle){
		while (!fhandle.eof()){
			getline(fhandle,line);
			if(line.empty()){
				// skip the line
			}else if(line.at(0) == '#'){
				// do nothing skip
			}else{
				parseKVLine(line);
			}
			i++;
		}
	}
	fhandle.close();
	infer();
}

void GadeiParams::parseKVLine(std::string line){
	std::istringstream iss(line);
	std::string key;
	std::string value;
	std::getline(iss, key, '=');
	std::getline(iss, value);

	if(key.compare("numEpochs") == 0){ // handle number of Labels
		GadeiParams::numEpochs = atoi(value.c_str());
	}else if(key.compare("miniBatchSize") == 0){
		GadeiParams::miniBatchSize = atoi(value.c_str());
	}else if(key.compare("totalUpdateTimes") == 0){
		GadeiParams::totalUpdateTimes = atol(value.c_str());
	}else if(key.compare("modelSize") == 0){
		GadeiParams::modelSize = atol(value.c_str());
	}else if(key.compare("modelElemNum") == 0){
		GadeiParams::modelElemNum = atol(value.c_str());
	}else if(key.compare("onGPU") == 0){
		int tmp = atoi(value.c_str());
		GadeiParams::onGPU = ((tmp == 0) ? false:true);
		std::cout<<"on GPU :"<<GadeiParams::onGPU<<std::endl;
	}else if(key.compare("testOnGPU") == 0){
		int tmp = atoi(value.c_str()); // use 0 to denote false, otherwise true
		GadeiParams::testOnGPU = ((tmp == 0) ? false:true);
		std::cout<<"test on GPU"<<GadeiParams::testOnGPU<<std::endl;
	}else if(key.compare("testFreq") == 0){
		GadeiParams::testFreq = atoi(value.c_str());
	}else if(key.compare("optLevel") == 0){
		int tmp = atoi(value.c_str());
		switch(tmp){
		case 0:
			GadeiParams::optLevel = LEVEL0;
			break;
		case 1:
			GadeiParams::optLevel = LEVEL1; // update in place
			break;
		case 2:
			GadeiParams::optLevel = LEVEL2; // stage memories on GPU
			break;
		case 3:

		default:
			std::cerr<<"OptLevel "<<tmp<<" is not supported!"<<std::endl;
			break;
		}
	}else if(key.compare("fastcheck") == 0){
		if(value.compare("true") == 0){
			GadeiParams::fastcheck = true;
		}
	}else if(key.compare("psOmpThdNum") == 0){
		int tmp = atoi(value.c_str());
		GadeiParams::psOmpThdNum = tmp;
	}else if(key.compare("testOmpThdNum") == 0){
		int tmp = atoi(value.c_str());
		GadeiParams::testOmpThdNum = tmp;
	}
	else if(key.compare("lockfree") == 0){
	  if(value.compare("true") == 0){
	    GadeiParams::lockfree = true;
	  }
	}else if(key.compare("psAddLevel") == 0){
		int tmp = atoi(value.c_str());
		switch(tmp){
		case 0:
			GadeiParams::psAddLevel = PS_ADD_LEVEL0; // unroll loop omp
			break;
		case 1:
			GadeiParams::psAddLevel = PS_ADD_LEVEL1;  // SSE, omp
			break;
		case 2:
			GadeiParams::psAddLevel = PS_ADD_LEVEL2; // SSE, thd
			break;
		case 3:
			GadeiParams::psAddLevel = PS_ADD_LEVEL3; // SSE, thd, cache-aware
			break;
		default:
			std::cerr<<"psAddLevel "<<tmp<<" is not supported!"<<std::endl;
			break;
		}
	}else if(key.compare("deviceIDMap") == 0){
		buildDeviceIDMap(value);
		deviceIDMapSpecified = true;
	}else if(key.compare("jobID") == 0){
		GadeiParams::jobID = value;
	}else if(key.compare("numWorker") == 0){
		GadeiParams::numWorker = atoi(value.c_str());
	}else if(key.compare("psUpdateRule") == 0){
	   if(value.compare("ASGD") == 0){
	       GadeiParams::psUpdateRule = ASGD;    
	   }else if(value.compare("MAVG") == 0){
	        GadeiParams::psUpdateRule = MAVG;
	   }else if(value.compare("CMAVG") == 0){
		   GadeiParams::psUpdateRule = CMAVG;
	   }else if(value.compare("P2P") == 0){
	     	   GadeiParams::psUpdateRule = P2P;
	   }else{
	       Logger::log(WARNING, "GadeiParams of key psUpdateRule with an unknown value: %s", value.c_str());
	   }
	}
	else{
	  Logger::log(WARNING," GadeiParams Unknown key %s", key.c_str());
	}

}
/**
 * @param val looks like: "0:0,1:0,2:1,3:1,4:2,5:2,6:3,7:3" (pack 8 learners on 4 GPUs)
 */
void GadeiParams::buildDeviceIDMap(std::string val){
	std::vector<std::string> mappingGroup = split(val, ',');
	for(std::vector<std::string>::iterator sit = mappingGroup.begin(); sit != mappingGroup.end(); ++sit){
		std::vector<std::string> mapping = split(*sit, ':');
		int workerID = atoi(mapping.at(0).c_str());
		int deviceID = atoi(mapping.at(1).c_str());
		deviceIDMap[workerID] = deviceID;
	}
}

std::vector<std::string> GadeiParams::split(const std::string &s, char delim) {
	std::vector<std::string> elems;
    std::stringstream ss(s);
    std::string item;
    while(std::getline(ss, item, delim)) {
      if(!item.empty()){
    	  elems.push_back(item);
      }
    }
    return elems;
}

std::string GadeiParams::getSHMRootDir(){
	return GadeiParams::shmRootDir;
}

std::string GadeiParams::getSHMFieldDir(std::string fieldName){
	return GadeiParams::shmRootDir + "/" + fieldName;
}

void GadeiParams::setCI(int ci){
	GadeiParams::ci = ci;
}

void GadeiParams::setMiniBatchSize(int mu){
	GadeiParams::miniBatchSize = mu;
}

} /* namespace shmnlc */
