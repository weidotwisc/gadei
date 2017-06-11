UTILS_SRC := ./utils/MemUtils.cpp ./utils/CPUSyncUtils.cpp ./utils/MathUtils.cpp ./utils/GadeiParams.cpp ./utils/PerfTimer.cpp ./utils/Logger.cpp ./utils/CheckUtils.cpp
UTILS_OBJS := $(UTILS_SRC:%.cpp=%.o)

LUAI_SRC := ./luai/WorkerLuaI.cpp ./luai/PSLuaI.cpp ./luai/TSLuaI.cpp
LUAI_OBJS := $(LUAI_SRC:%.cpp=%.o)

LUAI_C_SRC := ./luai/cintf/TSLuaIC.cpp ./luai/cintf/PSLuaIC.cpp ./luai/cintf/WorkerLuaIC.cpp
LUAI_C_OBJS := $(LUAI_C_SRC:%.cpp=%.o)


CUDA_SRC := ./cuda/CudaUtils.cu
CUDA_OBJS := $(CUDA_SRC:%.cu=%.o)

GADEI_SRC := ./gadei/GadeiFactory.cpp ./gadei/GadeiC.cpp
GADEI_OBJS := $(GADEI_SRC:%.cpp=%.o)

GADEIFINE_SRC := ./gadei/gadeifine/GadeiFine.cpp ./gadei/gadeifine/GadeiGlobals.cpp ./gadei/gadeifine/PSProc.cpp ./gadei/gadeifine/WorkerProc.cpp
GADEIFINE_OBJS := $(GADEIFINE_SRC:%.cpp=%.o)

GADEIMAVG_SRC := ./gadei/gadeimodelavg/GadeiModelAvg.cpp ./gadei/gadeimodelavg/MAVGGlobals.cpp ./gadei/gadeimodelavg/MAVGPSProc.cpp ./gadei/gadeimodelavg/MAVGWorkerProc.cpp
GADEIMAVG_OBJS := $(GADEIMAVG_SRC:%.cpp=%.o)


GADEIP2P_SRC := ./gadei/gadeip2p/GadeiP2P.cpp ./gadei/gadeip2p/P2PGlobals.cpp  ./gadei/gadeip2p/P2PWorkerProc.cpp
GADEIP2P_OBJS := $(GADEIP2P_SRC:%.cpp=%.o)

GADEI_TESTER_SRC := ./gadei/tester/TesterGlobals.cpp ./gadei/tester/TestProc.cpp
GADEI_TESTER_OBJS := $(GADEI_TESTER_SRC:%.cpp=%.o)

DEBUG_MAIN_SRC := ./DebugMain.cpp
DEBUG_MAIN_OBJ := $(DEBUG_MAIN_SRC:%.cpp=%.o)

LIBDIR := lib

GADEILIB := $(LIBDIR)/libgadei.so
LUAILIB := $(LIBDIR)/libluai.so

ifdef ARCH
    arch=$(ARCH)
else
    arch=$(shell uname -p)
    ifeq ($(arch),unknown)
        arch=$(shell uname -m)
    endif
endif

CXX ?= g++
CC ?= gcc
NVCC ?= nvcc
GADEI_CXXFLAGS := $(CXXFLAGS) -std=c++11 -O3 -I$(CUDA_HOME)/include/ -I$(GADEI_HOME) -DNLC_PROFILE  -fopenmp -fpic -shared
GADEI_LDFLAGS := $(LDFLAGS) -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lpthread -lcudart -lcublas -fopenmp

ifeq ($(arch), ppc64le)
	# POWER8 LE
	GADEI_CXXFLAGS := $(GADEI_CXXFLAGS) -DPPC64LE
endif

ifeq ($(NLC_PLATFORM), MAC)
	# MAC
	GADEI_CXXFLAGS := $(GADEI_CXXFLAGS) -D__APPLE__
endif


LUAI_CXXFLAGS := $(CXXFLAGS) -std=c++11 -O3 -DHAS_CUTORCH -I$(CUDA_HOME)/include/ -I$(TORCH_HOME)/include/ -I$(TORCH_HOME)/include/TH -I$(TORCH_HOME)/include/THC -DNLC_PROFILE -I$(GADEI_HOME) -fopenmp -fpic -shared
LUAI_LDFLAGS := $(LDFLAGS) -L$(TORCH_HOME)/lib -L$(TORCH_HOME)/lib/lua/5.1 -L$(CUDA_HOME)/lib64 -lluaT -lluajit -lluaT  -lTH -ltorch -lnnx -limage  -lluaT  -lTH -ltorch -lnnx -limage -lpthread -lcudart -lcutorch -fopenmp -lcublas

#CXXFLAGS += -std=c++11 -O3 -DHAS_CUTORCH -I$(CUDA_HOME)/include/ -I$(TORCH_HOME)/include/ -I$(TORCH_HOME)/include/TH -I$(TORCH_HOME)/include/THC -DNLC_PROFILE -I$(GADEI_HOME) -fopenmp -fpic -shared
#LDFLAGS += -L$(TORCH_HOME)/lib -L$(TORCH_HOME)/lib/lua/5.1 -L$(CUDA_HOME)/lib64 -lluaT -lluajit -lluaT  -lTH -ltorch -lnnx -limage  -lluaT  -lTH -ltorch -lnnx -limage -lpthread -lcudart -lcutorch -fopenmp




ifeq ($(NLC_PLATFORM), local)
	#CXXFLAGS := -std=c++11 -O3  -I$(TORCH_HOME)/include/ -DNLC_PROFILE -I$(GADEI_HOME) -fopenmp -fpic -shared
	#LDFLAGS :=  -std=c++11 -fopenmp -O3 -L/home/weiz/torch/distro/install/lib -L/home/weiz/torch/distro/install/lib/lua/5.1 -L/usr/local/cuda-7.0/lib64 -lluaT -lluajit -lluaT  -lTH  -lnn  -ltorch -lnnx -limage  -lluaT  -lTH -lnn  -ltorch -lnnx -limage -lpthread -lcudart -fopenmp
	LUAI_CXXFLAGS := -std=c++11 -O3  -I$(TORCH_HOME)/include/ -DNLC_PROFILE -I$(GADEI_HOME) -fopenmp -fpic -shared
	LUAI_LDFLAGS :=  -std=c++11 -fopenmp -O3 -L/home/weiz/torch/distro/install/lib -L/home/weiz/torch/distro/install/lib/lua/5.1 -L/usr/local/cuda-7.0/lib64 -lluaT -lluajit -lluaT  -lTH  -lnn  -ltorch -lnnx -limage  -lluaT  -lTH -lnn  -ltorch -lnnx -limage -lpthread -lcudart -fopenmp
endif 

ifeq ($(NLC_PLATFORM), bluej)
	NVCCFLAGS := -I/usr/local/cuda/include/ 
endif




#%.o: %.cpp	
#	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@

#%.o: %.c	
#	$(CC)  $(CFLAGS) -c $< -o $@


./luai/%.o: ./luai/%.cpp
	$(CXX) $(LUAI_CXXFLAGS) -c $< -o $@
	
./luai/cintf/%.o: ./luai/cintf/%.cpp
	$(CXX) $(LUAI_CXXFLAGS) -c $< -o $@

./utils/%.o: ./utils/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@
	
./gadei/%.o: ./gadei/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@

./gadei/gadeifine/%.o: ./gadei/gadeifine/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@
	
./gadei/gadeimodelavg/%.o: ./gadei/gadeimodelavg/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@
	
./gadei/gadeip2p/%.o: ./gadei/gadeip2p/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@

./gadei/tester/%.o: ./gadei/tester/%.cpp
	$(CXX) $(GADEI_CXXFLAGS) -c $< -o $@

	
./cuda/%.o:	./cuda/%.cu
	$(NVCC) -m64 -c -Xcompiler -fPIC $(NVCCFLAGS)   $< -o $@
	
	
all:libgadei libluai

$(GADEILIB):	$(GADEI_OBJS) $(GADEIFINE_OBJS) $(GADEIMAVG_OBJS) $(GADEIP2P_OBJS) $(GADEI_TESTER_OBJS) $(UTILS_OBJS) $(CUDA_OBJS)	$(LIBDIR) 
	$(CXX) -m64 -fpic -shared $(GADEI_OBJS) $(GADEIFINE_OBJS) $(GADEIMAVG_OBJS) $(GADEIP2P_OBJS) $(GADEI_TESTER_OBJS) $(UTILS_OBJS) $(CUDA_OBJS) -o $@ $(GADEI_LDFLAGS) 

$(LUAILIB): $(LUAI_OBJS) $(LUAI_C_OBJS)
	$(CXX) -fpic -shared $(LUAI_OBJS) $(LUAI_C_OBJS) -o $@ $(LUAI_LDFLAGS) 

$(LIBDIR): $(GADEI_OBJS) $(GADEIFINE_OBJS) $(GADEIMAVG_OBJS) $(GADEI_TESTER_OBJS) $(UTILS_OBJS) $(CUDA_OBJS) 
	mkdir -p $(LIBDIR)

.PHONY: libgadei	
libgadei: $(GADEILIB)
	# echo $(GADEILIB)
	# $(CXX) -fpic -shared $(GADEI_OBJS) $(GADEIFINE_OBJS) $(GADEI_TESTER_OBJS) $(UTILS_OBJS) $(PS_OBJS) $(CLIENT_OBJS) $(LAUNCHER_OBJS) $(TESTER_OBJS) $(CUDA_OBJS) -o $(GADEILIB)
	
.PHONY: libluai
libluai: $(LUAILIB) 



clean:
	$(RM) -fr ./lib *.o ./utils/*.o ./luai/*.o ./luai/cintf/*.o  ./cuda/*.o ./gadei/*.o ./gadei/gadeifine/*.o ./gadei/gadeimodelavg/*.o ./gadei/gadeip2p/*.o ./gadei/tester/*.o 
