LAUNCHER_MAIN_SRC := ./launchermain.c
LAUNCHER_MAIN_OBJ := $(LAUNCHER_MAIN_SRC:%.c=%.o)

TESTER_MAIN_SRC := ./testermain.c
TESTER_MAIN_OBJ := $(TESTER_MAIN_SRC:%.c=%.o)

PS_MAIN_SRC := ./psmain.c
PS_MAIN_OBJ := $(PS_MAIN_SRC:%.c=%.o)

LEARNER_MAIN_SRC := ./learnermain.c
LEARNER_MAIN_OBJ := $(LEARNER_MAIN_SRC:%.c=%.o)



GADEILIB_DIR := $(GADEI_HOME)/lib
GADEILIB := $(GADEILIB_DIR)/libgadei.so

LUAILIB_DIR := $(GADEI_HOME)/lib
LUAILIB := $(LUAILIB_DIR)/libluai.so

CC := gcc
CFLAGS += -O3 -std=c99 -I$(GADEI_HOME) 
LDFLAGS += -L$(TORCH_HOME)/lib -L$(TORCH_HOME)/lib/lua/5.1 -L$(CUDA_HOME)/lib64 -lluaT -lluajit -lluaT  -lTH -ltorch -lnnx -limage  -lluaT  -lTH -ltorch -lnnx -limage -lpthread -lcudart -fopenmp -L$(GADEILIB_DIR) -lgadei -L$(LUAILIB_DIR) -lluai -lstdc++ -lcublas

ifneq ($(NLC_PLATFORM), local)
	LDFLAGS += -lcutorch 
endif 

all: launchermain psmain learnermain

launchermain: $(LAUNCHER_MAIN_OBJ)
	$(CC) $(CFLAGS) $(LAUNCHER_MAIN_OBJ) $(LDFLAGS) -o $@
	
# testermain: $(TESTER_MAIN_OBJ)
# 	$(CC)  $(TESTER_MAIN_OBJ) $(LDFLAGS) -o $@
	
psmain: $(PS_MAIN_OBJ)
	$(CC)  $(CFLAGS) $(PS_MAIN_OBJ) $(LDFLAGS) -o $@

learnermain: $(LEARNER_MAIN_OBJ)
	$(CC)  $(CFLAGS) $(LEARNER_MAIN_OBJ) $(LDFLAGS) -o $@

clean:
	$(RM) -fr *.o launchermain testermain psmain learnermain
