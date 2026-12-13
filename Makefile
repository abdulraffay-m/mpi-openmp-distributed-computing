CC     = gcc
MPICC  = mpicc
# -falign-loops=64 keeps hot-loop placement from skewing timings between programs
CFLAGS = -O2 -fopenmp -falign-loops=64 -Wall
BIN    = bin

PROGS = $(addprefix $(BIN)/,task1_1 task1_2 task1_3 task1_4 task2_1 task2_2 task2_3 task2_4 task3_1 task3_2 task3_3)

all: $(PROGS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/task1_1: matmul/openmp.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/task1_2: matmul/collective.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task1_3: matmul/ring_blocking.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task1_4: matmul/ring_nonblocking.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@

$(BIN)/task2_1: graph/openmp.c graph/graph_gen.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/task2_2: graph/allgather.c graph/graph_gen.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task2_3: graph/halo_exchange.c graph/graph_gen.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task2_4: graph/load_balanced.c graph/graph_gen.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@

$(BIN)/task3_1: training/collective_allreduce.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task3_2: training/ring_allreduce.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/task3_3: training/scaling.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@

clean:
	rm -rf $(BIN)

.PHONY: all clean
