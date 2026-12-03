SPU_CC      ?= spu-gcc
SPU_SIZE    ?= spu-size
PPE_CC      ?= gcc
LIBSPE2_INC ?= /usr/include
LIBSPE2_LIB ?= /usr/lib

all: spu/cell_vlm_spu.elf cell-vlm

spu/cell_vlm_spu.elf: spu/cell_vlm_spu.c include/cell_vlm_ipc.h
	$(SPU_CC) -O3 -std=c11 -Wall -Wextra spu/cell_vlm_spu.c -o $@
	$(SPU_SIZE) $@

ppe/stb_impl.o: ppe/stb_impl.c include/stb_image.h
	$(PPE_CC) -O2 -mcpu=cell -std=gnu11 -c ppe/stb_impl.c -o $@

cell-vlm: ppe/cell_vlm.c ppe/stb_impl.o include/cell_vlm_ipc.h include/stb_image.h
	$(PPE_CC) -O3 -mcpu=cell -maltivec -ffast-math -std=gnu11 -Wall -Wextra \
		-DUSE_CELL_SPE -I$(LIBSPE2_INC) ppe/cell_vlm.c ppe/stb_impl.o \
		-L$(LIBSPE2_LIB) -Wl,-rpath,$(LIBSPE2_LIB) -lspe2 -lpthread -lm -o $@

host-test: ppe/cell_vlm.c ppe/stb_impl.c include/cell_vlm_ipc.h include/stb_image.h
	gcc -O3 -std=gnu11 -Wall -Wextra ppe/cell_vlm.c ppe/stb_impl.c -lm -o cell-vlm-host

convert_smolvlm: tools/convert_smolvlm.c
	gcc -O3 -std=c11 -Wall -Wextra tools/convert_smolvlm.c -lm -o convert_smolvlm

clean:
	rm -f spu/cell_vlm_spu.elf ppe/stb_impl.o cell-vlm cell-vlm-host convert_smolvlm
