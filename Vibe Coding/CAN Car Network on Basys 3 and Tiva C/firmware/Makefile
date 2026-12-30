# make         build ../build/firmware/ecu.bin
# make flash   program the LaunchPad with lm4flash
B     := ../build/firmware
CPU   := -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16
CFLAGS := $(CPU) -O2 -g3 -std=c11 -Wall -Wextra -Wconversion -Wno-sign-conversion -Werror -ffunction-sections -fdata-sections -fstack-usage
LDFLAGS := $(CPU) -T tm4c123.ld -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -Wl,-Map=$(B)/ecu.map
OBJS := $(addprefix $(B)/,main.o can.o app.o isotp.o uds.o startup.o)

$(B)/ecu.bin: $(B)/ecu.elf
	arm-none-eabi-objcopy -O binary $< $@
$(B)/ecu.elf: $(OBJS) tm4c123.ld
	arm-none-eabi-gcc $(LDFLAGS) $(OBJS) -o $@
	arm-none-eabi-size $@
$(B)/%.o: %.c $(wildcard *.h) Makefile | $(B)
	arm-none-eabi-gcc $(CFLAGS) -c $< -o $@
$(B):
	mkdir -p $@
flash: $(B)/ecu.bin
	lm4flash $<
clean:
	rm -f $(B)/*
.PHONY: flash clean
