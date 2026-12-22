# make         build build/motor.bin
# make flash   program the LaunchPad with lm4flash
BAUD  ?= 921600
B     := ../build/firmware
CPU   := -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16
CFLAGS := $(CPU) -O2 -g3 -std=c11 -Wall -Wextra -Wdouble-promotion -Werror -ffunction-sections -fdata-sections \
          -ffp-contract=off -fno-math-errno -fstack-usage -DBAUD=$(BAUD)u
LDFLAGS := $(CPU) -T tm4c123.ld -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -Wl,-Map=$(B)/motor.map
OBJS := $(addprefix $(B)/,main.o control.o startup.o)

$(B)/motor.bin: $(B)/motor.elf
	arm-none-eabi-objcopy -O binary $< $@
$(B)/motor.elf: $(OBJS) tm4c123.ld
	arm-none-eabi-gcc $(LDFLAGS) $(OBJS) -lm -o $@
	arm-none-eabi-size $@
$(B)/%.o: %.c control.h tm4c.h Makefile | $(B)
	arm-none-eabi-gcc $(CFLAGS) -c $< -o $@
$(B):
	mkdir -p $@
flash: $(B)/motor.bin
	lm4flash $<
clean:
	rm -rf $(B)
.PHONY: flash clean
