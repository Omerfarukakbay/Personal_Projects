# CAN Car Network on Basys 3 and Tiva C

**Goal:** the Tiva C is a control unit (ECU) that answers diagnostic requests, written in C. The Basys 3 is the rest of the car: a CAN controller written from scratch in Verilog,
other participants, faults on demand, and a bus monitor on the VGA screen.

**Result:** both boards talk over a real CAN bus. In a 10-minute test with 29,038 deliberately disturbed bits, no message was lost and every diagnostic request was answered correctly.
The bus runs without a PC; the FPGA draws the live monitor, and a USB mouse breaks and repairs things.

*A vibe-coding project: made by Claude (AI) for Ömer Faruk Akbay in December 2026. [Explanation video, 8:48](video/can_network.mp4).*

Chapters of the video:

- 0:00 What this is
- 0:39 Who does what
- 1:24 Two boards, two cables
- 1:50 One message, bit by bit
- 2:35 When two want to speak
- 3:12 Listening at the right moment
- 3:48 What happens when a bit is wrong
- 4:28 The control unit: trust nobody
- 5:05 Talking to the workshop
- 5:44 The live monitor
- 6:12 Breaking things
- 6:58 What was measured
- 7:40 The bugs
- 8:19 Limits and end

## The monitor

![Monitor, brakes silent](docs/images/monitor.png)

The FPGA draws this picture itself on the VGA port (800 x 600). No PC is needed: the car drives, and a small tester in the FPGA (`rtl/tester.v`) reads the ECU's fault memory twice a second.

- **Left click** on a button breaks something or repairs it, **right click** repairs everything, the **wheel** changes the vehicle speed (2 km/h per notch).
- "One message, bit by bit" shows the real signal with its fields. A disturbed message is caught at once, with the disturbed bit in white and the error signal in red. Bits without a coloured background are stuff bits.
- "The car sends" and "the ECU says" are two different things: with a broken message the ECU answers "no speed" instead of showing a wrong value.

The pictures here are not photos. `sim/screen.cpp` computes them from the real Verilog, with the ECU's real C code on the other end of the bus and a model of the mouse.

## How it is built

```
 PC ──USB── Basys 3 (FPGA)                                              Tiva C (ECU)
            G  gateway: sends frames for the PC                         CAN controller of the chip (commercial)
            V  the car: engine 0x0C0 / 10 ms, brakes 0x1A0 / 20 ms      can.c    driver, interrupt
            M  monitor: only listens, reports everything      bus       isotp.c  long messages in 8-byte frames
            vga_bus: the monitor picture, tester: reads faults
            injector: inverts one chosen bit               <───────>    uds.c    diagnosis (0x7E0 -> 0x7E8)
            recorder: raw bus for an outside decoder                    app.c    speed warning, status 0x2A0 / 20 ms
```

G, V and M are three copies of the controller `rtl/can_core.v`. The FPGA joins all transmit lines (one 0 wins), as a real CAN bus does.

The ECU watches the vehicle speed and warns above a limit. It trusts a value only if it arrives in time, with a correct CRC and a moving message counter.
Everything else becomes a stored fault that a workshop tester can read. The limit can be changed with diagnosis after unlocking.

**Wiring:** the Tiva C stands in Pmod JC (position 1 in the [plug guide of the motor test bench](../Motor%20Control%20HIL%20on%20Basys%203%20and%20Tiva%20C/connect/README.md)). Two cables on the Tiva C: PB5 to PD1 and PB4 to PD0, see the picture.
Power order: Tiva C first, Basys 3 last; switch off the Basys 3 first. `host/check_cables.tcl` tests the cables without driving a pin.

![Two cables](docs/images/link.png)

## Why this project

- Job ads for junior embedded developers in Germany ask for C, unit tests, bus systems such as CAN, and debugging with a logic analyzer. This project is exactly that combination.
- A CAN controller is a demanding FPGA design: bit timing, resynchronisation between different clocks, arbitration, error handling.
- The results can be judged from outside: the Tiva C contains a commercial CAN controller, and the logic analyzer software has its own CAN decoder.

Ideas that were compared and not chosen now: image AI on the FPGA (closer to the later FPGA goal, further from the first job), an own real-time operating system (good, but hard to judge independently), an own RISC-V processor (many public examples).

## What works

| Part | Test | Judge | Result |
|---|---|---|---|
| CAN controller `rtl/can_core.v`, 500 kbit/s, standard and extended frames | 8,400 random frames between two controllers with 0.3 % clock difference (0.01 % in two runs), 143 disturbances | own testbench | 0 lost, 0 wrong, 1 repeated as the standard allows |
| | 1,800 data frames, simulated bus | sigrok CAN decoder | 0 differences |
| | 15,594 frames on the real FPGA (3 s), measured at the pin | logic analyzer + sigrok CAN decoder | 0 wrong, 0 missing, all acknowledged |
| Application `firmware/app.c` | 18 checks of the exact limits, 200,000 random messages | own test program | all pass, 100 % of the lines executed |
| Transport `firmware/isotp.c` (ISO 15765-2) | 240 messages of 1 to 512 bytes, 5 flow control settings, 21 fault cases | python-can-isotp | all pass |
| Diagnosis `firmware/uds.c` (ISO 14229-1: sessions, read, write, security access, fault memory, reset) | 31 checks, 200,000 random requests, 200,000 random frames | udsoncan, undefined-behaviour sanitizer | all pass, 100 % of the lines executed |
| FPGA design with a second controller in place of the Tiva C | 17 checks in simulation, and a mouse with wheel, without wheel and an old one | own testbench | all pass |
| **Complete system on the real boards** | 38 checks, 10 minutes of endurance | udsoncan, python-can-isotp, sigrok, the Tiva's commercial controller | all pass, see below |

### Results on the real boards

| What | Result |
|---|---|
| 10 minutes of driving, diagnosis and random disturbances | 323,327 frames, 29,038 inverted bits, 29,038 requests answered correctly, 0 messages lost or doubled, 0 faults stored by mistake |
| Answer to a diagnostic request (FPGA clock) | longest 0.71 ms, the ECU promises 50 ms |
| 6,000 frames in bursts, about 95 % bus load | the Tiva C received all of them, 0 errors |
| 1,269 frames recorded on the wire, read by sigrok's decoder | 0 differences |
| One inverted bit in 17 different places of a frame | always noticed and repeated, nothing lost or doubled |
| A node whose every frame is destroyed | leaves the bus after exactly 32 errors, both the Tiva's controller and `can_core` |
| Missing, damaged or frozen messages from the car | right fault stored in 6 of 6 cases, the other value stays valid |
| Computing time in the ECU | interrupt at most 1.9 us, main loop at most 129 us |

All values: `results/system.json`. The USB cable of the Basys 3 dropped out in two earlier runs, which ended them; this is the first complete 10-minute run with the monitor.

**The monitor on real hardware:** the picture, both mouse buttons and the wheel were tried by hand on a VGA monitor. `results/mouse_session.txt` is the recording of the bus during that session: every fault button had its effect, all five fault types were stored and then cleared.

## Bugs that the tests found

1. **CAN controller:** a start bit arriving in the same clock cycle as the sample point (or one later) was read twice. Only visible because the simulated controllers have different clocks.
2. **CAN controller:** after a *passive* error flag the error counter rose at the 2nd dominant bit instead of the 8th. The node would have switched itself off too early.
3. **ECU:** while it was off the bus itself, it blamed the engine unit for missing messages. It appeared only sometimes, in a long test on the real boards.
4. **Test setup:** the gateway was also the observer, and went blind for 3 ms whenever it had to leave the bus. Now a separate monitor listens.
5. **Test script:** it left a diagnostic session open, and the tester in the FPGA kept it alive by asking twice a second. A tester has to close what it opens.

## Limits

- Without a CAN transceiver: both boards are connected directly with 3.3 V signals, so this is not a bus for long cables.
- Only 500 kbit/s was tested. The driver of the Tiva C uses standard identifiers only.
- Fault memory and limit survive a reset, but not a power cycle.
- Overload frames were not provoked on purpose. The security key is a demonstration, not a secret.

## Run it

```bash
sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi lm4flash openocd sigrok-cli sigrok-firmware-fx2lafw ffmpeg
scripts/get_tools.sh                     # open-source FPGA tools and Python packages, about 5 GB
scripts/load.sh                          # loads both boards with the ready-made files (FPGA first, then the Tiva C)
```

Build it yourself: `scripts/build_lab.sh`, `make -C firmware`, then `scripts/load.sh build`.

## Run the tests

```bash
.venv/bin/python host/test_system.py 600 # both real boards, 600 s of endurance
.venv/bin/python host/watch.py 60        # only listens: writes down what the mouse does
scripts/sim_lab.sh                       # complete FPGA design and the mouse in simulation
scripts/sim_can.sh                       # CAN controller in simulation, about 5 minutes
.venv/bin/python host/test_ecu.py        # diagnosis and transport in C against independent Python implementations
.venv/bin/python host/test_app.py        # the ECU's application: exact limits
scripts/build_screen.sh                  # the monitor picture computed from the Verilog: build/screen <script> <prefix>
```

`rtl/selftest_top.v` with `host/check_selftest.py` is the first self-test of the CAN controller, without the Tiva C.
**Never load `selftest_top` while the two cables are connected:** it drives JC9, and so does the Tiva C with the ECU program. It needs the cables removed and the logic analyzer on PD1.

## Folders

| Folder | Content |
|---|---|
| `rtl/` | Verilog: CAN controller, car, tester, fault injection, monitor |
| `firmware/` | C for the Tiva C: driver, transport, diagnosis, application. No libraries |
| `host/` | tests on the PC |
| `sim/` | testbenches and the monitor simulation |
| `results/` | measured results |
| `prebuilt/` | ready-made files for both boards |

The font of the monitor is Terminus (SIL Open Font License, `rtl/font_LICENSE.txt`).
