# Motor Control Hardware-in-the-Loop on Basys 3 and Tiva C

**The FPGA is the motor, the microcontroller is the controller. Two boards, one closed loop, checked bit for bit against simulation.**

![Monitor picture drawn by the FPGA](docs/images/monitor.png)

*The FPGA draws this picture itself on a VGA monitor. A jammed rotor was recognised and switched off after 258 ms (picture computed from the Verilog with recorded hardware data).*

[▶ The long explanation video](video/motor_hil_explained.mp4) (9:11, synthetic voice). Chapters:

- 0:00 What this is
- 0:39 Why test without a motor
- 1:18 Who does what
- 1:56 Plugging two boards together
- 2:48 Inside the FPGA: the motor
- 3:38 Inside the FPGA: the sensors
- 4:08 Inside the microcontroller: three loops
- 4:51 One control period, step by step
- 5:38 Recognising failures
- 6:24 The picture without a computer
- 7:00 Proof, bit by bit
- 7:43 Mistakes that the test bench found
- 8:22 Results and limits
- 8:54 Try it yourself

[▶ Video of the first version](video/motor_hil.mp4) (3 minutes; it shows the USB mode, before the boards were plugged together.)

> **This is a vibe-coding project.** The code, tests, documentation and video were written by an AI (Claude Opus 5.6 in Claude Code),
> working on its own on the connected boards after short briefings by Ömer Faruk Akbay, who also had the idea of plugging the boards together directly. It extends the hand-written FPGA projects
> in this repository ([UART](../../Embedded%20Systems/UART%20Echo%20on%20Basys%203%20FPGA), [MAC and dot16](../../Embedded%20Systems/MAC%20and%20Dot16%20on%20Basys%203%20FPGA)).
> All hardware numbers below were measured on the two real boards; what was only simulated is marked as such.

---

## What it does

Testing a motor controller on a real motor is slow and can destroy hardware. In industry the motor is therefore often replaced by a
real-time simulator: *hardware-in-the-loop* (HIL) testing. This project builds a small one:

- **Basys 3 (Artix-7, Verilog):** solves the equations of a 24 V DC motor in 1 µs steps, including PWM ripple, friction, load, a
  4096-count encoder, a 12-bit current sensor with noise, and faults that can be switched on.
- **Tiva C LaunchPad (Cortex-M4F, bare-metal C):** controls position, speed and current at 10 kHz and must recognise every fault.
- **PC (Python):** runs the test campaign and shows a live dashboard. In real-time operation it is not needed.

There are two ways to run it:

| | Direct link (real time) | USB lockstep (exact) |
|---|---|---|
| Connection | Tiva C plugged straight into Pmod JC, no wires | both boards on USB, the PC forwards the messages |
| Speed | real time, 10,000 control periods per second | 20 to 40 times slower |
| Good for | real signals, timing, long runs | comparing every single bit with the simulation |

```mermaid
flowchart LR
  subgraph FPGA["Basys 3 · Verilog"]
    PWM["PWM 20 kHz"] --> M["DC motor<br/>1 µs steps, one DSP48E1"]
    M --> ENC["encoder"] & ADC["12-bit current ADC"]
    F["fault injection"] -.-> ENC & ADC & M
  end
  subgraph MCU["Tiva C · C"]
    OBS["encoder tracking"] --> POS["position 1 kHz"] --> SPD["speed 1 kHz"] --> CUR["current 10 kHz"]
    SUP["supervision"] -.->|bridge off| CUR
  end
  ENC & ADC -->|"SENSE frame"| PC(("PC<br/>forwards<br/>and logs")) --> OBS
  CUR -->|"STEP frame: duty"| PC --> PWM
```

## Results over the direct link (real time)

**9 of 9 scenarios pass. In a 2-minute endurance run with changing speed and load, 1,206,138 control periods ran without one damaged message or lost encoder count.**

| Scenario | Measured | Limit | Largest speed difference to the simulation |
|---|---|---|---|
| Speed step to 200 rad/s, then 4 A load | 0.86 % overshoot, settled in 31.6 ms, load recovered in 8.9 ms | 5 %, 60 ms, 20 ms | 1.2 rad/s |
| Hot winding (resistance +40 %) | 0.89 % overshoot, settled in 31.9 ms | 5 %, 60 ms | 1.1 rad/s |
| Current step to 5 A, rotor held | 90 % after 0.4 ms, 2.1 % overshoot | 1 ms, 10 % | |
| Position, two turns | settled in 108.5 ms, no overshoot | 130 ms, 4 counts | 1.7 rad/s |
| Fault: encoder cable cut | ENCODER, bridge off after 9.3 ms | 30 ms | 1.3 rad/s |
| Fault: encoder line A stuck | ENCODER, 9.3 ms | 30 ms | 1.4 rad/s |
| Fault: current sensor dead | SENSOR, 11.1 ms | 50 ms | 9.0 rad/s (without current feedback the loop oscillates, small timing differences grow) |
| Fault: rotor jammed | STALL, 257.7 ms | 300 ms | 1.4 rad/s |
| Fault: supply drops to 14 V | UNDERVOLT, within one period | 1 ms | 1.7 rad/s |

![Measured in real time and simulated](docs/images/direct_speed.png)

**Checked from outside with a logic analyzer** (24 MHz, 5,000 control periods): control period 100.01 µs (99.75 to 100.25), PWM 20.00 kHz, sampling 1.0 µs after the centre of the PWM pulse and constant to 0.3 µs,
interrupt 19 to 21 µs of the 100 µs available. After the decisive sample the bridge is off in 18 µs, and no further PWM pulse follows:

![Logic analyzer recording of a shutdown](docs/images/logic_fault.png)

## Results over USB (bit-exact)

**13 of 13 scenarios pass on the hardware. 22,600 control periods (2.26 million motor steps), 0 differences between the boards and the simulation.**

"Bit-exact" compares every logged value of every control period: the motor's current, speed and position inside the FPGA, both
sensor values, and the controller's duty, state, faults, speed estimate and references.

| Scenario | Measured on the boards | Limit | Bit-exact |
|---|---|---|---|
| Current steps, +5 A then -5 A | rise time to 90 %: 1.00 ms<br>overshoot: 6.68 %<br>settling to 5 %: 1.50 ms | <= 1 ms<br><= 10 %<br><= 3 ms | 500 / 500 |
| Speed step to 200 rad/s, then a 4 A load | overshoot: 0.72 %<br>settling to 2 %: 32.10 ms<br>steady-state error: 0.07 rad/s<br>speed dip at 4 A load: 25.45 rad/s<br>load recovery to 2 %: 8.70 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |
| Full-speed reversal | reversal +300 to -300 settled in: 81.00 ms<br>peak current: 4.39 A | <= 100 ms<br><= 12 A | 2000 / 2000 |
| Position: two turns forward, then back | overshoot: 0.00 counts<br>two turns settled in: 109.10 ms<br>final error: 2.77 counts | <= 4 counts<br><= 130 ms<br><= 4 counts | 3300 / 3300 |
| Hot winding (resistance +40 %) | overshoot: 0.81 %<br>settling to 2 %: 32.30 ms<br>steady-state error: 0.06 rad/s<br>speed dip at 4 A load: 26.35 rad/s<br>load recovery to 2 %: 8.60 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |
| Double inertia | overshoot: 5.10 %<br>settling to 2 %: 39.60 ms<br>steady-state error: 0.10 rad/s<br>speed dip at 4 A load: 17.89 rad/s<br>load recovery to 2 %: 14.20 ms | <= 8 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 25 ms | 2000 / 2000 |
| Fault: encoder cable breaks | detected within: 9.20 ms | <= 30 ms | 1200 / 1200 |
| Fault: encoder line A stuck low | detected within: 9.20 ms | <= 30 ms | 1200 / 1200 |
| Fault: current sensor dead | detected within: 11.30 ms | <= 50 ms | 1200 / 1200 |
| Fault: rotor jammed | detected within: 257.90 ms | <= 300 ms | 4000 / 4000 |
| Fault: supply drops to 14 V | detected within: 0.00 ms | <= 1 ms | 1000 / 1000 |
| Fault: current sensor offset at start-up | detected within: 6.40 ms | <= 10 ms | 200 / 200 |
| Speed step again, over a damaged serial link | overshoot: 0.72 %<br>settling to 2 %: 32.10 ms<br>steady-state error: 0.07 rad/s<br>speed dip at 4 A load: 25.45 rad/s<br>load recovery to 2 %: 8.70 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |

![Speed step and load, measured on the boards](docs/images/speed_step.png)

| | |
|---|---|
| FPGA resources | 5540 LUT positions (27 %), 2544 flip-flops, 11 DSP48E1 (the motor needs 1), 14 of 50 block RAMs (monitor and recorder) |
| FPGA timing | 119 MHz possible, 100 MHz needed (estimate by nextpnr, not Vivado sign-off) |
| Motor step | 21 of 100 clock cycles |
| Control step on the Tiva C | at most 606 cycles = 7.6 µs of the 100 µs available |
| Firmware size | 6.7 KB flash, 0.5 KB static RAM |
| Fixed-point error of the motor model | 11 mA and 0.07 rad/s against double-precision RK4 |
| FPGA alone, random commands, faults and motors | 600,000 motor steps, 0 differences |

## How it works

### Plugged together without wires

The Tiva C has pins, the Basys 3 has sockets with the same spacing. A small physical simulation ([`connect/`](connect/)) tried all 576 ways to plug them together and checked
collisions, voltages and usable signals: **14 work, 188 would put 5 V on the FPGA or short something.** The project uses position 1.

![Connection guide](docs/images/connect.png)

| Signal | Tiva C | Basys 3 | Direction |
|---|---|---|---|
| PWM, 20 kHz | PB6 | JC8 (M19) | Tiva → FPGA |
| Direction | PB7 | JC9 (P17) | Tiva → FPGA |
| Bridge enable | PC7 | JC2 (M18) | Tiva → FPGA |
| SAMPLE: "measure now", its pulse width also carries the controller state | PA4 | JC7 (L17) | Tiva → FPGA |
| Encoder A, B | PC5, PC6 | JC4 (P18), JC3 (N17) | FPGA → Tiva |
| Current and supply voltage, 10 Mbaud with CRC-8 | PD6 | JC1 (K17) | FPGA → Tiva |

> **Power order: Tiva C first, Basys 3 last. When switching off: Basys 3 first.** PB3 and PE0 of the Tiva touch the 3.3 V of the Basys 3. If only the Basys 3 is on, current flows into the unpowered Tiva through these pins.
> PC4 and PF0 touch ground, so the firmware must never use these four pins as outputs. Another program on the Tiva may do that: **unplug the boards before flashing something else.**

### The monitor ([`rtl/vga_scope.v`](rtl/vga_scope.v))

800 x 600 at 72 Hz, drawn by the FPGA without a processor: two curves with the smallest and largest value of every column (so the PWM ripple is visible), a rotor, numbers and the diagnosis that the Tiva reports.
Switches SW0 to SW7 or a click with a USB mouse break something; SW8 and SW9 change the time scale.


### The exact loop over USB (lockstep)

In this mode each message advances the motor by exactly one control period of 100 µs, then the FPGA waits.
USB delays therefore cannot change the result, and every run can be repeated exactly. The price: motor time runs roughly 20 to 40 times slower
than real time (250 to 500 control periods per second).

```
A5 | type | length | sequence number (2) | data | CRC-16 (2)
```

The PC forwards the frames unchanged, so the CRC protects the full path from board to board. If a frame is lost, the PC sends it again.
A board that already handled this sequence number **repeats its stored answer instead of calculating again**, so nothing happens twice.
The test *damaged serial link* flips random bits: 178 damaged bytes, 177 repeats, identical result.

### The motor on one DSP slice ([`rtl/plant.v`](rtl/plant.v))

```
i     += dt/L * (V - R*i - K*w)
w     += dt/J * (K*i - T_load - B*w)  -/+ friction (with real standstill)
theta += dt * w
```

All 8 products share one pipelined 25x18-bit multiply-accumulate. States have 48 to 56 bits. The PWM signal is measured by counting
how many of 100 clocks it was high in each microsecond, so the 20 kHz ripple is part of the simulation. All motor parameters can be changed while it runs.

### The controller ([`firmware/control.c`](firmware/control.c))

The file has no hardware access. The same source runs on the Tiva C and, compiled for the PC, in the simulation. Single-precision floats
without fused multiply-add give identical bits on both.

The supervision compares the encoder speed with a second estimate from voltage and current (back-EMF). If they disagree, a sensor is
broken: if the encoder stands still it is the encoder, otherwise it is reported as a sensor fault. The bridge is then opened until the fault is cleared.

## Mistakes the test bench found

**A broken encoder sometimes got the wrong name.** Only the real-time runs showed it: the controller asked "did the encoder move?" at fixed 5 ms marks, so depending on the moment of the failure
it reported a sensor fault instead of an encoder fault (12 to 16 % of the moments at 200 and 300 rad/s, in simulation). Now it measures the time since the last movement: 300 of 300 moments are named correctly ([`host/check_phase.py`](host/check_phase.py)).

**A dead current sensor was not noticed.** The first version required 10 ms of disagreement *in a row*. But without current feedback the
loop oscillates, the disagreement keeps crossing zero, and each crossing reset the counter, while up to 28 A flowed. Now the counter counts back
one step instead of restarting, and the threshold grows with the current. In simulation with random motors, detection rose from 9 of 60 (new threshold, old counter) to 40 of 40, with 0 false alarms in 80 healthy runs.

![Dead current sensor before and after the fix](docs/images/dead_sensor.png)

**9 % speed overshoot that no gain could remove.** The encoder filter reports the speed about 1 ms late, and the integrator wound up on
this delay during every ramp. Delaying the reference by the same time reduced the overshoot to 0.7 %.

## Limits

- **No real motor was driven.** The motor is a model with constant parameters; heating, saturation and cogging are not included.
- **The direct link was tested for minutes, not days,** on one pair of boards.
- **The FPGA is loaded over USB** and forgets the design when it is switched off.
- **Detection takes time.** With a cut encoder the motor can still speed up strongly during the 9 ms before shutdown (from 1430 to about 3180 rpm in one live run),
  and with a dead current sensor 28 A flow before the bridge opens. A real drive also needs a hardware overcurrent switch-off.
- A dead current sensor is only noticed once current flows. At very low load it can stay hidden.

## Run it

Linux, Basys 3 and EK-TM4C123GXL connected by USB (Tiva: DEBUG port).

```bash
scripts/get_tools.sh                                  # FPGA tools and Python packages into .tools/
scripts/load_fpga.sh                                  # prebuilt bitstream, volatile
make -C firmware flash                                # build and flash the controller
.tools/venv/bin/python host/run_tests.py              # USB lockstep: all 13 scenarios, about 1 minute
.tools/venv/bin/python host/run_direct.py             # direct link: 9 scenarios and an endurance run (SW15 up, SW0 to SW7 down)
.tools/venv/bin/python host/measure.py                # timing with a logic analyzer (needs sigrok-cli; cables: connection guide above)
.tools/venv/bin/python host/live.py                   # dashboard: http://localhost:8790
```

Without boards:

```bash
scripts/sim.sh                                        # Verilog simulations (Verilator)
.tools/venv/bin/python host/run_tests.py --sil        # test campaign in simulation
.tools/venv/bin/python host/check_margins.py          # random motors, false alarms and detection rate
```

Rebuild the bitstream with `scripts/build_fpga.sh` (Yosys, nextpnr, Project X-Ray; no Vivado). `create_clock` and the pins are in [`constraints/basys3.xdc`](constraints/basys3.xdc).

On the board: the display shows the speed in rpm, LD15 to LD8 the current (2 A each), LD7 to LD4 the active faults, LD3 direct link, LD2 bridge on, LD1 link, LD0 heartbeat.
The Tiva's LED is blue (idle), cyan (calibrating), green (running) or red (fault).

**Without a PC:** plug the boards together, SW15 up, load the FPGA once, then press SW1 on the Tiva C. The first press starts the motor at 100 rad/s, further presses change the speed, after a fault it clears and restarts, and holding it for a second stops the motor.

## Files

| Path | Content |
|---|---|
| `rtl/` | Verilog: motor, PWM, encoder, ADC, direct link, recorder, monitor, mouse, UART, framing, top level |
| `connect/` | Physical simulation of all 576 plug positions, results, 3D viewer (`viewer.html`) |
| `sim/` | Testbenches and the generator for random UART conversations (bad CRCs, repeats, cut-off frames, faults) |
| `firmware/` | Tiva C: `control.c` (controller), `main.c` (drivers), start-up code, linker script |
| `host/hil/` | Python: bit-exact motor model, PC build of the controller, serial links, scenarios |
| `host/` | Test campaign, dashboard, single-board checks, figures |
| `results/` | Hardware logs of every scenario and `summary.json` |
| `prebuilt/` | Bitstream and firmware used for these results |
| `video/` | The video, the scripts that made it, and recordings for the next one (`material/`) |

---

*Vibe-coded with [Claude Code](https://claude.com/claude-code), 2026.*
