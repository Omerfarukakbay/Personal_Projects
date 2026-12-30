# The video

`script.json` holds the 14 chapters: spoken lines and a description of the pictures (source: `make_script.py`). `audio/<chapter>_<line>.ogg` is the finished narration (Piper, synthetic voice), `durations.json` the length of every line in seconds. `narrate.py` speaks the script again after changes.

Clips of the monitor in `../material/`: `drive.mp4`, `silent.mp4`, `disturb.mp4`, `destroy.mp4` (800 x 600, real time). They are not filmed: `../monitor_clips.sh` computes them from the real Verilog, with the ECU's real C code on a second `can_core`. The `.txt` files next to them list every mouse action with its time in milliseconds.
In these clips the ECU therefore uses our own CAN controller, on the real boards it uses the one in the Tiva C.
