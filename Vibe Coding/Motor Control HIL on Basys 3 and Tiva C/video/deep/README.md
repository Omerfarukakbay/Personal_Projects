# The long video

`script.json` holds the 14 chapters: spoken lines and a description of the pictures. `audio/<chapter>_<line>.ogg` is the finished narration (Piper, synthetic voice), `durations.json` the length of every line in seconds.
`narrate.py` speaks the script again after changes (needs Piper in `.tools/piper`).

Recorded material: `../material/scope.mp4` (monitor picture), `../material/dashboard.mp4` (USB dashboard), and the measurements in `../../results/`.
Channels of the logic analyzer files: 0 PWM, 1 DIR, 2 SAMPLE, 3 interrupt, 4 bridge enable, 5 control step, 6 fault, 7 every tenth step; 24 samples per microsecond.
`direct_*.npz`: `w` rad/s, `i` A, `pos` encoder counts, `duty` %, `enable`; one row per 100 µs, faults and loads at the ticks listed in `host/run_direct.py`; `sim_w`, `sim_i` are the simulation.
