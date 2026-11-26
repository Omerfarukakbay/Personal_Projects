## Week 5 step 4: timing constraints for mac_comb and mac_pipe (same file for both)
## 100 MHz clock. Change 10.000 to 5.000 for the 200 MHz run.
create_clock -period 10.000 -name clk [get_ports clk]

## Without these two lines Vivado does not time the paths that start at a, b
## (through the multiplier in mac_comb), and WNS would look better than it is.
set_input_delay  -clock clk 0 [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay -clock clk 0 [all_outputs]
