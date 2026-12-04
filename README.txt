BN_Folding_Project
  golden_model.py        -> python golden_model.py   (creates mem_files/)
  mem_files/             -> all .mem files (inputs, weights, folded weights, BN params, expected output)
  rtl/                   -> conv_engine.v, bn_stage.v, unfused_top.v (Design A), fused_top.v (Design B)
  sim/tb_compare.v       -> testbench running BOTH designs side by side

Quick simulation with Icarus Verilog (free):
  cd mem_files
  iverilog -g2005 -o ../sim.vvp ../rtl/*.v ../sim/tb_compare.v
  vvp ../sim.vvp
